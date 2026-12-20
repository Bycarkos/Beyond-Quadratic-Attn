"""Subquadratic token mixers compared against SSoG (tab:mixers).

Both are drop-in replacements for ``SSOGAttention`` in the discrete block: same constructor arguments, a bias-free
value and output projection named like SSoG's (``v_proj``, ``out_proj``, so the block's 0.1 output scaling and the
optimizer grouping treat them the same way), patch tokens only (the discrete SSoG layout has no CLS token), and
``forward(x) -> (out, None)``.

LinearAttention
    Kernelized linear attention (Katharopoulos et al., 2020): softmax(QK^T)V is replaced by
    phi(Q) (phi(K)^T V) / (phi(Q) sum_n phi(K_n)) with phi = elu + 1. Content-dependent and global like dense
    attention, linear in N (O(N d^2) per head). Q, K and V projections as in dense attention. Not globally Lipschitz.

SeparableConvMixer
    Two depthwise 1-D convolutions on the patch grid, along rows then columns, with freely learned per-channel
    filters of length 2G - 1 (G = grid side), so every patch can reach every other patch, as SSoG's Gaussians can.
    Fixed and separable like fixed SSoG, and globally Lipschitz (a linear map), but without the Gaussian
    parameterization: it tests whether the Gaussian form adds anything over an unconstrained separable filter.
    Filters are stored as 4-D tensors so the optimizer treats them like SSoG's own kernel parameters (AdamW, not
    Muon). Cost O(N^{3/2} D), the same order as SSoG.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _check_patch_tokens(x: torch.Tensor, grid_h: int, grid_w: int):
    if x.shape[1] != grid_h * grid_w:
        raise ValueError(f"expected {grid_h * grid_w} patch tokens (no CLS token), got {x.shape[1]}")


class LinearAttention(nn.Module):
    lookat = False  # read by the recurrent-model kernel cache, which only applies to SSoG

    def __init__(self, dim: int, num_heads: int, grid_h: int, grid_w: int, proj_drop: float = 0.0,
                 eps: float = 1e-5, **ignored):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.grid_h, self.grid_w, self.eps = grid_h, grid_w, eps
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor):
        _check_patch_tokens(x, self.grid_h, self.grid_w)
        b, n, _ = x.shape
        shape = (b, n, self.num_heads, self.head_dim)
        q = F.elu(self.q_proj(x).view(shape)) + 1
        k = F.elu(self.k_proj(x).view(shape)) + 1
        v = self.v_proj(x).view(shape)
        # Means over tokens instead of sums: identical result (the 1/N cancels in the ratio) and no fp16 overflow.
        kv = torch.einsum("bnhd,bnhe->bhde", k, v) / n
        k_mean = k.mean(dim=1)                                              # [b, h, d]
        numerator = torch.einsum("bnhd,bhde->bnhe", q, kv)
        denominator = torch.einsum("bnhd,bhd->bnh", q, k_mean).unsqueeze(-1) + self.eps
        out = (numerator / denominator).reshape(b, n, self.dim)
        return self.proj_drop(self.out_proj(out)), None


class SeparableConvMixer(nn.Module):
    lookat = False

    def __init__(self, dim: int, num_heads: int, grid_h: int, grid_w: int, proj_drop: float = 0.0,
                 kernel_size: int | None = None, **ignored):
        super().__init__()
        self.dim, self.grid_h, self.grid_w = dim, grid_h, grid_w
        self.kernel_h = kernel_size or 2 * grid_h - 1
        self.kernel_w = kernel_size or 2 * grid_w - 1
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.proj_drop = nn.Dropout(proj_drop)
        # PyTorch's default depthwise-conv initialization: U(-1/sqrt(k), 1/sqrt(k)). Plain Parameters (not
        # nn.Conv2d), so the model's Conv2d initializer, meant for the patch embedding, leaves them alone.
        self.weight_h = nn.Parameter(torch.empty(dim, 1, self.kernel_h, 1))
        self.weight_w = nn.Parameter(torch.empty(dim, 1, 1, self.kernel_w))
        for weight, k in ((self.weight_h, self.kernel_h), (self.weight_w, self.kernel_w)):
            nn.init.uniform_(weight, -1 / math.sqrt(k), 1 / math.sqrt(k))

    impl = "conv"  # "matmul": same function as per-channel Toeplitz matrix products (see _toeplitz)

    def _toeplitz(self, weight: torch.Tensor, grid: int) -> torch.Tensor:
        """[D, G, G] matrices A with A[c, i, j] = w[c, j - i + k // 2]: conv2d is a cross-correlation with zero
        padding k // 2, so out[i] = sum_j A[i, j] x[j]. Taps that would fall outside the grid are the padding."""
        k = weight.shape[-1]
        offsets = torch.arange(grid, device=weight.device)
        index = offsets[None, :] - offsets[:, None] + k // 2           # [G, G], j - i + k // 2
        valid = (index >= 0) & (index < k)
        return weight[:, index.clamp(0, k - 1)] * valid

    def forward(self, x: torch.Tensor):
        _check_patch_tokens(x, self.grid_h, self.grid_w)
        b, n, d = x.shape
        v = self.v_proj(x).transpose(1, 2).reshape(b, d, self.grid_h, self.grid_w)
        if self.impl == "matmul":
            a_h = self._toeplitz(self.weight_h.reshape(d, -1), self.grid_h).to(v.dtype)
            a_w = self._toeplitz(self.weight_w.reshape(d, -1), self.grid_w).to(v.dtype)
            v = torch.einsum("cij,bcjw->bciw", a_h, v)
            v = torch.einsum("cwk,bcik->bciw", a_w, v)
        else:
            v = F.conv2d(v, self.weight_h.to(v.dtype), padding=(self.kernel_h // 2, 0), groups=d)
            v = F.conv2d(v, self.weight_w.to(v.dtype), padding=(0, self.kernel_w // 2), groups=d)
        out = v.reshape(b, d, n).transpose(1, 2)
        return self.proj_drop(self.out_proj(out)), None


class SeparableConvMixerMatmul(SeparableConvMixer):
    """Benchmark-only twin of SeparableConvMixer: identical parameters and output, computed as matrix products
    instead of cuDNN depthwise convolutions, which are slow for filters this long."""
    impl = "matmul"


# "sepconvmm" has no underscore so benchmark model names (family_size_mixer) still parse.
TOKEN_MIXERS = {"linear": LinearAttention, "sepconv": SeparableConvMixer, "sepconvmm": SeparableConvMixerMatmul}
