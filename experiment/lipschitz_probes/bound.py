"""Bounds of Propositions 1 and 2 evaluated on the weights of a trained SSoG mixer.

    fixed    Lip <= ||W_V||_2 ||W_O||_2 max_h ||M^h||_2                          (Proposition 1, exact kernel norm)
    steered  Lip on the ball of radius rho <= ||W_V||_2 ||W_O||_2 (Kbar + max_h L_A^h rho)    (Proposition 2)

with the constants of Lemma 2 and Proposition 2: sigma_min = sigma_floor, tau_0 = the trained temperature, the head's
slice of each predictor weight, and kappa-bar from its definition (exact sup over Theta; the inf of the row sum on a
201 x 201 grid of (mu, sigma), which can only underestimate Kbar slightly).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.SSOGViT import _positive


def log_g(delta, mu, sigma, tau):
    """log of the unnormalized axis kernel g = (Gaussian density)^(1/tau)."""
    return (-0.5 * math.log(2 * math.pi) - torch.log(sigma) - (delta - mu) ** 2 / (2 * sigma ** 2)) / tau


@torch.no_grad()
def log_kappa_bar(mu0, a_mu, s_lo, s_hi, tau, n, grid=201):
    """Natural log of kappa-bar_{r,a} for one atom and axis on an n-point axis (log space: the inf of the row sum
    underflows in float64 for narrow atoms centered beyond the grid edge)."""
    dev = mu0.device
    q = torch.arange(n, device=dev, dtype=torch.float64)
    delta = q[:, None] - q[None, :]
    lo, hi = mu0 - a_mu, mu0 + a_mu
    d = (delta - delta.clamp(lo, hi)).abs()
    log_sup = log_g(d, torch.zeros_like(d), d.clamp(s_lo, s_hi), tau)
    log_numerator = torch.logsumexp(log_sup, dim=0).max()
    mus = torch.linspace(float(lo), float(hi), grid, device=dev, dtype=torch.float64)
    sigmas = torch.logspace(math.log10(s_lo), math.log10(s_hi), grid, device=dev, dtype=torch.float64)
    log_rows = torch.logsumexp(log_g(delta[None, None], mus[:, None, None, None], sigmas[None, :, None, None], tau),
                               dim=-1)
    return float(log_numerator - log_rows.amin(dim=(0, 1)).min())


def temperature(m):
    return float(F.softplus(m.raw_temperature) + 0.5)


@torch.no_grad()
def fixed_bound(m):
    """Proposition 1: exact max_h ||M^h||_2 (K) and the kappa bound of its proof (log10_K_kappa)."""
    ay, ax, lam = m._compute_fixed_kernel(m._dy_grid, m._dx_grid)
    tau, sigma = temperature(m), _positive(m.raw_sigma, floor=m.sigma_floor).double()
    norms, log_kappa = [], []
    for h in range(m.num_heads):
        A = sum(lam[h, r].double() * torch.kron(ay[h, r].double(), ax[h, r].double()) for r in range(m.num_atoms))
        n = A.shape[0]
        if m.has_cls_token:
            A = torch.cat([A, torch.full((1, n), 1.0 / n, dtype=A.dtype, device=A.device)])
        norms.append(torch.linalg.matrix_norm(A, 2))
        prods = [sum(log_kappa_bar(m.mu[h, r, a].double(), 0.0, float(sigma[h, r, a]), float(sigma[h, r, a]), tau,
                                   (m.grid_h, m.grid_w)[a], grid=2) for a in range(2)) for r in range(m.num_atoms)]
        terms = torch.tensor([max(prods)] + ([-math.log(n)] if m.has_cls_token else []), dtype=torch.float64)
        log_kappa.append(0.5 * float(torch.logsumexp(terms, dim=0)))
    return dict(K=float(max(norms)), L=0.0, log10_K_kappa=max(log_kappa) / math.log(10))


@torch.no_grad()
def steered_constants(m, s_lo):
    """max_h L_A^h (Lemma 2) and log10 Kbar (Proposition 2, with the lambda-bar factor) for a given sigma_star."""
    H, R, D = m.num_heads, m.num_atoms, m.v_proj.weight.shape[1]
    tau, M = temperature(m), float(m.max_offset)
    a_mu = float(_positive(m.raw_mu_delta_scale)) if m.steer_mu else 0.0
    a_sig = float(_positive(m.raw_sigma_delta_scale)) * m.max_sigma_log_offset if m.steer_sigma else 0.0
    a_lam = float(_positive(m.raw_lambda_gate_scale)) if m.steer_lambda else 0.0
    sigma = _positive(m.raw_sigma, floor=m.sigma_floor).double()
    mu, ell = m.mu.double(), m.log_lambda.double()
    n_axes = (m.grid_h, m.grid_w)
    w_mu = m.mu_delta.weight.double().view(H, R, 2, D) if m.steer_mu else None
    w_sig = m.sigma_delta.weight.double().view(H, R, 2, D) if m.steer_sigma else None
    w_lam = m.lambda_gate.weight.double().view(H, R, D) if m.steer_lambda else None
    L_heads, K_heads = [], []
    for h in range(H):
        s_hi = float(sigma[h].max()) * math.exp(a_sig)
        Delta = max(n_axes[a] - 1 + float(mu[h, r, a].abs()) for r in range(R) for a in range(2)) + a_mu * M
        nmu = float(torch.linalg.matrix_norm(w_mu[h].reshape(2 * R, D), 2)) if w_mu is not None else 0.0
        nsig = float(torch.linalg.matrix_norm(w_sig[h].reshape(2 * R, D), 2)) if w_sig is not None else 0.0
        nlam = float(torch.linalg.matrix_norm(w_lam[h], 2)) if w_lam is not None else 0.0
        L_axis = [math.sqrt(n_axes[a]) / (2 * tau) * (Delta / s_lo ** 2 * a_mu * M * nmu
                                                     + (1 / s_lo + Delta ** 2 / s_lo ** 3) * s_hi * a_sig * nsig)
                  for a in range(2)]
        L_heads.append(0.5 * math.sqrt(R / 2) * a_lam * nlam + sum(L_axis))
        log_kap = torch.tensor([[log_kappa_bar(mu[h, r, a], a_mu * M, s_lo, s_hi, tau, n_axes[a]) for a in range(2)]
                                for r in range(R)], dtype=torch.float64)
        if m.steer_lambda:  # lambda-bar_r <= (1 + e^{-2 alpha} sum_{r' != r} e^{l_r' - l_r})^{-1}
            others = torch.logsumexp(ell[h][None, :].expand(R, R).masked_fill(
                torch.eye(R, dtype=torch.bool, device=ell.device), -float("inf")), dim=1) - ell[h]
            log_lam_bar = -torch.log1p(torch.exp(-2 * a_lam + others))
        else:
            log_lam_bar = torch.log_softmax(ell[h], dim=0)
        terms = log_lam_bar.cpu() + log_kap.sum(dim=1)
        if m.has_cls_token:
            terms = torch.cat([terms, torch.tensor([-math.log(m.grid_h * m.grid_w)], dtype=torch.float64)])
        K_heads.append(0.5 * float(torch.logsumexp(terms, dim=0)))
    return max(L_heads), max(K_heads) / math.log(10)


@torch.no_grad()
def steered_bound(m):
    """Proposition 2 as stated (sigma_star = sigma_min e^{-alpha_sigma}). K is the cap sqrt(1/(N-1) + (N-1)) of
    ||A||_2 (N tokens with the class token), far below Kbar; log10_K is Kbar itself."""
    a_sig = float(_positive(m.raw_sigma_delta_scale)) * m.max_sigma_log_offset if m.steer_sigma else 0.0
    L, log10_K = steered_constants(m, m.sigma_floor * math.exp(-a_sig))
    n_patch = m.grid_h * m.grid_w
    return dict(K=math.sqrt((1.0 / n_patch if m.has_cls_token else 0.0) + n_patch), L=L, log10_K=log10_K)


@torch.no_grad()
def bound(m, steered):
    """Constants of the mixer's bound: ||W_V||_2 ||W_O||_2 (K + L rho)."""
    norms = {k: float(torch.linalg.matrix_norm(w.weight.double(), 2)) for k, w in (("WV", m.v_proj),
                                                                                   ("WO", m.out_proj))}
    return {**norms, **(steered_bound(m) if steered else fixed_bound(m))}
