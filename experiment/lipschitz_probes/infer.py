"""tab:lipschitz-probes and the probes of its appendix, on the nine CIFAR-100 models at D=768, H=12.

  jacobian  spectral norm of the Jacobian of the token mixer alone at c*u, u the normalized tokens it receives at its
            first, middle and last application (32 test images, c = 2^-2 ... 2^8, 30 power iterations, FP32), with the
            bound of Proposition 1 or 2 on the trained weights (bound.py)
  solver    the continuous-depth models integrated with Euler (6, 12, 24, 48 steps) and RK4 (12 steps) against RK4
            with 48 steps: top-1 and relative distance of the final token state on the test split
  norms     mean token norm after every block application or ODE grid point (512 test images)

    python -m experiment.lipschitz_probes.infer [--probes jacobian solver norms] [--cells ...] [--summary-only]

Writes {jacobian,bounds,solver,norms}.csv and results.csv (computed against paper values) in this folder.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiment.common import load_config, load_model, load_table, validation_loader
from experiment.lipschitz_probes.bound import bound

FOLDER = Path(__file__).parent
SCALES = tuple(2.0 ** k for k in range(-2, 9))
SETTINGS = ("continuous", "discrete", "looped")
PAPER = {
    "fixed exponent": ("0.00", "0.00", "0.00"),
    "steered onset (RMS < 2)": ("--", "1.33-1.67", "1.84-1.89"),
    "steered RMS 2-100": ("0.50-1.03 (0.77)", "0.56-1.07 (0.82)", "0.32-1.07 (0.73)"),
    "dense RMS 2-100": ("1.38-2.51 (1.86)", "0.71-1.62 (1.28)", "1.06-2.36 (1.60)"),
    "fixed fit c in [1,16]": ("0.00", "0.00", "0.00"),
    "steered fit c in [1,16]": ("0.58-0.76", "1.07-1.30", "1.28-1.46"),
    "dense fit c in [1,16]": ("1.55-1.84", "1.43-1.89", "1.69-1.77"),
}
PAPER_TEXT = {
    "fixed norm / Prop. 1 bound (%)": "40-49",
    "L_A": "5e6-2e10",
    "log10 Kbar": "> 248",
    "steered norm / Prop. 2 bound with sqrt(N-1)": "< 1e-9",
    "Euler-12 relative state error (fixed, steered, dense)": "0.072, 0.076, 0.305",
    "top-1 Euler-12 -> RK4-12, fixed": "74.20 -> 70.02",
    "top-1 Euler-12 -> RK4-12, steered": "71.32 -> 66.06",
    "top-1 Euler-12 -> RK4-12, dense": "69.43 -> 58.92",
    "mean token norm first -> last, dense": "192 -> 579",
    "mean token norm first -> last, fixed": "194 -> 202",
    "mean token norm first -> last, steered": "219 -> 230",
    "dense input RMS first -> last": "3.6 -> 29.8",
    "dense Jacobian norm first -> last": "3.4 -> 167",
}


def forward(model, family, images, **kwargs):
    if family in ("continuous", "dense_continuous"):
        kwargs.update(regularize=False, output_attentions=False)
    return model(images, **kwargs)


def blocks(model):
    """Blocks in order of definition; a looped model has one block, applied repeatedly."""
    return list(model.blocks) if hasattr(model, "blocks") else [model.block]


def mixers(model, family):
    if family in ("continuous", "dense_continuous"):
        return [model.equation.attn]
    if family in ("discrete", "looped"):
        return [block.attn for block in model.blocks]
    return [block.self_attention for block in blocks(model)]


def call_mixer(module, u):
    if isinstance(module, nn.MultiheadAttention):
        return module(u, u, u, need_weights=False)[0]
    out = module(u)
    return out[0] if isinstance(out, tuple) else out


def test_images(cfg, count):
    images = []
    for batch in validation_loader(cfg):
        images.append(batch["pixel_values"]["pixel_values"])
        if sum(len(x) for x in images) >= count:
            break
    return torch.cat(images)[:count].cuda()


def spectral_norms(module, u, iterations=30):
    """Per-image spectral norm of the Jacobian of the mixer at u [B, N, D] (J v by double backward)."""
    u = u.detach().requires_grad_(True)
    y = call_mixer(module, u)
    w = torch.zeros_like(y, requires_grad=True)
    jt_w = torch.autograd.grad(y, u, w, create_graph=True)[0]
    v = torch.randn_like(u)
    v = v / v.flatten(1).norm(dim=1).view(-1, 1, 1)
    for _ in range(iterations):
        jv = torch.autograd.grad(jt_w, w, v, retain_graph=True)[0]
        jtjv = torch.autograd.grad(y, u, jv, retain_graph=True)[0]
        v = jtjv / jtjv.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, 1, 1)
    return torch.autograd.grad(jt_w, w, v)[0].flatten(1).norm(dim=1)


def probe_jacobian(model, cfg, family, setting, mixer, rows, bound_rows, images=32):
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    x = test_images(cfg, images)
    captured = []
    hooks = [m.register_forward_pre_hook(lambda _m, args, _mod=m: captured.append((_mod, args[0].detach())))
             for m in mixers(model, family)]
    with torch.no_grad():
        forward(model, family, x)
    for h in hooks:
        h.remove()
    calls = len(captured)
    for application, index in (("first", 0), ("middle", calls // 2), ("last", calls - 1)):
        module, u = captured[index]
        if mixer != "dense":
            bound_rows.append(dict(setting=setting, mixer=mixer, application=application,
                                   **bound(module, steered=mixer == "steered")))
        for c in SCALES:
            xu = c * u.float()
            with sdpa_kernel(SDPBackend.MATH):
                sigma = spectral_norms(module, xu)
            rho, rms = xu.flatten(1).norm(dim=1), xu.pow(2).flatten(1).mean(dim=1).sqrt()
            rows += [dict(setting=setting, mixer=mixer, application=application, scale=c, image=i,
                          sigma=float(sigma[i]), rho=float(rho[i]), rms=float(rms[i])) for i in range(len(sigma))]
            print(setting, mixer, application, c, f"{float(sigma.median()):.4g}", flush=True)


@torch.no_grad()
def probe_solver(model, cfg, mixer, rows):
    torch.set_float32_matmul_precision("high")
    schedules, reference = [("euler", 6), ("euler", 12), ("euler", 24), ("euler", 48), ("rk4", 12)], ("rk4", 48)
    totals = {s: dict(correct=0, rel=0.0) for s in schedules + [reference]}
    count, original = 0, model.solver

    def run(images, solver, steps):
        model.solver = solver
        out = forward(model, "continuous", images, t_grid=torch.linspace(0.0, 1.0, steps + 1, device="cuda"))
        return out.logits, out.last_hidden_state

    for batch in validation_loader(cfg):
        images = batch["pixel_values"]["pixel_values"].cuda(non_blocking=True)
        labels = batch["labels"].cuda(non_blocking=True)
        ref_logits, ref_state = run(images, *reference)
        for schedule in schedules + [reference]:
            logits, state = (ref_logits, ref_state) if schedule == reference else run(images, *schedule)
            totals[schedule]["correct"] += (logits.argmax(-1) == labels).sum().item()
            totals[schedule]["rel"] += ((state - ref_state).flatten(1).norm(dim=1)
                                        / ref_state.flatten(1).norm(dim=1)).sum().item()
        count += labels.numel()
    model.solver = original
    for (solver, steps), t in totals.items():
        rows.append(dict(setting="continuous", mixer=mixer, solver=solver, steps=steps,
                         nfe=steps * (4 if solver == "rk4" else 1), acc1=100 * t["correct"] / count,
                         rel_state_distance=t["rel"] / count, images=count))
        print(rows[-1], flush=True)


@torch.no_grad()
def probe_norms(model, cfg, family, setting, mixer, rows, images=512):
    torch.set_float32_matmul_precision("highest")
    x, states = test_images(cfg, images), []
    if family in ("continuous", "dense_continuous"):
        states = list(forward(model, family, x).hidden_states)
    else:
        hooks = [b.register_forward_hook(lambda _m, _a, out: states.append(out[0] if isinstance(out, tuple) else out))
                 for b in blocks(model)]
        forward(model, family, x)
        for h in hooks:
            h.remove()
    for step, s in enumerate(states):
        norms = s.float().norm(dim=-1)
        rows.append(dict(setting=setting, mixer=mixer, step=step, steps=len(states),
                         mean_token_norm=float(norms.mean()), max_token_norm=float(norms.max())))
    print(setting, mixer, [round(r["mean_token_norm"], 1) for r in rows[-len(states):]], flush=True)


def write(name, rows):
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with open(FOLDER / f"{name}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def read(name):
    path = FOLDER / f"{name}.csv"
    return list(csv.DictReader(open(path))) if path.is_file() else []


def span(values, med=False):
    """min-max (upper median) of the values, as in the table."""
    if not values:
        return "--"
    low, high = f"{min(values):.2f}", f"{max(values):.2f}"
    return (high if low == high else f"{low}-{high}") + (f" ({statistics.median_high(values):.2f})" if med else "")


def table_rows():
    """Per (setting, mixer, application), the median norm and RMS over the images at every scale; local exponents
    between consecutive scales, located at the geometric mean of their RMS, and a power law fitted over c in [1, 16]."""
    curves = defaultdict(lambda: defaultdict(list))
    for r in read("jacobian"):
        curves[(r["setting"], r["mixer"], r["application"])][float(r["scale"])].append(r)
    local, fits = defaultdict(list), defaultdict(list)
    for (setting, mixer, _), by_scale in curves.items():
        curve = [(c, *(statistics.median(float(r[k]) for r in rows) for k in ("rms", "sigma")))
                 for c, rows in sorted(by_scale.items())]
        local[(setting, mixer)].append([(math.sqrt(a[1] * b[1]), math.log(b[2] / a[2]) / math.log(b[0] / a[0]))
                                        for a, b in zip(curve, curve[1:])])
        pts = [(math.log(c), math.log(s)) for c, _, s in curve if 1 <= c <= 16]
        mx, my = (sum(p[i] for p in pts) / len(pts) for i in (0, 1))
        fits[(setting, mixer)].append(sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts))

    def exponents(setting, mixer, low=0.0, high=math.inf):
        return [k for curve in local[(setting, mixer)] for x, k in curve if low <= x <= high]

    def onset(setting):  # largest exponent below RMS 2, per application
        return span([max(k for x, k in curve if x < 2) for curve in local[(setting, "steered")]
                     if any(x < 2 for x, _ in curve)])

    computed = {
        "fixed exponent": [span(sorted(map(abs, exponents(s, "fixed")))[-1:]) for s in SETTINGS],
        "steered onset (RMS < 2)": [onset(s) for s in SETTINGS],
        "steered RMS 2-100": [span(exponents(s, "steered", 2, 100), med=True) for s in SETTINGS],
        "dense RMS 2-100": [span(exponents(s, "dense", 2, 100), med=True) for s in SETTINGS],
        **{f"{m} fit c in [1,16]": [span([abs(k) if m == "fixed" else k for k in fits[(s, m)]]) for s in SETTINGS]
           for m in ("fixed", "steered", "dense")},
    }
    return [dict(item=item, setting=s, computed=c, paper=PAPER[item][i])
            for item, values in computed.items() for i, (s, c) in enumerate(zip(SETTINGS, values))]


def text_rows():
    """Numbers of the appendix text: bound ratios and constants, solver test, token-norm trajectory."""
    text = {}
    constants = {(r["setting"], r["mixer"], r["application"]): r for r in read("bounds")}
    ratios = defaultdict(list)
    for r in read("jacobian"):
        k = constants.get((r["setting"], r["mixer"], r["application"]))
        if k:
            bound = float(k["WV"]) * float(k["WO"]) * (float(k["K"]) + float(k["L"]) * float(r["rho"]))
            ratios[(r["mixer"], r["setting"], r["application"])].append(float(r["sigma"]) / bound)
    fixed = [max(v) for key, v in ratios.items() if key[0] == "fixed"]
    steered = [k for key, k in constants.items() if key[1] == "steered"]
    if fixed:
        text["fixed norm / Prop. 1 bound (%)"] = f"{100 * min(fixed):.0f}-{100 * max(fixed):.0f}"
    if steered:
        L = [float(k["L"]) for k in steered]
        text["L_A"] = f"{min(L):.1e}-{max(L):.1e}"
        text["log10 Kbar"] = f"{min(float(k['log10_K']) for k in steered):.1f}"
        text["steered norm / Prop. 2 bound with sqrt(N-1)"] = (
            f"{max(max(v) for key, v in ratios.items() if key[0] == 'steered'):.1e}")
    solver = {(r["mixer"], r["solver"], int(r["steps"])): r for r in read("solver")}
    mixers_run = [m for m in ("fixed", "steered", "dense") if (m, "rk4", 12) in solver]
    if mixers_run:
        text["Euler-12 relative state error (fixed, steered, dense)"] = ", ".join(
            f"{m} {float(solver[(m, 'euler', 12)]['rel_state_distance']):.3f}" for m in mixers_run)
    for m in mixers_run:
        text[f"top-1 Euler-12 -> RK4-12, {m}"] = (f"{float(solver[(m, 'euler', 12)]['acc1']):.2f} -> "
                                                f"{float(solver[(m, 'rk4', 12)]['acc1']):.2f}")
    norms = defaultdict(list)
    for r in read("norms"):
        norms[(r["setting"], r["mixer"])].append(float(r["mean_token_norm"]))
    for m in ("dense", "fixed", "steered"):
        if norms[("continuous", m)]:
            text[f"mean token norm first -> last, {m}"] = (f"{norms[('continuous', m)][0]:.0f} -> "
                                                         f"{norms[('continuous', m)][-1]:.0f}")
    trained = defaultdict(list)
    for r in read("jacobian"):
        if (r["setting"], r["mixer"]) == ("continuous", "dense") and float(r["scale"]) == 1:
            trained[r["application"]].append((float(r["rms"]), float(r["sigma"])))
    if trained:  # RMS over all tokens of the 32 images; median norm over the images
        rms = {a: math.sqrt(sum(v[0] ** 2 for v in vals) / len(vals)) for a, vals in trained.items()}
        norm = {a: statistics.median(v[1] for v in vals) for a, vals in trained.items()}
        text["dense input RMS first -> last"] = f"{rms['first']:.1f} -> {rms['last']:.1f}"
        text["dense Jacobian norm first -> last"] = f"{norm['first']:.1f} -> {norm['last']:.0f}"
    return [dict(item=item, setting="", computed=value, paper=PAPER_TEXT[item]) for item, value in text.items()]


def summarize():
    rows = table_rows() + text_rows()
    write("results", rows)
    for r in rows:
        print(f"{r['item']:52s} {r['setting']:10s} {r['computed']:30s} paper {r['paper']}")
    print(f"wrote {FOLDER / 'results.csv'}")


def main():
    table = load_table(FOLDER)
    parser = argparse.ArgumentParser(description=f"Probes of {table['table']}.")
    parser.add_argument("--probes", nargs="+", choices=["jacobian", "solver", "norms"],
                        default=["jacobian", "solver", "norms"])
    parser.add_argument("--cells", nargs="+", default=list(table["cells"]), choices=list(table["cells"]))
    parser.add_argument("--summary-only", action="store_true", help="only rebuild results.csv from the probe CSVs")
    args = parser.parse_args()
    for name in [] if args.summary_only else args.cells:
        cell = table["cells"][name]
        setting, mixer = name.split("_")
        cfg = load_config(cell["config"])
        model, epoch = load_model(cell, cfg)
        model.cuda()
        for module in model.modules():
            if hasattr(module, "capture_attention"):
                module.capture_attention = False
        print(f"== {name} (best epoch {epoch})", flush=True)
        results = defaultdict(list)
        if "jacobian" in args.probes:
            probe_jacobian(model, cfg, cell["family"], setting, mixer, results["jacobian"], results["bounds"])
        if "norms" in args.probes:
            probe_norms(model, cfg, cell["family"], setting, mixer, results["norms"])
        if "solver" in args.probes and setting == "continuous":
            probe_solver(model, cfg, mixer, results["solver"])
        for probe, rows in results.items():  # replace this cell's rows, keep the others
            write(probe, [r for r in read(probe) if (r["setting"], r["mixer"]) != (setting, mixer)] + rows)
        del model
        torch.cuda.empty_cache()
    summarize()


if __name__ == "__main__":
    main()
