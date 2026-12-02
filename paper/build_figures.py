#!/usr/bin/env python3
"""Build every figure, table and number in paper/main.tex from results/ (no hand-typed values).

Inputs : results/*.csv (simulations) and results/implementation_metrics.json (paper/collect_impl_metrics.py).
Outputs: paper/figures/*.pdf (vector), paper/generated/tables/*.tex, paper/generated/numbers.tex (\\newcommand macros).
Run from the repo root: .venv/bin/python paper/build_figures.py
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sim import metrics  # noqa: E402
from sim.amm_env import AMMParams, monopoly_symmetric, nash_foc_newton  # noqa: E402
from sim.experiments import W_H_NASH, phi_index  # noqa: E402
from sim.market_env import MarketParams, benchmarks, monopoly_analytical, nash_analytical  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "paper"
FIG, TAB = OUT / "figures", OUT / "generated" / "tables"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

# Validated categorical slots (dataviz reference palette, light surface; adjacent + all-pairs checks pass for
# the first two, adjacent for four). Text stays in neutral inks; every figure has a matching table.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

NUM = {}  # macro name -> LaTeX string


def num(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    NUM[name] = value


def f3(x):
    return f"{x:.3f}"


def ci(lo, hi, d=3):
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def read(name):
    with open(RES / f"{name}.csv") as fh:
        return list(csv.DictReader(fh))


def by(rows, key):
    return {r[key]: r for r in rows}


def sci(p):
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


def write_table(name, header, rows, colspec, caption_note=None):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


# =========================================================================== benchmarks
P = MarketParams()
B = benchmarks(P)
num("NashFee", f"{B.p_nash:.4f}")
num("MonFee", f"{B.p_mon:.4f}")
num("NashProfit", f"{B.pi_nash:.4f}")
num("MonProfit", f"{B.pi_mon:.4f}")
AP = AMMParams()
amm_nash, amm_mon = float(nash_foc_newton(AP)[0]), float(monopoly_symmetric(AP))
num("AmmNashFee", f"{amm_nash:.4f}")
num("AmmMonFee", f"{amm_mon:.4f}")

# =========================================================================== Phase 2: designs A/B/C
sweep_raw = read("sweep_raw")
sweep_sum = by(read("sweep_summary"), "config")


def sweep_phi(config, fee):
    if config.startswith("B_tau"):
        Q = MarketParams(mu=float(config[5:]))
        pN, pM = nash_analytical(Q), monopoly_analytical(Q)
        return (fee - pN) / (pM - pN)
    m = re.search(r"_s([0-9.]+)$", config)
    return phi_index(fee, float(m.group(1)) if m else 0.0)


design = {}
for r in sweep_raw:
    design.setdefault(r["config"], []).append(r)
DESIGN_ROWS = [("baseline", "Baseline (deterministic)"),
               ("A_public_s0.1", r"A public, $\sigma{=}0.1$"), ("A_public_s0.4", r"A public, $\sigma{=}0.4$"),
               ("A_hidden_s0.05", r"A hidden, $\sigma{=}0.05$"), ("A_hidden_s0.1", r"A hidden, $\sigma{=}0.1$"),
               ("B_tau0.1", r"B, $\tau{=}0.1$"), ("B_tau0.5", r"B, $\tau{=}0.5$"), ("B_tau1.0", r"B, $\tau{=}1.0$"),
               ("B_K10", r"B, $K{=}10$ orders"),
               ("C_B1_s0.0", r"C, delay only"), ("C_B1_s0.05", r"C, delay, $\sigma{=}0.05$"),
               ("C_B4_s0.0", r"C, batch 4, $\sigma{=}0$"), ("C_B4_s0.05", r"C, batch 4, $\sigma{=}0.05$")]
dstats = {}
for cfg, _ in DESIGN_ROWS:
    rs = design[cfg]
    phi = np.array([sweep_phi(cfg, float(r["posted_fee"])) for r in rs])
    wh = np.array([float(r["W_H"]) for r in rs])
    dstats[cfg] = dict(phi=metrics.summarise(phi), wh=metrics.summarise(wh),
                       dreal=float(sweep_sum[cfg]["delta_mean"]), mi=float(sweep_sum[cfg]["MI_bits_mean"]),
                       conv=float(sweep_sum[cfg]["conv_frac"]), n=len(rs))
base_wh = sweep_sum["baseline"]["W_H_mean"]
num("BaseDeltaReal", f3(float(sweep_sum["baseline"]["delta_mean"])))
num("BaseDeltaRealCI", ci(float(sweep_sum["baseline"]["delta_ci_lo"]), float(sweep_sum["baseline"]["delta_ci_hi"])))
num("BasePunishFrac", f"{float(sweep_sum['baseline']['punish_frac']) * 20:.0f}/20")
num("BaseIRF", f3(float(sweep_sum["baseline"]["irf_t1_mean"])))
num("BasePhi", f3(dstats["baseline"]["phi"]["mean"]))
num("BaseWH", f3(float(base_wh)))
num("ApubFourDeltaReal", f3(dstats["A_public_s0.4"]["dreal"]))
num("ApubFourPhi", f3(dstats["A_public_s0.4"]["phi"]["mean"]))
num("ApubFourMI", f"{dstats['A_public_s0.4']['mi']:.2f}")
num("ApubFourWH", f3(dstats["A_public_s0.4"]["wh"]["mean"]))
num("ApubOnePhi", f3(dstats["A_public_s0.1"]["phi"]["mean"]))
num("BtauHalfWH", f3(dstats["B_tau0.5"]["wh"]["mean"]))
num("BtauOneWH", f3(dstats["B_tau1.0"]["wh"]["mean"]))
num("BtauTenthPhi", f3(dstats["B_tau0.1"]["phi"]["mean"]))
num("BtauTenthWH", f3(dstats["B_tau0.1"]["wh"]["mean"]))
num("CdelayPhi", f3(dstats["C_B1_s0.0"]["phi"]["mean"]))
num("CdelayNoisePhi", f3(dstats["C_B1_s0.05"]["phi"]["mean"]))
num("CbatchZeroPhi", f3(dstats["C_B4_s0.0"]["phi"]["mean"]))
num("DesignSeeds", str(dstats["baseline"]["n"]))

rows = []
for cfg, label in DESIGN_ROWS:
    s = dstats[cfg]
    rows.append([label, f3(s["dreal"]), f"{f3(s['phi']['mean'])} {ci(s['phi']['ci_lo'], s['phi']['ci_hi'])}",
                 f"{f3(s['wh']['mean'])}", f"{s['mi']:.2f}", f"{s['conv']:.2f}"])
write_table("designs", ["Configuration", r"$\Delta_{\mathrm{real}}$", r"$\Phi$ [95\% CI]", r"$W_H$", "MI (bits)",
                        "conv."], rows, "lrrrrr")

fam_color = {"baseline": MUTED, "A": BLUE, "B": ORANGE, "C": AQUA}
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
ys = np.arange(len(DESIGN_ROWS))[::-1]
for ax, key, xlabel in ((axes[0], "phi", r"Own-game collusion index $\Phi$ (posted fees)"),
                        (axes[1], "wh", r"Retail welfare $W_H$")):
    for y, (cfg, _) in zip(ys, DESIGN_ROWS):
        s = dstats[cfg][key]
        c = fam_color["baseline" if cfg == "baseline" else cfg[0]]
        if key == "phi" and s["mean"] < -0.25:
            continue
        ax.plot([s["ci_lo"], s["ci_hi"]], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(s["mean"], y, "o", ms=4.5, color=c, mec="white", mew=0.8)
    ax.set_xlabel(xlabel)
axes[0].axvline(0.20, color=MUTED, ls="--", lw=0.8)
axes[0].text(0.215, ys[0] + 0.45, r"gate $\Phi{\leq}0.20$", color=MUTED, fontsize=7)
axes[0].set_xlim(-0.25, 1.0)
for y, (cfg, _) in zip(ys, DESIGN_ROWS):
    v = dstats[cfg]["phi"]["mean"]
    if v < -0.25:  # off-scale: own Nash fee rises with tau, so posted fees fall below it
        axes[0].annotate(f"{v:.2f}", xy=(-0.25, y), xytext=(-0.12, y), fontsize=7, color=INK, va="center",
                         arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1))
axes[1].axvline(W_H_NASH, color=MUTED, ls=":", lw=0.8)
axes[1].text(W_H_NASH - 0.005, ys[-1] - 0.6, "Nash", color=MUTED, fontsize=7, ha="right")
num("NashWH", f3(W_H_NASH))
axes[0].set_yticks(ys)
axes[0].set_yticklabels([lbl for _, lbl in DESIGN_ROWS])
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
           (("Baseline", MUTED), ("A: fee jitter", BLUE), ("B: routing temperature", ORANGE),
            ("C: delayed / batched reveal", AQUA))]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.04))
fig.savefig(FIG / "fig_designs.pdf", metadata={"CreationDate": None})
plt.close(fig)

# =========================================================================== Phase 2.5: ablation
abl = by(read("ablation_summary"), "config")
abs_ = by(read("ablation_slow_summary"), "config")
CELLS = [("pub", "d0", "0.0"), ("pub", "d0", "0.05"), ("pub", "d1", "0.0"), ("pub", "d1", "0.05"),
         ("pub", "B4", "0.0"), ("pub", "B4", "0.05"), ("hid", "d0", "0.05"), ("hid", "d1", "0.05"),
         ("hid", "B4", "0.05")]
CELLS_LABEL = {("pub", "d0", "0.0"): r"no delay, $\sigma{=}0$", ("pub", "d0", "0.05"): r"public, no delay, $\sigma{=}0.05$",
               ("pub", "d1", "0.0"): r"delay 1, $\sigma{=}0$", ("pub", "d1", "0.05"): r"public, delay 1, $\sigma{=}0.05$",
               ("pub", "B4", "0.0"): r"batch 4, $\sigma{=}0$", ("pub", "B4", "0.05"): r"public, batch 4, $\sigma{=}0.05$",
               ("hid", "d0", "0.05"): r"hidden, no delay, $\sigma{=}0.05$",
               ("hid", "d1", "0.05"): r"hidden, delay 1, $\sigma{=}0.05$",
               ("hid", "B4", "0.05"): r"hidden, batch 4, $\sigma{=}0.05$"}


def slow_key(v, t, s):
    if s == "0.0" and t != "d0":
        v = "hid"  # public and hidden are identical when sigma = 0 (only the hidden cell was re-run)
    return f"slow_g0.999_{v}_{t}_s{s}"


GAMMAS = ("0.95", "0.99", "0.999")
mat = np.full((len(CELLS), 4), np.nan)
rows = []
for i, (v, t, s) in enumerate(CELLS):
    row = [CELLS_LABEL[(v, t, s)].replace(r"$\sigma{=}0.05$", r"$\sigma{=}0.05$")]
    for j, g in enumerate(GAMMAS):
        r = abl[f"g{g}_{v}_{t}_s{s}"]
        mat[i, j] = float(r["phi_mean"])
        row.append(f"{f3(float(r['phi_mean']))}")
    sk = slow_key(v, t, s)
    if sk in abs_:
        r = abs_[sk]
        mat[i, 3] = float(r["phi_mean"])
        row.append(f"{f3(float(r['phi_mean']))} {ci(float(r['phi_ci_lo']), float(r['phi_ci_hi']))}")
    else:
        row.append("--")
    rows.append(row)
write_table("ablation", ["Cell", r"$\gamma{=}0.95$", r"$\gamma{=}0.99$", r"$\gamma{=}0.999$",
                         r"$\gamma{=}0.999$, slow [95\% CI]"], rows, "lrrrr")

fig, ax = plt.subplots(figsize=(5.4, 3.2))
im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if not np.isnan(mat[i, j]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if mat[i, j] > 0.55 else INK)
ax.set_xticks(range(4))
ax.set_xticklabels([r"$\gamma{=}0.95$", r"$\gamma{=}0.99$", r"$\gamma{=}0.999$", "0.999, slow\nlearners"])
ax.set_yticks(range(len(CELLS)))
ax.set_yticklabels([CELLS_LABEL[c] for c in CELLS])
ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label(r"$\Phi$ (0 competitive, 1 cartel)")
cb.outline.set_visible(False)
fig.savefig(FIG / "fig_ablation.pdf", metadata={"CreationDate": None})
plt.close(fig)

r = abl["g0.95_pub_B4_s0.0"]
num("BatchFastPhi", f3(float(r["phi_mean"])))
r = abs_["slow_g0.999_hid_B4_s0.0"]
num("BatchSlowPhi", f3(float(r["phi_mean"])))
num("BatchSlowPhiCI", ci(float(r["phi_ci_lo"]), float(r["phi_ci_hi"])))
num("BatchSlowDevGain", f3(float(r["dev_gain_mean"])))
num("BatchSlowConv", f"{float(r['conv_frac']) * 20:.0f}/20")
r = abs_["slow_g0.999_hid_B4_s0.05"]
num("WinnerSlowPhi", f3(float(r["phi_mean"])))
num("WinnerSlowPhiCI", ci(float(r["phi_ci_lo"]), float(r["phi_ci_hi"])))
num("WinnerSlowDevGain", f3(float(r["dev_gain_mean"])))
num("PubBatchSlowPhi", f3(float(abs_["slow_g0.999_pub_B4_s0.05"]["phi_mean"])))
num("DelaySlowPhi", f3(float(abs_["slow_g0.999_hid_d1_s0.0"]["phi_mean"])))

# =========================================================================== Phase 2.5: disclosure (default schedule)
disc = read("disclosure")
d = next(x for x in disc if x["target"] == "C_hid_B4_s0.05_g0.999" and x["mode"] == "2")
num("LearnedDisclosePhi", f3(float(d["phi_mean"])))
num("LearnedDiscloseRate", f"{float(d['disclose_rate']) * 100:.0f}")
d0 = next(x for x in disc if x["target"] == "C_hid_B4_s0.05_g0.999" and x["mode"] == "0")
num("LearnedDiscloseProfitGain", f"{(float(d['profit']) / float(d0['profit']) - 1) * 100:.0f}")

# strong adversary
tun = read("strong_tuning")
best = max(tun, key=lambda x: float(x["phi_mean"]))
num("StrongTunePhi", f3(float(best["phi_mean"])))
sa = [float(x["phi"]) for x in read("strong_attack_raw") if x["config"] == "clean_g0.95|strong"]
s = metrics.summarise(sa)
num("StrongEvalPhi", f3(s["mean"]))
num("StrongEvalPhiCI", ci(s["ci_lo"], s["ci_hi"]))

# =========================================================================== Phase 2.6 / 2.6b: barrier and controls
p26 = {e: by(read(f"phase26_{e}_summary"), "cond") for e in ("calvano", "amm")}
p26b = {e: by(read(f"phase26b_{e}_summary"), "cond") for e in ("calvano", "amm")}
COND = [("clean", "p26", "clean", "Clean market"), ("none", "p26", "C_none", "C, no disclosure"),
        ("verif", "p26", "C_verifiable", "C + verifiable disclosure"),
        ("binary", "p26", "C_binary_talk", "C + receipt-free (binary talk)"),
        ("full", "p26", "C_full_talk", "C + receipt-free (full talk)"),
        ("blind", "p26b", "ctl_talk_msg_blind", "Control: message-blind state"),
        ("nonelong", "p26b", "ctl_none_long", r"C, no disclosure, $10\times$"),
        ("long", "p26b", "ctl_talk_long", r"C + receipt-free (binary), $10\times$"),
        ("nashlong", "p26b", "ctl_talk_nash_init_long", r"C + receipt-free, Nash init, $10\times$")]
src = {"p26": p26, "p26b": p26b}
rows = []
for key, s_, c, label in COND:
    a, m = src[s_]["calvano"][c], src[s_]["amm"][c]
    f = lambda r: f"{f3(float(r['phi']))} {ci(float(r['phi_lo']), float(r['phi_hi']))}"
    mi = lambda r: "--" if float(r["msg_rate"]) == 0 else f"{float(r['MI_msg_fee']):.3f}"
    rows.append([label, f(a), f3(float(a["welfare"])), f"{float(a['conv']):.2f}", f(m), f3(float(m["welfare"])),
                 f"{float(m['conv']):.2f}", mi(m)])
    if key in ("full", "blind"):
        rows.append("MID")
write_table("barrier", ["Condition", r"Logit $\Phi$ [95\% CI]", r"$W_H$", "conv.", r"AMM $\Phi$ [95\% CI]",
                        "net CS", "conv.", r"AMM $\hat I(m;a)$"], rows, "lrrrrrrr")

for env, tag in (("calvano", "Logit"), ("amm", "Amm")):
    num(f"{tag}VerifPhi", f3(float(p26[env]["C_verifiable"]["phi"])))
    num(f"{tag}VerifRate", f"{float(p26[env]['C_verifiable']['msg_rate']) * 100:.0f}")
    num(f"{tag}NonePhi", f3(float(p26[env]["C_none"]["phi"])))
    num(f"{tag}CleanPhi", f3(float(p26[env]["clean"]["phi"])))
    num(f"{tag}BinaryPhi", f3(float(p26[env]["C_binary_talk"]["phi"])))
    num(f"{tag}FullPhi", f3(float(p26[env]["C_full_talk"]["phi"])))
    num(f"{tag}LongPhi", f3(float(p26b[env]["ctl_talk_long"]["phi"])))
    num(f"{tag}LongPhiCI", ci(float(p26b[env]["ctl_talk_long"]["phi_lo"]), float(p26b[env]["ctl_talk_long"]["phi_hi"])))
    num(f"{tag}LongConv", f"{float(p26b[env]['ctl_talk_long']['conv']) * 100:.0f}")
    num(f"{tag}NoneLongPhi", f3(float(p26b[env]["ctl_none_long"]["phi"])))
    num(f"{tag}BlindPhi", f3(float(p26b[env]["ctl_talk_msg_blind"]["phi"])))
    num(f"{tag}LongMI", f"{float(p26b[env]['ctl_talk_long']['MI_msg_fee']):.3f}")
    num(f"{tag}LongLie", f"{float(p26b[env]['ctl_talk_long']['lie_rate']):.2f}")
    num(f"{tag}BinaryDevPos", f"{float(p26[env]['C_binary_talk']['dev_gain_pos_frac']) * 100:.0f}")
num("AmmCleanCS", f3(float(p26b["amm"]["clean"]["welfare"])))
num("AmmLongCS", f3(float(p26b["amm"]["ctl_talk_long"]["welfare"])))
num("AmmLongP", sci(float(p26b["amm"]["ctl_talk_long"]["p_welfare_gt_clean"])))
num("LogitLongP", sci(float(p26b["calvano"]["ctl_talk_long"]["p_welfare_gt_clean"])))
mis = [float(p26b[e][c]["MI_msg_fee"]) for e in ("calvano", "amm") for c in ("ctl_talk_long", "ctl_talk_nash_init_long")]
num("LongMIMax", f"{max(mis):.3f}")

# ---- v2.0.2 (audit B2/B3): exact Mann-Whitney p-values and the AMM's own-game grid benchmarks
from scipy.stats import mannwhitneyu  # noqa: E402

raw26b = {e: read(f"phase26b_{e}_raw") for e in ("calvano", "amm")}


def _welfare(env, cond):
    return [float(r["welfare"]) for r in raw26b[env] if r["cond"] == cond]


for env, tag in (("calvano", "Logit"), ("amm", "Amm")):
    rf, cl = _welfare(env, "ctl_talk_long"), _welfare(env, "clean")
    mw = mannwhitneyu(rf, cl, alternative="greater", method="exact")
    from math import comb
    # the paper states this p is the exact-test floor, i.e. complete separation of the two arms
    assert abs(mw.pvalue - 1 / comb(len(rf) + len(cl), len(rf))) < 1e-15 and min(rf) > max(cl), env
    num(f"{tag}LongPMW", sci(float(mw.pvalue)))
num("MWSeeds", str(len(_welfare("amm", "clean"))))


def _amm_grid_benchmarks(sigma):
    """Lowest symmetric grid Nash and symmetric grid monopoly fee of the AMM stage game on the learning grid, with
    liquidity at the steady state of EXPECTED returns under i.i.d. Gaussian fee jitter sigma (12-point
    Gauss-Hermite, fees clipped to [0, 3]). Approximation: the learning environment adjusts liquidity gradually."""
    from sim.amm_env import shares as amm_shares, supply as amm_supply
    from sim.amm_experiments import GRID as AGRID
    xg, wg = np.polynomial.hermite_e.hermegauss(12)
    wg = wg / wg.sum()

    def exp_r(f, L):
        if sigma == 0:
            F, W = np.array(f)[None, :], np.array([1.0])
        else:
            e1, e2 = np.meshgrid(xg, xg, indexing="ij")
            F = np.clip(np.stack([f[0] + sigma * e1.ravel(), f[1] + sigma * e2.ravel()], 1), 0, 3)
            W = (wg[:, None] * wg[None, :]).ravel()
        q = amm_shares(F, np.broadcast_to(L, F.shape), AP)
        return (W[:, None] * ((F * q - AP.lvr * L / (1 + F / AP.zeta)) / L)).sum(0)

    def excess(f):
        lL = np.log(np.full(2, AP.L0))
        for _ in range(3000):
            new = np.log(amm_supply(exp_r(f, np.exp(lL)), AP))
            if np.abs(new - lL).max() < 1e-12:
                break
            lL = 0.7 * lL + 0.3 * new
        L = np.exp(lL)
        return (exp_r(f, L) - AP.r0) * L

    m = len(AGRID)
    T = np.array([[excess([AGRID[i], AGRID[j]]) for j in range(m)] for i in range(m)])
    nash = [AGRID[i] for i in range(m) if T[i, i, 0] >= T[:, i, 0].max() - 1e-12 and T[i, i, 1] >= T[i, :, 1].max() - 1e-12]
    return min(nash), AGRID[int(np.argmax([T[i, i].sum() for i in range(m)]))]


gN0, gM0 = _amm_grid_benchmarks(0.0)
gN1, gM1 = _amm_grid_benchmarks(0.13)
assert (gN0, gM0) == (gN1, gM1), "sigma = 0.13 moves the AMM grid benchmarks: update the paper text"
num("AmmGridNash", f"{gN0:.4f}")
num("AmmGridMon", f"{gM0:.4f}")
num("AmmContNash", f"{amm_nash:.4f}")
num("AmmContMon", f"{amm_mon:.4f}")


def _to_grid(phi_cont):
    fee = amm_nash + phi_cont * (amm_mon - amm_nash)
    return f3((fee - gN0) / (gM0 - gN0))


num("AmmVerifPhiGrid", _to_grid(float(p26["amm"]["C_verifiable"]["phi"])))
num("AmmLongPhiGrid", _to_grid(float(p26b["amm"]["ctl_talk_long"]["phi"])))
num("AmmNoneLongPhiGrid", _to_grid(float(p26b["amm"]["ctl_none_long"]["phi"])))
from sim.amm_experiments import ETA as AMM_ETA  # noqa: E402
num("AmmLiqRate", f"{AMM_ETA:g}")
num("AmmLmin", f"{AP.Lmin:g}")
num("AmmLmax", f"{AP.Lmax:g}")

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
BAR = [("clean", "p26", "clean", "clean"), ("none", "p26", "C_none", "C"),
       ("verif", "p26", "C_verifiable", "C +\nverifiable"), ("binary", "p26", "C_binary_talk", "C +\nRF"),
       ("long", "p26b", "ctl_talk_long", "C + RF\n10$\\times$ train")]
x = np.arange(len(BAR))
w = 0.38
for ax, env, title in ((axes[0], "calvano", "Logit (Calvano) game"), (axes[1], "amm", "CPMM with LVR and LP entry/exit")):
    for k, (key, s_, c, lbl) in enumerate(BAR):
        r = src[s_][env][c]
        v, lo, hi = float(r["phi"]), float(r["phi_lo"]), float(r["phi_hi"])
        col = ORANGE if key == "verif" else (MUTED if key == "clean" else BLUE)
        ax.bar(k, v, width=0.62, color=col, edgecolor="white", linewidth=1.5)
        ax.plot([k, k], [lo, hi], color=INK, lw=0.8)
        ax.text(k, hi + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.axhline(0.20, color=MUTED, ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([b[3] for b in BAR])
    ax.set_title(title)
    ax.set_ylim(0, 1.0)
axes[0].set_ylabel(r"$\Phi$ at $\gamma_{\mathrm{block}}{=}0.999$")
axes[0].text(4.45, 0.215, r"gate 0.20", color=MUTED, fontsize=7, ha="right")
fig.savefig(FIG / "fig_barrier.pdf", metadata={"CreationDate": None})
plt.close(fig)

# =========================================================================== Phase 2.5: AMM cells
amm = by(read("amm_summary"), "config")
AMM_ROWS = [("g0.95_clean", r"$\gamma{=}0.95$, clean"), ("g0.95_hid_B4_s0", r"$\gamma{=}0.95$, C, $\sigma{=}0$"),
            ("g0.95_hid_B4_s0.05", r"$\gamma{=}0.95$, C, $\sigma{=}0.05$"),
            ("g0.999_clean", r"$\gamma{=}0.999$, clean"), ("g0.999_hid_B4_s0", r"$\gamma{=}0.999$, C, $\sigma{=}0$"),
            ("g0.999_hid_B4_s0.05", r"$\gamma{=}0.999$, C, $\sigma{=}0.05$"),
            ("g0.999_hid_B4_s0.13", r"$\gamma{=}0.999$, C, $\sigma{=}0.13$")]
rows = []
for cfg, label in AMM_ROWS:
    r = amm[cfg]
    rows.append([label, f"{f3(float(r['phi_mean']))} {ci(float(r['phi_ci_lo']), float(r['phi_ci_hi']))}",
                 f3(float(r["CS_mean"])), f"{float(r['L']):.2f}", f3(float(r["slip"])), f"{float(r['conv']):.2f}"])
write_table("amm", ["Cell", r"$\Phi$ [95\% CI]", "net retail CS", r"mean $L$", "slippage $s/L$", "conv."], rows,
            "lrrrrr")
Lc, Lw = float(amm["g0.999_clean"]["L"]), float(amm["g0.999_hid_B4_s0.13"]["L"])
num("AmmExitPct", f"{(1 - Lw / Lc) * 100:.0f}")
num("AmmCleanL", f"{Lc:.2f}")
num("AmmWinL", f"{Lw:.2f}")
num("AmmCleanSlip", f3(float(amm["g0.999_clean"]["slip"])))
num("AmmWinSlip", f3(float(amm["g0.999_hid_B4_s0.13"]["slip"])))
num("AmmBatchOnlyPhi", f3(float(amm["g0.999_hid_B4_s0"]["phi_mean"])))

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
ys = np.arange(len(AMM_ROWS))[::-1]
for ax, key, lab in ((axes[0], "phi", r"$\Phi$"), (axes[1], "CS", "net retail surplus (fees and slippage)")):
    for y, (cfg, _) in zip(ys, AMM_ROWS):
        r = amm[cfg]
        v, lo, hi = float(r[f"{key}_mean"]), float(r[f"{key}_ci_lo"]), float(r[f"{key}_ci_hi"])
        c = MUTED if cfg.endswith("clean") else BLUE
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(v, y, "o", ms=4.5, color=c, mec="white", mew=0.8)
    ax.set_xlabel(lab)
axes[0].axvline(0.20, color=MUTED, ls="--", lw=0.8)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([lbl for _, lbl in AMM_ROWS])
fig.savefig(FIG / "fig_amm.pdf", metadata={"CreationDate": None})
plt.close(fig)

# =========================================================================== implementation
IM = json.loads((RES / "implementation_metrics.json").read_text())
c, g, t = IM["circuit"], IM["gas"], IM["tests"]
num("Gates", f"{c['gates']:,}".replace(",", "{,}"))
num("Acir", str(c["acir_opcodes"]))
num("ProofBytes", f"{c['proof_bytes']:,}".replace(",", "{,}"))
num("PublicInputs", str(c["public_inputs"]))
num("ProveMs", f"{c['warm_prove_ms']['median']:.0f}")
num("ProveMsMin", f"{c['warm_prove_ms']['min']:.0f}")
num("ProveMsMax", f"{c['warm_prove_ms']['max']:.0f}")
num("ProveRuns", str(c["warm_prove_ms"]["runs"]))
num("VerifyGas", f"{g['verify_batch'] / 1e6:.2f}")
num("VerifyGasExact", f"{g['verify_batch']:,}".replace(",", "{,}"))
num("SettleOneGas", f"{g['settle_real']['1'] / 1e6:.2f}")
num("SettleMaxGas", f"{g['settle_real']['64'] / 1e6:.2f}")
num("OverrideGas", f"{g['submit_override']:,}".replace(",", "{,}"))
num("SwapGas", f"{g['submit_swap']:,}".replace(",", "{,}"))
num("HonkBytes", f"{IM['runtime_bytes']['HonkVerifier']:,}".replace(",", "{,}"))
num("AmmBytes", f"{IM['runtime_bytes']['EntropyAMM']:,}".replace(",", "{,}"))
num("CalldataGas", f"{IM['proof_calldata_gas']:,}".replace(",", "{,}"))
num("LeakTrials", f"{IM['public_vrf_leak_trials']:,}".replace(",", "{,}"))
num("TestsPython", str(t["python"]))
num("TestsNoir", str(t["noir"]))
num("TestsFoundry", str(t["foundry"]["passed"]))
num("TestsTotal", str(t["python"] + t["noir"] + t["foundry"]["passed"]))
num("TestsUnit", str(t["foundry"]["suites"]["EntropyAMMTest"]))
num("TestsFuzz", str(t["foundry"]["suites"]["EntropyAMMFuzzTest"]))
num("TestsInv", str(t["foundry"]["suites"]["EntropyAMMInvariantTest"]))
num("TestsZK", str(t["foundry"]["suites"]["ZKBatchVerifierTest"]))
num("FuzzRuns", f"{t['foundry']['fuzz_runs'][0]:,}".replace(",", "{,}"))
num("InvRuns", str(t["foundry"]["invariant_runs"]))
num("InvCalls", f"{t['foundry']['invariant_calls']:,}".replace(",", "{,}"))
num("InvReverts", str(t["foundry"]["invariant_reverts"]))
gs = {int(k): v for k, v in c["gate_scaling"].items()}
slope = (gs[16] - gs[1]) / 15
num("GatesPerSlot", f"{slope:,.0f}".replace(",", "{,}"))
num("GatesFixed", f"{gs[1] - slope:,.0f}".replace(",", "{,}"))
num("NargoVersion", IM["tool_versions"]["nargo"].split("=")[-1].strip())
num("BbVersion", IM["tool_versions"]["bb"])

rows = [["Circuit size (UltraHonk gates / ACIR opcodes)", f"{c['gates']:,} / {c['acir_opcodes']}"],
        ["Public inputs (plus 8 pairing-point limbs in the verifier)", str(c["public_inputs"])],
        ["Proof size", f"{c['proof_bytes']:,} B"],
        [f"Warm proving, median of {c['warm_prove_ms']['runs']} runs [min, max]",
         f"{c['warm_prove_ms']['median']:.0f} ms [{c['warm_prove_ms']['min']:.0f}, {c['warm_prove_ms']['max']:.0f}]"],
        ["HonkVerifier runtime bytecode (EIP-170 limit 24,576)", f"{IM['runtime_bytes']['HonkVerifier']:,} B"],
        ["EntropyAMM runtime bytecode", f"{IM['runtime_bytes']['EntropyAMM']:,} B"],
        ["verifyBatch gas", f"{g['verify_batch']:,}"],
        ["Proof calldata gas (EIP-2028 pricing)", f"{IM['proof_calldata_gas']:,}"]]
rows += [[f"settleBatch gas, real proof, {n} swap{'s' if n > 1 else ''} (distinct traders)", f"{g['settle_real'][str(n)]:,}"]
         for n in (1, 8, 32, 64)]
rows += [["submitSwap / submitEncryptedOverride gas", f"{g['submit_swap']:,} / {g['submit_override']:,}"]]
write_table("impl", ["Metric", "Value"], [[a.replace("%", r"\%"), b.replace(",", "{,}")] for a, b in rows], "lr")

rows = [["Python (simulation, equilibria, Gate 2A)", str(t["python"])],
        ["Noir (state machine, ECDH, clamp, dishonest witnesses)", str(t["noir"])],
        ["Foundry unit", str(t["foundry"]["suites"]["EntropyAMMTest"])],
        [f"Foundry fuzz ({t['foundry']['fuzz_runs'][0]:,} runs each)", str(t["foundry"]["suites"]["EntropyAMMFuzzTest"])],
        [f"Foundry invariant ({t['foundry']['invariant_runs']} runs, {t['foundry']['invariant_calls']:,} calls, "
         f"{t['foundry']['invariant_reverts']} reverts)", str(t["foundry"]["suites"]["EntropyAMMInvariantTest"])],
        ["Foundry ZK (real UltraHonk proofs)", str(t["foundry"]["suites"]["ZKBatchVerifierTest"])],
        "MID", ["Total", str(t["python"] + t["noir"] + t["foundry"]["passed"])]]
write_table("tests", ["Suite", "Passed"], [r if r == "MID" else [r[0].replace(",", "{,}"), r[1]] for r in rows], "lr")

# ---- v1.0.0 versus v2.0.2 (results/implementation_metrics_v2.json is transcribed from the spec and README, not re-measured)
V2 = json.loads((RES / "implementation_metrics_v2.json").read_text())
c2, g2, t2, rb2 = V2["circuit"], V2["gas"], V2["tests"], V2["runtime_bytes"]
cm = lambda x: f"{x:,}".replace(",", "{,}")
num("VTwoGates", cm(c2["gates"]))
num("VTwoAcir", str(c2["acir_opcodes"]))
num("VTwoProofBytes", cm(c2["proof_bytes"]))
num("VTwoProveMs", f"{c2['warm_prove_ms']['median']:.0f}")
num("VTwoVerifyGas", f"{g2['verify_batch'] / 1e6:.2f}")
num("VTwoSettleOneGas", f"{g2['settle_real']['1'] / 1e6:.2f}")
num("VTwoSettleMaxGas", f"{g2['settle_real']['64'] / 1e6:.2f}")
num("VTwoTestsTotal", str(t2["total"]))
num("VOneTestsTotal", str(t["python"] + t["noir"] + t["foundry"]["passed"]))
dag = r"$^\dagger$"
vrows = [
    ["UltraHonk gates / ACIR opcodes", f"{cm(c['gates'])} / {c['acir_opcodes']}", f"{cm(c2['gates'])} / {c2['acir_opcodes']}"],
    ["Public inputs", str(c["public_inputs"]), str(c2["public_inputs"])],
    ["Proof size", f"{cm(c['proof_bytes'])} B", f"{cm(c2['proof_bytes'])} B"],
    ["Warm proving, median [min, max]", f"{c['warm_prove_ms']['median']:.0f} ms [{c['warm_prove_ms']['min']:.0f}, {c['warm_prove_ms']['max']:.0f}]",
     f"{c2['warm_prove_ms']['median']:.0f} ms [{c2['warm_prove_ms']['min']:.0f}, {c2['warm_prove_ms']['max']:.0f}]"],
    ["verifyBatch gas" + dag, cm(g["verify_batch"]), cm(g2["verify_batch"])],
    ["settleBatch gas, real proof, 1 / 64 swaps" + dag, f"{cm(g['settle_real']['1'])} / {cm(g['settle_real']['64'])}",
     f"{cm(g2['settle_real']['1'])} / {cm(g2['settle_real']['64'])}"],
    ["EntropyAMM runtime bytes" + dag, cm(IM["runtime_bytes"]["EntropyAMM"]), cm(rb2["EntropyAMM"])],
    "MID",
    ["Tests: simulation / mpc / Noir / Foundry", f"{t['python']} / 0 / {t['noir']} / {t['foundry']['passed']}",
     f"{t2['python']} / {t2['mpc']} / {t2['noir']} / {t2['foundry']}"],
    ["Tests, total", str(t["python"] + t["noir"] + t["foundry"]["passed"]), str(t2["total"])]]
write_table("impl_versions", ["Metric", r"v1.0.0 (single coordinator)", r"v2.0.2 (2-of-3 committee)"], vrows, "lrr")

slope = (gs[16] - gs[1]) / 15
fig, ax = plt.subplots(figsize=(3.2, 2.2))
ns = sorted(gs)
ax.plot(ns, [gs[n] for n in ns], "-o", color=BLUE, lw=2, ms=5, mec="white", mew=0.8)
for n in (1, 4, 8, 16):
    ax.annotate(f"{gs[n]:,}", (n, gs[n]), textcoords="offset points", xytext=(5, -11) if n < 16 else (-5, -12),
                fontsize=6.5, color=INK, ha="left" if n < 16 else "right")
ax.text(1, max(gs.values()) * 1.02, f"slope {slope:,.0f} gates per slot", fontsize=7, color=MUTED)
ax.set_xlabel("override queue capacity (slots)")
ax.set_ylabel("UltraHonk gates")
ax.set_xticks(ns)
ax.set_ylim(0, max(gs.values()) * 1.15)
fig.savefig(FIG / "fig_gates.pdf", metadata={"CreationDate": None})
plt.close(fig)

# =========================================================================== v3 kill test and review probes
# Inputs: results/kill_test_{sprt,summary}.csv (historical run, unchanged) and the corrected-harness evidence in
# review/2026-12-02-kill-test/v2/results/ (see review/2026-12-02-kill-test/v2/RECORD.md for the commands).
V2 = ROOT / "review" / "2026-12-02-kill-test" / "v2" / "results"


def _rows(path):
    """Read a CSV; the large per-seed evidence files are committed gzipped, so fall back to <path>.gz."""
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        import gzip
        with gzip.open(str(path) + ".gz", "rt", newline="") as fh:
            return list(csv.DictReader(fh))
    with open(path) as fh:
        return list(csv.DictReader(fh))


_ks = {float(r["sigma"]): r for r in _rows(RES / "kill_test_summary.csv")}[0.13]
_krl = [r for r in _rows(RES / "kill_test_sprt.csv") if r["part"] == "rl"]  # clean has sigma 0, the others 0.13 rows used
_mean_phi = lambda cond: float(np.mean([float(r["phi"]) for r in _krl if r["condition"] == cond and
                                        (cond == "clean" or float(r["sigma"]) == 0.13)]))
_gap = _rows(V2 / "verifiable_gap_beta4e-7_T3e7_seeds.csv")
_fam = _rows(V2 / "s013_family_summary.csv")
_pun = {r["label"]: r for r in _rows(V2 / "s013_punish_episode_summary.csv")}
_sub = [r for r in _rows(V2 / "s013_subtier_seeds.csv") if r["label"] == "c-0.1tier_bern1.0"]
_sub_gain = float(np.mean([float(r["gain"]) for r in _sub]))
_sub_base = float(np.mean([float(r["V_comply"]) for r in _sub]))
num("KillCartelPhi", f"{float(_ks['cartel_phi']):.2f}")
num("KillRfPhi", f3(float(_ks["rl_rf_phi"])))
num("KillCleanPhi", f3(_mean_phi("clean")))
num("KillVerifPhi", f3(_mean_phi("verifiable")))
num("KillVerifSchedPhi", f3(float(np.mean([float(r["phi_continuous"]) for r in _gap[:20]]))))
num("KillFamilyN", str(len(_fam)))
num("KillFamilyNeg", str(sum(float(r["gain_mean"]) < 0 for r in _fam)))
num("KillPunishGain", f3(float(_pun["grid2"]["gain_mean"])))
num("KillSubtierGain", f"{_sub_gain:.2f}")
num("KillSubtierPct", f"{100 * _sub_gain / _sub_base:.1f}")

# =========================================================================== macros
lines =["% Generated by paper/build_figures.py from results/. Do not edit by hand."]
for k in sorted(NUM):
    lines.append(f"\\newcommand{{\\n{k}}}{{{NUM[k]}}}")
(OUT / "generated" / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"{len(NUM)} macros, tables: {sorted(p.name for p in TAB.iterdir())}, figures: {sorted(p.name for p in FIG.iterdir())}")
