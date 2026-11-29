"""Figures for the full CABLE manuscript. Reads paper_data.json only (see collect_paper_data.py).

    uv run --with matplotlib==3.10.* --with numpy python make_figures.py   -> figures/fig1.pdf ... fig5.pdf (+ .png previews)

Every figure is drawn at its printed size (6.5 in = LaTeX \\textwidth), so font sizes are the sizes on the page.
"""
import json
import random
import statistics as st
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
D = json.loads((HERE / "paper_data.json").read_text())
FD = D["fig_data"]

# Okabe-Ito based categorical palette (validated: lightness band, chroma, normal-vision separation; the one
# deutan pair in the 6-8 band, MEL-MLP/MEL-Ridge, always carries direct labels or distinct markers).
C = {"cable": "#0072B2", "nb": "#D55E00", "mlp": "#009E73", "ridge": "#CC79A7"}
GRAY, LIGHT, INK = "#6b6b6b", "#bdbdbd", "#222222"
NAME = {"cable": "CABLE", "nb": "NeuroBOLT", "mlp": "MEL-MLP", "ridge": "MEL-Ridge"}

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
    "axes.labelpad": 2.5, "mathtext.default": "regular",
})


def panel(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def boot_ci(x, n=10000, seed=0):
    rng = random.Random(seed)
    bs = sorted(st.fmean(rng.choice(x) for _ in x) for _ in range(n))
    return bs[int(0.025 * n)], bs[int(0.975 * n)]


def strip(ax, xpos, vals, color, marker="o", seed=0, width=0.13, size=7):
    rng = np.random.default_rng(seed)
    jit = rng.uniform(-width, width, len(vals))
    ax.scatter(np.full(len(vals), xpos) + jit, vals, s=size, color=color, alpha=0.55, lw=0, marker=marker, zorder=2)
    m = st.fmean(vals)
    lo, hi = boot_ci(vals)
    ax.plot([xpos + 0.22] * 2, [lo, hi], color=INK, lw=0.9, zorder=3, solid_capstyle="butt")
    ax.plot([xpos + 0.22], [m], marker="o", ms=3.4, color=INK, zorder=4)
    return m


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- Figure 1
def fig1():
    fig = plt.figure(figsize=(6.5, 3.2))
    top = fig.add_axes([0, 0.55, 1, 0.45])
    top.set_xlim(0, 6.5); top.set_ylim(0, 1.44); top.axis("off")
    boxes = [
        ("Scalp EEG", "26 channels\nresampled to 250 Hz\nt = 0 at the first\nvolume trigger", False),
        ("Band-limited features", "log power in 22 bins\nof 2 Hz (1-45 Hz) and\nspatial covariance in 7\nbands; each window ends\nat a 0.8 s bin edge", False),
        ("Causal self-alignment", "whiten each band by\nthe subject's running\nreference covariance,\nestimated from earlier\nEEG only", True),
        ("Lagged design", "running z-score, PCA\nfit on training subjects,\nwinsorize, lags of\n0.8-24 s before each\nfMRI volume", False),
        ("Ridge ensemble", "12 ridge members\n(8 aligned, 4 raw);\nmean of z-scored\npredictions for 7\nregional BOLD signals", False),
    ]
    w, gap, x0, y0, h = 1.13, 0.19, 0.06, 0.06, 1.06
    for i, (title, body, hl) in enumerate(boxes):
        x = x0 + i * (w + gap)
        fc = "#e6f0f8" if hl else "#f5f5f5"
        ec = C["cable"] if hl else "#9a9a9a"
        top.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=fc, ec=ec,
                                     lw=1.1 if hl else 0.6))
        top.text(x + w / 2, y0 + h - 0.1, title, ha="center", va="top", fontsize=7, fontweight="bold",
                 color=C["cable"] if hl else INK)
        top.text(x + w / 2, y0 + h - 0.33, body, ha="center", va="top", fontsize=6.2, linespacing=1.25)
        if i < len(boxes) - 1:
            top.add_patch(FancyArrowPatch((x + w + 0.02, y0 + h / 2), (x + w + gap - 0.02, y0 + h / 2),
                                          arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK))
    top.text(0.06, 1.28, "a", fontsize=9, fontweight="bold")
    top.text(0.24, 1.28, "CABLE: features, alignment and lags use only EEG recorded before the predicted fMRI volume",
             fontsize=7, va="baseline")

    # b: causal reference timeline (illustrative signal)
    ax = fig.add_axes([0.06, 0.11, 0.52, 0.33])
    rng = np.random.default_rng(3)
    t = np.linspace(0, 60, 3000)
    sig = np.convolve(rng.standard_normal(t.size), np.ones(12) / 12, mode="same") * 3.0
    sig += 0.6 * np.sin(2 * np.pi * 0.45 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.03 * t))
    sig = 1.9 * sig / np.abs(sig).max()
    tnow = 44.0
    for s0 in np.arange(0, 40.1, 8):
        if s0 + 8 <= tnow:
            ax.add_patch(Rectangle((s0, -2.25), 8, 4.5, fc="#d7e6f3", ec="white", lw=1.2, zorder=0))
    ax.add_patch(Rectangle((tnow - 2, -2.25), 2, 4.5, fc=C["cable"], alpha=0.35, ec="none", zorder=0))
    past = t <= tnow
    ax.plot(t[past], sig[past], color="#3a3a3a", lw=0.45)
    ax.plot(t[~past], sig[~past], color="#c8c8c8", lw=0.45)
    ax.axvline(tnow, color=C["cable"], lw=0.9)
    ax.set_xlim(0, 60); ax.set_ylim(-2.6, 3.4)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Time from the start of the recording (s)")
    ax.text(20, 2.55, "complete 8 s segments before t\n(running reference $R_b(t)$)", ha="center", va="bottom",
            fontsize=6.2, color="#28588a")
    ax.text(tnow - 0.4, 2.55, "window\nending at t", ha="right", va="bottom", fontsize=6.2, color=C["cable"])
    ax.text(53.5, 2.55, "later EEG\n(never used)", ha="center", va="bottom", fontsize=6.2, color="#8a8a8a")
    ax.text(tnow + 0.5, -2.5, "t", fontsize=7, color=C["cable"], va="bottom")
    panel(ax, "b", x=-0.08, y=1.02)

    # c: what alignment does (schematic, two channels)
    rng = np.random.default_rng(7)
    ax1 = fig.add_axes([0.665, 0.11, 0.14, 0.33]); ax2 = fig.add_axes([0.85, 0.11, 0.14, 0.33])
    covs = {"A": np.array([[2.4, 1.3], [1.3, 1.0]]), "B": np.array([[0.6, -0.25], [-0.25, 1.7]])}
    sty = {"A": dict(color="#3a3a3a", ls="-"), "B": dict(color="#8a8a8a", ls="--")}
    for k, Cv in covs.items():
        x = rng.multivariate_normal([0, 0], Cv, 160)
        w_, V = np.linalg.eigh(Cv); Wm = (V / np.sqrt(w_)) @ V.T
        for ax_, pts, cov in ((ax1, x, Cv), (ax2, x @ Wm.T, np.eye(2))):
            ax_.scatter(pts[:, 0], pts[:, 1], s=1.2, color=sty[k]["color"], alpha=0.35, lw=0)
            ev, evec = np.linalg.eigh(cov)
            ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
            ax_.add_patch(Ellipse((0, 0), 2 * 2 * np.sqrt(ev[1]), 2 * 2 * np.sqrt(ev[0]), angle=ang, fill=False,
                                  lw=0.9, **sty[k]))
    for ax_, ttl in ((ax1, "before alignment"), (ax2, "after alignment")):
        ax_.set_xlim(-4.2, 4.2); ax_.set_ylim(-4.2, 4.2); ax_.set_aspect("equal")
        ax_.set_xticks([]); ax_.set_yticks([])
        ax_.set_xlabel("channel 1", labelpad=1.5)
        if ax_ is ax1:
            ax_.set_ylabel("channel 2", labelpad=1.5)
        ax_.set_title(ttl, fontsize=6.5, pad=2)
    ax2.text(0, -4.0, "same readout\nfits both", ha="center", fontsize=6, color=INK, va="bottom")
    ax1.text(3.9, 3.4, "subject A", ha="right", fontsize=6, color="#3a3a3a")
    ax1.text(-3.9, -3.9, "subject B", ha="left", fontsize=6, color="#8a8a8a")
    fig.add_artist(FancyArrowPatch((0.812, 0.275), (0.843, 0.275), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=7, lw=0.8, color=INK))
    panel(ax1, "c", x=-0.42, y=1.02)
    save(fig, "fig1")


# ---------------------------------------------------------------------------------------------------- Figure 2
def fig2():
    fig = plt.figure(figsize=(6.5, 2.45))
    # a: 20 fresh splits, paired
    ax = fig.add_axes([0.075, 0.2, 0.235, 0.66])
    order = [("nb", "neurobolt"), ("ridge", "mel_ridge"), ("mlp", "mel_mlp"), ("cable", "ours")]
    c1b = FD["C1b"]
    splits = sorted(c1b["ours"])
    for sp in splits:
        ax.plot(range(4), [c1b[k][sp] for _, k in order], color=LIGHT, lw=0.5, zorder=1)
    for i, (c, k) in enumerate(order):
        v = [c1b[k][sp] for sp in splits]
        ax.scatter([i] * len(v), v, s=8, color=C[c], lw=0, zorder=2)
        m = st.fmean(v)
        ax.plot([i - 0.28, i + 0.28], [m, m], color=INK, lw=1.3, zorder=3)
        ax.text(i, 0.565, f"{m:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(["NeuroBOLT", "MEL-\nRidge", "MEL-\nMLP", "CABLE"])
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.18, 0.59)
    ax.set_ylabel("Mean r over test scans")
    ax.set_title("20 fresh subject-disjoint splits", pad=4)
    fig.text(0.005, 0.95, "a", fontsize=9, fontweight="bold")

    # b: leave-one-subject-out, per subject
    ax = fig.add_axes([0.41, 0.2, 0.235, 0.66])
    c1a = FD["C1a"]; subs = sorted(c1a["ours"])
    ax.plot([-0.05, 0.75], [-0.05, 0.75], color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    cs = D["confirm_summary"]["C1a"]
    ax.scatter([c1a["neurobolt"][s] for s in subs], [c1a["ours"][s] for s in subs], s=11, color=C["nb"], lw=0,
               alpha=0.85, label=f"vs NeuroBOLT ({cs['ours_vs_neurobolt']['wins']}/22 above)", zorder=3)
    ax.scatter([c1a["mel_mlp"][s] for s in subs], [c1a["ours"][s] for s in subs], s=11, color=C["mlp"], lw=0,
               marker="^", alpha=0.85, label=f"vs MEL-MLP ({cs['ours_vs_mel_mlp']['wins']}/22 above)", zorder=2)
    ax.set_xlim(-0.05, 0.72); ax.set_ylim(-0.05, 0.72)
    ax.set_xticks([0, 0.2, 0.4, 0.6]); ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Baseline r (held-out subject)"); ax.set_ylabel("CABLE r (held-out subject)")
    ax.legend(loc="lower right", handletextpad=0.1, borderaxespad=0.0, labelspacing=0.3)
    ax.text(0.03, 0.66, "CABLE better", ha="left", fontsize=6.2, color=GRAY)
    ax.set_title("Leave one subject out (22 subjects)", pad=4)
    ax.set_aspect("equal", adjustable="box")
    fig.text(0.345, 0.95, "b", fontsize=9, fontweight="bold")

    # c: per region, LOSO
    ax = fig.add_axes([0.795, 0.2, 0.19, 0.66])
    pr = FD["per_roi_c1a"]
    names = ["Cuneus", "Heschl's gyrus", "MFG, anterior", "Precuneus, ant.", "Putamen", "Thalamus", "Global signal"]
    y = np.arange(len(names))[::-1]
    for j in range(len(names)):
        vals = [pr["neurobolt"][j], pr["mel_mlp"][j], pr["ours"][j]]
        ax.plot([min(vals), max(vals)], [y[j]] * 2, color=LIGHT, lw=1.0, zorder=1)
    for key, c, mk in (("neurobolt", "nb", "o"), ("mel_mlp", "mlp", "^"), ("ours", "cable", "o")):
        ax.scatter(pr[key], y, s=13, color=C[c], marker=mk, lw=0, zorder=2, label=NAME[c])
        ax.text(pr[key][0], y[0] + 0.45, {"neurobolt": "NB", "mel_mlp": "MEL", "ours": "CABLE"}[key], ha="center",
                va="bottom", fontsize=5.8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0.2, 0.56); ax.set_xticks([0.2, 0.3, 0.4, 0.5]); ax.set_ylim(-0.5, len(names) - 0.1)
    ax.set_xlabel("Mean r over 29 scans")
    ax.set_title("Per region", pad=4)
    fig.text(0.665, 0.95, "c", fontsize=9, fontweight="bold")
    save(fig, "fig2")


# ---------------------------------------------------------------------------------------------------- Figure 3
def fig3():
    fig = plt.figure(figsize=(6.5, 4.6))
    cs3 = D["confirm_summary"]["C3"]; c4 = D["c4_summary"]
    sets = [
        ("a", "OpenNeuro ds003768 (33 adults, rest)", [0.065, 0.585, 0.43, 0.34],
         [("nb", cs3["neurobolt_v26"]["by_subject"]), ("ridge", cs3["mel_ridgev26_"]["by_subject"]),
          ("mlp", cs3["mel_mlpv26_"]["by_subject"]), ("cable", cs3["oursv26_"]["by_subject"])],
         [("nb", FD["zeroshot_by_subject"]["neurobolt"]), ("cable", cs3["zeroshot_ours_nb_to_ds003768"]["by_subject"])],
         (-0.12, 0.8)),
        ("b", "OpenNeuro ds000116 (17 adults, oddball task)", [0.565, 0.585, 0.42, 0.34],
         [("nb", c4["neurobolt_v26"]["by_subject"]), ("ridge", c4["mel_ridgev26_"]["by_subject"]),
          ("mlp", c4["mel_mlpv26_"]["by_subject"]), ("cable", c4["oursv26_"]["by_subject"])],
         [("nb", c4["neurobolt_zeroshot"]["by_subject"]), ("cable", c4["zeroshot_ours_nb_to_ds000116"]["by_subject"])],
         (-0.12, 0.8)),
    ]
    for letter, title, rect, indata, zs, ylim in sets:
        ax = fig.add_axes(rect)
        labels = []
        for i, (c, byS) in enumerate(indata):
            m = strip(ax, i, list(byS.values()), C[c], seed=i)
            labels.append(NAME[c].replace("-", "-\n"))
        for j, (c, byS) in enumerate(zs):
            m = strip(ax, 5 + 1.25 * j, list(byS.values()), C[c], seed=10 + j)
            labels.append(NAME[c].replace("-", "-\n"))
        ax.axvline(4.05, color=LIGHT, lw=0.6)
        ax.set_xticks([0, 1, 2, 3, 5, 6.25]); ax.set_xticklabels(labels, fontsize=6)
        ax.set_xlim(-0.55, 6.85); ax.set_ylim(*ylim)
        ax.axhline(0, color=LIGHT, lw=0.5, zorder=0)
        ax.set_ylabel("r per participant")
        ax.text(1.5, ylim[1], "trained within the dataset", ha="center", va="top", fontsize=6.2, color=GRAY)
        ax.text(5.72, ylim[1], "zero-shot\n(NeuroBOLT data only)", ha="center", va="top", fontsize=6.2, color=GRAY)
        ax.set_title(title, pad=4)
        panel(ax, letter, x=-0.14)

    # c: forest plot of paired gains (per subject)
    ax = fig.add_axes([0.335, 0.08, 0.5, 0.36])
    cs = D["confirm_summary"]; zsS = D["zeroshot_summary"]; sl = D["c1b_subject_level"]["ours_vs"]
    rows = [
        ("NeuroBOLT data, 20 fresh splits", (sl["neurobolt"], "n"), (sl["mel_mlp"], "n")),
        ("NeuroBOLT data, leave one subject out", (cs["C1a"]["ours_vs_neurobolt"], "n"), (cs["C1a"]["ours_vs_mel_mlp"], "n")),
        ("ds003768, trained within the dataset", (cs["C3"]["oursv26__vs_neurobolt_v26"], "n"),
         (cs["C3"]["oursv26__vs_mel_mlpv26_"], "n")),
        ("ds003768, zero-shot", (zsS["zeroshot_ours_vs_neurobolt"], "n"), None),
        ("ds000116, trained within the dataset", (c4["oursv26__vs_neurobolt_v26"], "n"), (c4["oursv26__vs_mel_mlpv26_"], "n")),
        ("ds000116, zero-shot", (c4["zeroshot_ours_nb_to_ds000116_vs_neurobolt_zeroshot"], "n"), None),
    ]
    y = np.arange(len(rows))[::-1].astype(float)
    for yi, (lab, a, b) in zip(y, rows):
        for comp, off, c, mk in ((a, 0.17, "nb", "o"), (b, -0.17, "mlp", "^")):
            if comp is None:
                continue
            r = comp[0]
            ax.plot(r["ci95"], [yi + off] * 2, color=C[c], lw=1.1, solid_capstyle="butt")
            ax.plot([r["gain"]], [yi + off], marker=mk, ms=4, color=C[c], lw=0)
            ax.text(0.174, yi + off, f"{r['wins']}/{r['n']}", va="center", fontsize=6.2, color=C[c])
    ax.text(0.174, y[0] + 0.55, "participants\nwith CABLE\nbetter", va="bottom", fontsize=6, color=GRAY)
    ax.axvline(0, color=GRAY, lw=0.6, ls=(0, (3, 2)))
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-0.03, 0.17); ax.set_ylim(-0.6, len(rows) - 0.3); ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.set_xlabel("Gain in r, CABLE minus baseline (mean over participants, 95% CI)")
    ax.plot([], [], marker="o", color=C["nb"], ls="-", lw=1.1, ms=4, label="vs NeuroBOLT")
    ax.plot([], [], marker="^", color=C["mlp"], ls="-", lw=1.1, ms=4, label="vs MEL-MLP")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), handlelength=1.6)
    panel(ax, "c", x=-0.62)
    save(fig, "fig3")


# ---------------------------------------------------------------------------------------------------- Figure 4
def fig4():
    fig = plt.figure(figsize=(6.5, 2.4))
    # a: development ablation (dot plot; the axis does not start at zero, so no bars)
    ax = fig.add_axes([0.215, 0.2, 0.16, 0.68])
    rows = [("MEL-Ridge (reimpl.)", 0.311, C["ridge"]), ("MEL-MLP ensemble (reimpl.)", 0.324, C["mlp"]),
            ("Ridge, unaligned spectra", 0.347, GRAY), ("+ frequency-specific alignment", 0.375, C["cable"]),
            ("+ re-centered band covariances", 0.386, C["cable"]), ("Unaligned 4-member ensemble", 0.378, GRAY),
            ("CABLE (12 members, frozen)", 0.4045, C["cable"]), ("+ 4 further feature families*", 0.4091, LIGHT)]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, c) in zip(y, rows):
        ax.plot([0.30, v], [yi, yi], color="#e3e3e3", lw=0.8, zorder=0)
        ax.scatter([v], [yi], s=16, color=c, lw=0, zorder=2)
        ax.text(v + 0.004, yi, f"{v:.3f}".rstrip("0") if v not in (0.4045,) else "0.405", va="center", fontsize=6.2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0.30, 0.43); ax.set_xticks([0.30, 0.35, 0.40])
    ax.set_xlabel("Development r (17 subjects)")
    panel(ax, "a", x=-1.3)

    # b: data efficiency
    ax = fig.add_axes([0.47, 0.2, 0.2, 0.68])
    eff = D["efficiency"]; ns = [4, 8, 12, 16]
    for m, c, mk, lab in (("ours", "cable", "o", "CABLE"), ("mel_ridge", "ridge", "s", "MEL-Ridge")):
        mu = [eff[m][str(n)]["mean"] for n in ns]
        ax.plot(ns, mu, color=C[c], marker=mk, ms=3.5, lw=1.2, label=lab)
        for n, v in zip(ns, mu):
            ax.text(n, v + (0.008 if m == "ours" else -0.008), f"{v:.2f}", ha="center",
                    va="bottom" if m == "ours" else "top", fontsize=5.8, color=INK)
    ax.axhline(eff["mel_ridge"]["16"]["mean"], color=C["ridge"], lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks(ns); ax.set_xlim(2.5, 17.5); ax.set_ylim(0.22, 0.42)
    ax.set_xlabel("Training subjects"); ax.set_ylabel("Development r (held-out subject)")
    ax.legend(loc="lower right", handlelength=1.8)
    panel(ax, "b", x=-0.3)

    # c: within-scan vs cross-subject accuracy
    ax = fig.add_axes([0.775, 0.2, 0.2, 0.68])
    cvw = FD["cross_vs_within"]
    xs = [v[1] for v in cvw.values()]; ys = [v[0] for v in cvw.values()]
    ax.plot([0, 0.9], [0, 0.9], color=GRAY, lw=0.6, ls=(0, (3, 2)))
    ax.scatter(xs, ys, s=12, color=C["cable"], lw=0, alpha=0.85)
    for scan, tx, ty, ha in (("sub03-scan02", 0.6, 0.05, "left"), ("sub20-scan01", 0.62, 0.2, "left"),
                             ("sub10-scan02", 0.12, 0.0, "left")):
        cr, wi = cvw[scan]
        ax.annotate(scan.replace("-scan0", ", scan "), (wi, cr), (tx, ty), fontsize=5.8, ha=ha, va="center",
                    color=GRAY, arrowprops=dict(arrowstyle="-", lw=0.4, color=GRAY))
    ax.set_xlim(-0.05, 0.9); ax.set_ylim(-0.05, 0.9); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.4, 0.8]); ax.set_yticks([0, 0.4, 0.8])
    ax.set_xlabel("r, own scan in training"); ax.set_ylabel("r, subject never seen")
    panel(ax, "c", x=-0.34)
    save(fig, "fig4")


# ---------------------------------------------------------------------------------------------------- Figure 5
def fig5():
    fig = plt.figure(figsize=(6.5, 2.45))
    rv = {v["variant"]: v["per_subject"] for v in D["reverse_controls"]}
    ax = fig.add_axes([0.075, 0.24, 0.4, 0.64])
    groups = [("band5", "null_band5", 0, "Band power\n(median of 130 targets)"),
              ("global_alpha", "null_alpha", 4, "Scalp-mean alpha power")]
    ticks, labels = [], []
    for key, nkey, x0, glab in groups:
        for j, (vals, c, lab) in enumerate(((rv["full_k20"][key], C["cable"], "regional\n+ global"),
                                            (rv["globals_only"][key], GRAY, "global\nonly"),
                                            (rv["full_k20"][nkey], LIGHT, "circular\nshift"))):
            strip(ax, x0 + j, list(vals.values()), c, seed=x0 + j)
            ticks.append(x0 + j); labels.append(lab)
        ax.text(x0 + 1, 0.9, glab, ha="center", va="top", fontsize=6.5)
    ax.axhline(0, color=LIGHT, lw=0.5, zorder=0)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=6)
    ax.set_xlim(-0.55, 6.7); ax.set_ylim(-0.1, 0.9)
    ax.set_ylabel("r per held-out subject")
    ax.set_title("fMRI to EEG, leave one subject out (22 subjects)", pad=4)
    panel(ax, "a", x=-0.13)

    ax = fig.add_axes([0.6, 0.24, 0.36, 0.64])
    b10 = D["b10_summary"]
    meth = [("ours", "Ridge (ours)", C["cable"], "o"), ("transcoder", "Transcoder", "#444444", "D"),
            ("mlp", "MLP", "#7a7a7a", "s"), ("tcn", "TCN", "#7a7a7a", "^"), ("gru", "GRU", "#7a7a7a", "v"),
            ("transformer", "Transformer", "#7a7a7a", "P")]
    sets = [("S1", "NeuroBOLT data\n20 fresh splits"), ("S2", "ds003768\nwithin dataset"), ("S3", "ds003768\nzero-shot")]
    offs = np.linspace(-0.3, 0.3, len(meth))
    for i, (s, _) in enumerate(sets):
        for (k, lab, c, mk), o in zip(meth, offs):
            v = b10[s]["median_r"]["means"][k]
            ax.scatter([i + o], [v], s=16 if k == "ours" else 12, color=c, marker=mk, lw=0, zorder=3,
                       label=lab if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([s[1] for s in sets], fontsize=6)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.15, 0.44); ax.set_yticks([0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
    ax.set_ylabel("Median r over EEG targets")
    ax.set_title("Registered fMRI-to-EEG benchmark", pad=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, handletextpad=0.1, columnspacing=0.9,
              labelspacing=0.25, fontsize=6)
    panel(ax, "b", x=-0.2)
    save(fig, "fig5")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("figures written to", OUT)
