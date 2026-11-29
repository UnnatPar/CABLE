"""BRIDGE-009 round 2 (development only): second-level temporal / cross-ROI stacking over the 12 frozen members'
saved nested-LOSO development predictions (17 development subjects; NeuroBOLT test subjects never touched).

For held-out subject s, a ridge maps causal lags 0..L-1 of the z-scored member predictions (optionally of all 7 ROIs)
to each ROI's target; it is fit on the other 16 subjects' out-of-fold predictions, alpha by 4-fold inner subject CV.
(Approximate nesting, as in b9dev.eval_stack: those predictions came from models that also saw s.)

    modal run b9tstack.py
"""
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("cable-b9tstack")
volume = modal.Volume.from_name("cable-data")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.18.1")
         .add_local_file(HERE / "b9lib.py", "/root/b9lib.py"))
FROZEN_DEV = ["fa_cf2_rc72_40", "fa_cf2_cc72_40", "ea_cf2_rc72_40", "fa_cf4_rc74_40", "fa_s2_20", "ea_cf2cc72_40",
              "fa1_cf4_25", "ea_cf4cc74_40", "k_cf2cc72_40", "k_cf4cc74_40", "k_cf2_20", "k_cc72_30"]
VARIANTS = {
    "mean_L1_own": dict(collapse=True, L=1, cross=False),     # = the frozen equal-weight ensemble (reference)
    "mean_L4_own": dict(collapse=True, L=4, cross=False),
    "mean_L8_own": dict(collapse=True, L=8, cross=False),
    "mean_L1_cross": dict(collapse=True, L=1, cross=True),
    "mean_L4_cross": dict(collapse=True, L=4, cross=True),
    "mean_L8_cross": dict(collapse=True, L=8, cross=True),
    "mem_L1_own": dict(collapse=False, L=1, cross=False),
    "mem_L4_own": dict(collapse=False, L=4, cross=False),
    "mem_L1_cross": dict(collapse=False, L=1, cross=True),
    "mem_L4_cross": dict(collapse=False, L=4, cross=True),
}
GRID = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]


@app.function(image=image, cpu=8.0, memory=32768, timeout=3600, volumes={"/evidence": volume}, max_containers=20)
def run(name: str, v: dict) -> dict:
    import numpy as np
    import b9lib
    pl = []
    for m in FROZEN_DEV:
        z = np.load(f"/evidence/bridge009/dev/{m}.npz"); d = {}
        for key in z.files:
            run_, f = key.split("__"); d.setdefault(run_, {})[f] = z[key]
        pl.append(d)
    runs = sorted(set.intersection(*[set(p) for p in pl]))
    X, Y, rows = {}, {}, {}
    for r in runs:
        n = min(len(p[r]["P"]) for p in pl)
        M = np.stack([b9lib._zs(p[r]["P"][:n]) for p in pl], 2)            # (n, 7, members)
        if v["collapse"]:
            M = b9lib._zs(M.mean(2))[:, :, None]                            # frozen ensemble, then refine
        lagged = [np.vstack([np.repeat(M[:1], l, 0), M[:n - l]]) if l else M for l in range(v["L"])]
        X[r] = np.stack(lagged, 3)                                          # (n, 7, members, L)
        Y[r] = b9lib._zs(pl[0][r]["Y"][:n]); rows[r] = pl[0][r]["rows"][:n]
    sub = lambda r: r.split("-scan")[0]
    def design(r, j):
        A = X[r] if v["cross"] else X[r][:, j:j + 1]
        return A.reshape(len(A), -1)
    G = {(q, j): (design(q, j).T @ design(q, j), design(q, j).T @ Y[q][:, j]) for q in runs for j in range(7)}
    def fit(qs, j, a):
        A = sum(G[q, j][0] for q in qs); b = sum(G[q, j][1] for q in qs)
        return np.linalg.solve(A + a * np.eye(len(A)), b)
    out = {}
    for r in runs:
        s = sub(r); oth = [q for q in runs if sub(q) != s]; osubs = sorted({sub(q) for q in oth})
        folds = [osubs[i::4] for i in range(4)]
        P = np.zeros_like(Y[r])
        for j in range(7):
            best, ba = -9, GRID[0]
            for a in GRID:                                                  # inner subject CV for alpha
                sc = []
                for fs in folds:
                    tr = [q for q in oth if sub(q) not in fs]; te = [q for q in oth if sub(q) in fs]
                    w = fit(tr, j, a)
                    sc += [np.corrcoef(design(q, j) @ w, Y[q][:, j])[0, 1] for q in te]
                if np.mean(sc) > best:
                    best, ba = np.mean(sc), a
            P[:, j] = design(r, j) @ fit(oth, j, ba)
        out[r] = {"P": P, "Y": Y[r], "rows": rows[r]}
    return {"name": "TSTACK_" + name, "cfg": v, **b9lib.score(out)}


@app.local_entrypoint()
def main():
    log = HERE / "results" / "dev_log.jsonl"
    with log.open("a", encoding="utf-8") as fh:
        for r in run.starmap(list(VARIANTS.items()), return_exceptions=True):
            if isinstance(r, dict):
                r["logged"] = time.strftime("%Y-%m-%d %H:%M"); fh.write(json.dumps(r) + "\n")
                print(f"{r['name']:<28} {r['mean']:.4f}  roi {r['by_roi']}")
            else:
                print("ERROR", repr(r)[:400])
