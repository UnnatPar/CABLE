"""BRIDGE-009 round 2 diagnostic (development only): how much of the between-subject gap is timing?
For each development run, correlate the frozen ensemble's nested-LOSO prediction with the target at shifts of
-6..+6 TRs (oracle per-subject shift, using labels: an upper bound, not a method).

    modal run b9shift.py
"""
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("cable-b9shift")
volume = modal.Volume.from_name("cable-data")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.18.1")
         .add_local_file(HERE / "b9lib.py", "/root/b9lib.py"))
FROZEN_DEV = ["fa_cf2_rc72_40", "fa_cf2_cc72_40", "ea_cf2_rc72_40", "fa_cf4_rc74_40", "fa_s2_20", "ea_cf2cc72_40",
              "fa1_cf4_25", "ea_cf4cc74_40", "k_cf2cc72_40", "k_cf4cc74_40", "k_cf2_20", "k_cc72_30"]


@app.function(image=image, cpu=4.0, memory=16384, timeout=1800, volumes={"/evidence": volume})
def diag() -> dict:
    import numpy as np
    import b9lib
    pl = []
    for m in FROZEN_DEV:
        z = np.load(f"/evidence/bridge009/dev/{m}.npz"); d = {}
        for key in z.files:
            run_, f = key.split("__"); d.setdefault(run_, {})[f] = z[key]
        pl.append(d)
    ens = b9lib.ensemble([{k: p[k] for k in set.intersection(*[set(q) for q in pl])} for p in pl])
    out = {}
    for r, v in sorted(ens.items()):
        P, Y = v["P"], v["Y"]; n = len(P)
        rs = {}
        for s in range(-6, 7):                                     # s > 0: prediction delayed by s TRs
            a, b = (P[:n - s], Y[s:]) if s >= 0 else (P[-s:], Y[:n + s])
            rs[s] = float(np.mean(b9lib.corr_cols(a, b)))
        best = max(rs, key=rs.get)
        perroi = []
        for j in range(7):                                         # oracle shift per ROI
            bj = []
            for s in range(-6, 7):
                a, b = (P[:n - s, j], Y[s:, j]) if s >= 0 else (P[-s:, j], Y[:n + s, j])
                bj.append(np.corrcoef(a, b)[0, 1])
            perroi.append(max(bj))
        out[r] = {"r0": rs[0], "best_shift": best, "r_best": rs[best], "r_best_per_roi": float(np.mean(perroi))}
    return out


@app.local_entrypoint()
def main():
    import json
    import statistics as st
    o = diag.remote()
    (HERE / "results" / "shift_diag.json").write_text(json.dumps(o, indent=1))
    for r, v in o.items():
        print(f"{r}  r0 {v['r0']:.3f}  best shift {v['best_shift']:+d}  r {v['r_best']:.3f}  per-ROI oracle {v['r_best_per_roi']:.3f}")
    print("mean r0 %.4f  oracle common shift %.4f  oracle per-ROI shift %.4f" % (
        st.mean(v["r0"] for v in o.values()), st.mean(v["r_best"] for v in o.values()),
        st.mean(v["r_best_per_roi"] for v in o.values())))
