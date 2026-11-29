"""BRIDGE-009 C2: NeuroBOLT intra-scan protocol (Modal).

Cuts reproduce NeuroBOLT get_datasets.py exactly. 567 windows = volumes 8..574; train idx 0..452 (volumes 8..460);
gap of ceil(20/2.1) = 10 windows; val idx 463..508 (volumes 471..516); gap of 10; test idx 519..566 (volumes 527..574).

Variants (ours, strictly causal features):
  OWN     ridge trained on the scan's own train part only; alpha on its own val part.
  POOLED  ridge trained on the train parts of ALL scans (no val/test part of any scan is used for fitting), with the
          target scan's train rows weighted w; alpha and w chosen on the target scan's val part.
Scores: Pearson r on the test volumes against NeuroBOLT-exact targets (Ynb), mean over 7 ROIs, then over scans.

    modal run b9intra.py --scope dev        (17 development subjects only)
    modal run b9intra.py --scope all        (C2 confirmation, all 29 scans; frozen config only)
"""
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("cable-b9intra")
volume = modal.Volume.from_name("cable-data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.2.6", "scipy==1.18.1")
         .add_local_file(HERE / "b9lib.py", "/root/b9lib.py"))
TRAIN_V, VAL_V, TEST_V = (8, 460), (471, 516), (527, 574)
CFGS = {
    "cf2cc72_40": dict(fams=["cf2", "cc7_2"], pca_k=40, hp=0.002, lp=None, n_lags=30, lag0=1, winsor=3.0),
    "cf2_30": dict(fams=["cf2"], pca_k=30, hp=0.002, lp=None, n_lags=30, lag0=1, winsor=3.0),
    "cc72_30": dict(fams=["cc7_2"], pca_k=30, hp=0.002, lp=None, n_lags=30, lag0=1, winsor=3.0),
    "cf4cc74_40": dict(fams=["cf4", "cc7_4"], pca_k=40, hp=0.002, lp=None, n_lags=30, lag0=1, winsor=3.0),
}


def row_of(k):
    import numpy as np
    return np.clip(np.round(np.asarray(k) * 2.1 / 0.8 - 0.5).astype(int), 0, None)


@app.function(image=image, cpu=8.0, memory=32768, timeout=3600, volumes={"/evidence": volume}, max_containers=40)
def run_cfg(name: str, cfg: dict, scope: str) -> dict:
    import numpy as np
    import b9lib
    runs = b9lib.load_cache()
    if scope == "dev":
        runs = [r for r in runs if r["sub"] not in b9lib.NB_TEST_SUBS]
    ynb = {r["run"]: np.load(f"/evidence/bridge009/mel/{r['run']}.npz")["Ynb"] for r in runs}
    feats = {i: b9lib.featurize(r, cfg) for i, r in enumerate(runs)}
    D, minrow = b9lib.build_designs(runs, feats, list(range(len(runs))), cfg)    # PCA on EEG only (no labels)
    r_tr = {i: np.arange(max(row_of(TRAIN_V[0]), minrow), row_of(TRAIN_V[1]) + 1) for i in range(len(runs))}
    r_tr = {i: v[runs[i]["valid"][v]] for i, v in r_tr.items()}
    kv = np.arange(VAL_V[0], VAL_V[1] + 1); kt = np.arange(TEST_V[0], TEST_V[1] + 1)
    XX = {i: D[i][r_tr[i]].T @ D[i][r_tr[i]] for i in range(len(runs))}
    XY = {i: D[i][r_tr[i]].T @ runs[i]["Y7"][r_tr[i]] for i in range(len(runs))}
    XXa, XYa = sum(XX.values()), sum(XY.values())
    grid = b9lib.GRID
    out = {}
    for i, r in enumerate(runs):
        Pv = lambda W: D[i][row_of(kv)] @ W
        Pt = lambda W: D[i][row_of(kt)] @ W
        yv, yt = ynb[r["run"]][kv], ynb[r["run"]][kt]
        res = {}
        # OWN
        best = (-9, None)
        for a in grid:
            W = np.linalg.solve(XX[i] + a * np.eye(len(XX[i])), XY[i])
            v = np.mean(b9lib.corr_cols(Pv(W), yv))
            if v > best[0]:
                best = (v, W)
        res["own"] = b9lib.corr_cols(Pt(best[1]), yt).tolist()
        # POOLED (target scan weight w)
        best = (-9, None, None)
        for w in (1, 3, 10, 30):
            A = XXa + (w - 1) * XX[i]; B = XYa + (w - 1) * XY[i]
            ev, EV = np.linalg.eigh(A); C = EV.T @ B
            for a in grid:
                W = EV @ (C / (ev + a)[:, None])
                v = np.mean(b9lib.corr_cols(Pv(W), yv))
                if v > best[0]:
                    best = (v, W, (w, a))
        res["pooled"] = b9lib.corr_cols(Pt(best[1]), yt).tolist(); res["pooled_wa"] = list(best[2])
        # POPULATION ONLY (other subjects' train parts) for reference
        oth = [j for j, q in enumerate(runs) if q["sub"] != r["sub"]]
        A = sum(XX[j] for j in oth); B = sum(XY[j] for j in oth); ev, EV = np.linalg.eigh(A); C = EV.T @ B
        best = (-9, None)
        for a in grid:
            W = EV @ (C / (ev + a)[:, None]); v = np.mean(b9lib.corr_cols(Pv(W), yv))
            if v > best[0]:
                best = (v, W)
        res["population"] = b9lib.corr_cols(Pt(best[1]), yt).tolist()
        # PRIOR-CENTRED (round 2): own ridge on the residual of the population model, i.e. shrink toward W_pop
        Wp = best[1]; R = XY[i] - XX[i] @ Wp; evo, EVo = np.linalg.eigh(XX[i]); Co = EVo.T @ R
        bestp = (-9, None)
        for a in grid + [g * 100 for g in grid[-3:]]:
            W = Wp + EVo @ (Co / (evo + a)[:, None]); v = np.mean(b9lib.corr_cols(Pv(W), yv))
            if v > bestp[0]:
                bestp = (v, W)
        res["prior"] = b9lib.corr_cols(Pt(bestp[1]), yt).tolist()
        out[r["run"]] = res
    summ = {v: float(np.mean([np.mean(o[v]) for o in out.values()])) for v in ("own", "pooled", "population", "prior")}
    by_roi = {v: np.mean([o[v] for o in out.values()], 0).round(4).tolist() for v in ("own", "pooled", "population", "prior")}
    return {"name": name, "scope": scope, "summary": summ, "by_roi": by_roi, "per_scan": out}


@app.local_entrypoint()
def main(scope: str = "dev", only: str = ""):
    cf = {k: v for k, v in CFGS.items() if not only or k in only.split(",")}
    res = list(run_cfg.starmap([(k, v, scope) for k, v in cf.items()], return_exceptions=True))
    path = HERE / "results" / f"intra_{scope}_r2.json"
    path.write_text(json.dumps([r if isinstance(r, dict) else {"error": repr(r)[:400]} for r in res], indent=1))
    for r in res:
        if isinstance(r, dict):
            print(r["name"], {k: round(v, 4) for k, v in r["summary"].items()}, r["by_roi"]["pooled"])
        else:
            print("ERR", repr(r)[:400])
