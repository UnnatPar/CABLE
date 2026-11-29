"""BRIDGE-009 C4 (Modal): second external dataset ds000116 (A12), 6-fold subject-grouped CV, frozen methods only, TR 2.0.
Generated from b9c3.py; C3 docstring follows.

  ours        frozen A6 ensemble on native 30 channels (primary) and on the VU-26 input (like-for-like)
  mel_ridge   MEL reimplementation (A1), native and VU-26
  mel_mlp     MEL-MLP seed ensemble, native and VU-26
  zeroshot    ours trained on all 29 NeuroBOLT-data scans (26 VU channels), tested on every ds003768 run (VU-26)

Scored per A3/A7: NeuroBOLT-format TR targets, volumes 12..285.

    modal run b9c3.py --methods ours,mel_ridge,mel_mlp,zeroshot
"""
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("cable-b9c4")
volume = modal.Volume.from_name("cable-data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.2.6", "scipy==1.18.1", "torch==2.8.0")
         .add_local_file(HERE / "b9lib.py", "/root/b9lib.py")
         .add_local_file(HERE / "b9mel.py", "/root/b9mel.py")
         .add_local_file(HERE / "b9confirm.py", "/root/b9confirm.py"))
ROOT = "/evidence/bridge009/ds000116/cache3"


def load_ext(prefix=""):
    """ds003768 runs in b9lib run-dict format, keyed subNN-scan0R; `prefix` selects native ('') or VU-26 ('v26_')."""
    import numpy as np
    runs = []
    for f in sorted(Path(ROOT).glob("*.npz")):
        name = f.stem                                                    # already subNN-scanMM
        z = np.load(f)
        r = {"run": name, "sub": name.split("-scan")[0], "valid": np.isfinite(z[prefix + "cf2"]).all(1),
             "Y7": z["Y7"], "Ynb": z["Ynb"]}
        for k in z.files:
            if k.startswith(prefix) and not k.endswith("mel_zp"):
                r[k[len(prefix):]] = z[k]
        r["mel"] = z[prefix + "mel_zp"].reshape(len(z[prefix + "mel_zp"]), -1).astype(np.float64)
        runs.append(r)
    return runs


def score_ext(P, Ynb):
    import numpy as np
    import b9lib
    ks = np.arange(12, min(len(Ynb), len(P) + 12))
    return b9lib.corr_cols(P[:len(ks)], Ynb[ks]).tolist()


@app.function(image=image, cpu=8.0, memory=49152, timeout=7200, volumes={"/evidence": volume}, max_containers=40)
def ours_fold(fold: dict, prefix: str, allowed: list) -> dict:
    import numpy as np
    import b9confirm
    import b9lib
    b9lib.TR = 2.0
    runs = [r for r in load_ext(prefix) if r["run"] in allowed]
    b9confirm.KS = list(range(12, min(len(r["Ynb"]) for r in runs)))
    te = [i for i, r in enumerate(runs) if r["run"] in fold["test"]]
    tr = [i for i, r in enumerate(runs) if r["run"] not in fold["test"]]
    P, members = b9confirm.ours_predict(runs, tr, te)
    per = {runs[i]["run"]: b9lib.corr_cols(P[runs[i]["run"]], runs[i]["Ynb"][b9confirm.KS]).tolist() for i in te}
    return {"fold": fold["name"], "method": f"ours{prefix or '_native'}", "per_scan": per, "members": members}


@app.function(image=image, cpu=16.0, memory=32768, timeout=7200, volumes={"/evidence": volume}, max_containers=40)
def mel_fold(fold: dict, prefix: str, readout: str, allowed: list) -> dict:
    import torch
    import b9mel
    rl = [r for r in load_ext(prefix) if r["run"] in allowed]
    runs = {r["run"]: {"X": r["mel"], "Y": r["Ynb"].astype(float)} for r in rl}
    test = [s for s in runs if s in fold["test"]]; val = [s for s in runs if s in fold["val"]]
    train = [s for s in runs if s not in test and s not in val]
    res = b9mel.mel_fit_predict(runs, train, val, test, readout, dev="cuda" if torch.cuda.is_available() else "cpu")
    return {"fold": fold["name"], "method": f"mel_{readout}{prefix or '_native'}",
            "per_scan": {s: b9mel.pr(v[0], v[1]).tolist() for s, v in res.items()}}


@app.function(image=image, cpu=8.0, memory=65536, timeout=7200, volumes={"/evidence": volume})
def zeroshot(allowed: list) -> dict:
    """Train the frozen ensemble on all 29 NeuroBOLT-data scans; predict every ds003768 run (VU-26 input)."""
    import numpy as np
    import b9confirm
    import b9lib
    nb = b9lib.load_cache()
    for r in nb:
        r["Ynb"] = np.load(f"/evidence/bridge009/mel/{r['run']}.npz")["Ynb"]
    ext = [r for r in load_ext("v26_") if r["run"] in allowed]
    runs = nb + ext
    b9confirm.KS = list(range(12, min(len(r["Ynb"]) for r in ext)))
    tr = list(range(len(nb))); te = list(range(len(nb), len(runs)))
    P, members = b9confirm.ours_predict(runs, tr, te, test_tr=2.0)     # train TR 2.1 (NeuroBOLT data), test TR 2.0
    per = {runs[i]["run"]: b9lib.corr_cols(P[runs[i]["run"]], runs[i]["Ynb"][b9confirm.KS]).tolist() for i in te}
    return {"fold": "all", "method": "zeroshot_ours_nb_to_ds000116", "per_scan": per, "members": members}


@app.function(image=image, cpu=8.0, memory=49152, timeout=7200, volumes={"/evidence": volume}, max_containers=20)
def halves(fold: dict, allowed: list) -> dict:
    """EXPLORATORY (not registered): per-scan r on the first (volumes 12-90) and second (91-169) half of each run, for
    ours (native) and MEL-Ridge / MEL-MLP (native), to test whether the causal alignment's warm-up limits short runs."""
    import numpy as np
    import torch
    import b9confirm
    import b9lib
    import b9mel
    b9lib.TR = 2.0
    runs = [r for r in load_ext("") if r["run"] in allowed]
    b9confirm.KS = list(range(12, min(len(r["Ynb"]) for r in runs)))
    te = [i for i, r in enumerate(runs) if r["run"] in fold["test"]]
    tr = [i for i, r in enumerate(runs) if r["run"] not in fold["test"]]
    P, _ = b9confirm.ours_predict(runs, tr, te)
    ks = np.array(b9confirm.KS); h1 = ks <= 90; h2 = ks > 90
    out = {"fold": fold["name"], "ours": {}, "mel_ridge": {}, "mel_mlp": {}}
    for i in te:
        Y = runs[i]["Ynb"][ks]; p = P[runs[i]["run"]]
        out["ours"][runs[i]["run"]] = [float(np.mean(b9lib.corr_cols(p[h1], Y[h1]))), float(np.mean(b9lib.corr_cols(p[h2], Y[h2])))]
    mr = {r["run"]: {"X": r["mel"], "Y": r["Ynb"].astype(float)} for r in runs}
    test = [s for s in mr if s in fold["test"]]; val = [s for s in mr if s in fold["val"]]
    train = [s for s in mr if s not in test and s not in val]
    for ro in ("ridge", "mlp"):
        res = b9mel.mel_fit_predict(mr, train, val, test, ro, dev="cuda" if torch.cuda.is_available() else "cpu")
        for s, v in res.items():
            pp, yy = v[0], v[1]; vols = np.arange(12, 12 + len(pp))           # MEL rows start at volume 12 (SCORE_FROM)
            a1 = vols <= 90; a2 = vols > 90
            out["mel_" + ro][s] = [float(np.mean(b9mel.pr(pp[a1], yy[a1]))), float(np.mean(b9mel.pr(pp[a2], yy[a2])))]
    return out


@app.local_entrypoint()
def main(methods: str = "ours,mel_ridge,mel_mlp,zeroshot"):
    cf = json.loads((HERE / "results" / "c4_folds.json").read_text())
    allowed = cf["runs"]; folds = cf["folds"]
    if methods == "halves":
        res = list(halves.starmap([(f, allowed) for f in folds], return_exceptions=True))
        (HERE / "results" / "c4_halves_exploratory.json").write_text(json.dumps([r if isinstance(r, dict) else repr(r)[:300] for r in res], indent=1))
        import statistics as stt
        for m in ("ours", "mel_ridge", "mel_mlp"):
            v = [x for r in res if isinstance(r, dict) for x in r[m].values()]
            print(m, "first half %.4f  second half %.4f" % (stt.mean(a for a, _ in v), stt.mean(b for _, b in v)), len(v))
        return
    calls = []
    for m in methods.split(","):
        for prefix in ("", "v26_"):
            if m == "ours":
                calls += [(m, ours_fold.spawn(f, prefix, allowed)) for f in folds]
            elif m.startswith("mel"):
                calls += [(m, mel_fold.spawn(f, prefix, m.split("_")[1], allowed)) for f in folds]
        if m == "zeroshot":
            calls.append((m, zeroshot.spawn(allowed)))
    out = HERE / "results" / "c4_results.jsonl"
    with out.open("a", encoding="utf-8") as fh:
        for m, c in calls:
            try:
                r = c.get()
            except Exception as e:
                r = {"method": m, "error": repr(e)[:400]}
            r["logged"] = time.strftime("%Y-%m-%d %H:%M")
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if "per_scan" in r:
                import statistics
                print(r["method"], r["fold"], round(statistics.mean(statistics.mean(v) for v in r["per_scan"].values()), 4))
            else:
                print("ERR", r)
