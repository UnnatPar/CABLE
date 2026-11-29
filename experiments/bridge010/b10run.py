"""BRIDGE-010 runner (Modal). Sets (BRIDGE_010_PROTOCOL.md):
  DEV  C1a LOSO folds (spent; reproduction check + smoke tests only, never a test)
  S1   20 registered fresh NB splits (BRIDGE-009 C1b)
  S2   ds003768 within-site folds (BRIDGE-009 C3)
  S3   zero-shot NB -> ds003768 on the 22 shared channels

    modal run b10run.py --sets DEV --methods ours                      # reproduce BRIDGE-008 (.343 / .451)
    modal run b10run.py --sets DEV --methods mlp,transcoder --limit 1   # smoke test
    modal run b10run.py --sets S1,S2,S3 --methods ours,mlp,tcn,gru,transformer,transcoder
Results append to results/b10_<set>.jsonl; test predictions go to /evidence/bridge010/preds/.
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
B9 = HERE.parent / "bridge009" / "results"
app = modal.App("cable-b10run")
volume = modal.Volume.from_name("cable-data")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.18.1", "torch==2.8.0")
         .add_local_file(HERE / "b10lib.py", "/root/b10lib.py"))


def jobs(sets, limit=None):
    splits = json.loads((B9 / "confirm_splits.json").read_text())
    c3 = json.loads((B9 / "c3_folds.json").read_text())
    out = []
    for s in sets:
        if s == "DEV":
            fl = [dict(name=f["name"], test=f["test"], val=f["val"]) for f in splits["C1a"]]
        elif s == "S1":
            fl = [dict(name=f["name"], test=f["test"], val=f["val"]) for f in splits["C1b"]]
        elif s == "S2":
            fl = [dict(name=f["name"], test=f["test"], val=f["val"], universe=c3["runs"]) for f in c3["folds"]]
        elif s == "S3":
            fl = [dict(name="zeroshot", test=c3["runs"], val=splits["C1b"][0]["val"])]
        out += [dict(set=s, **f) for f in fl[:limit]]
    return out


def materialise(job):
    import b10lib as L
    if job["set"] in ("DEV", "S1"):
        runs = L.load("nb")
        test = [r for r in runs if r["run"] in job["test"]]
        val = [r for r in runs if r["run"] in job["val"]]
        train = [r for r in runs if r["run"] not in job["test"] and r["run"] not in job["val"]]
    elif job["set"] == "S2":
        runs = L.load("ext", keep=set(job["universe"]))
        test = [r for r in runs if r["run"] in job["test"]]
        val = [r for r in runs if r["run"] in job["val"]]
        train = [r for r in runs if r["run"] not in job["test"] and r["run"] not in job["val"]]
    else:
        rep = json.loads(Path("/evidence/bridge010/prep_report.json").read_text())
        shared = rep["ext"]["shared_with_nb"]
        nb = L.load("nb", channels=shared)
        order = nb[0]["names"]
        test = L.load("ext", keep=set(job["test"]), channels=shared, roi_order=order)
        val = [r for r in nb if r["run"] in job["val"]]
        train = [r for r in nb if r["run"] not in job["val"]]
    return train, val, test


def finish(job, method, preds, info, test):
    import numpy as np
    import b10lib as L
    per = {r["run"]: list(L.score(preds[r["run"]], r)) for r in test}
    d = Path(f"/evidence/bridge010/preds/{method}"); d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{job['set']}_{job['name']}.npz", **{k: v.astype(np.float32) for k, v in preds.items()})
    volume.commit()
    return {"set": job["set"], "split": job["name"], "method": method, "per_run": per, "info": info}


@app.function(image=image, cpu=4.0, memory=16384, timeout=3600, volumes={"/evidence": volume}, max_containers=60)
def run_ours(job: dict) -> dict:
    import b10lib as L
    train, val, test = materialise(job)
    preds, info = L.ours_predict(train + val, test)                 # ours uses train + val with inner subject folds
    return finish(job, "ours", preds, info, test)


@app.function(image=image, gpu="T4", cpu=4.0, memory=16384, timeout=4 * 3600, volumes={"/evidence": volume},
              max_containers=60)
def run_deep(job: dict, method: str) -> dict:
    import b10lib as L
    train, val, test = materialise(job)
    preds, info = L.deep_predict(method, train, val, test, "cuda")
    return finish(job, method, preds, info, test)


@app.local_entrypoint()
def main(sets: str = "DEV", methods: str = "ours", limit: int = 0):
    js = jobs(sets.split(","), limit or None)
    calls = []
    for m in methods.split(","):
        for j in js:
            calls.append(run_ours.spawn(j) if m == "ours" else run_deep.spawn(j, m))
    (HERE / "results").mkdir(exist_ok=True)
    for c in calls:
        try:
            r = c.get()
        except Exception as e:                                         # keep the others
            print("FAILED:", repr(e)[:300]); continue
        with open(HERE / "results" / f"b10_{r['set']}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        import statistics as st
        print(r["set"], r["split"], r["method"], "median r %.4f  alpha %.4f" % (
            st.fmean(v[0] for v in r["per_run"].values()), st.fmean(v[1] for v in r["per_run"].values())),
            json.dumps(r["info"])[:160])
