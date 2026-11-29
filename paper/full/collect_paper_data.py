"""Collect every number the full CABLE manuscript reports into one file (pure Python, read-only).

    python collect_paper_data.py [NB_PRED_DIR]      -> paper_data.json

Sources (registered results; nothing is refit here):
  fig_data.json                          per-split / per-subject scores (figures/ in the public repository)
  experiments/bridge009/results/         confirmation (C1-C4), development, diagnostics
  experiments/bridge010/results/         fMRI -> EEG benchmark
  reverse_controls.json                  reverse-direction leave-one-subject-out controls
NB_PRED_DIR holds NeuroBOLT's per-split prediction files (experiments/bridge009/results/nb_preds, downloaded from the
Modal volume as described in the repository README); it is needed only for the subject-level analysis of C1b.
"""
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
if (HERE.parent / "cosyne2027").exists():                 # internal layout: fmri-eeg-interpolator/paper_full/
    BASE = HERE.parent
    FIG_DATA = BASE / "cosyne2027" / "fig_data.json"
    REVERSE = BASE / "cosyne2027" / "review_controls" / "reverse_controls.json"
else:                                                       # public repository layout: CABLE/paper/full/
    BASE = HERE.parents[1]
    FIG_DATA = BASE / "figures" / "fig_data.json"
    REVERSE = BASE / "experiments" / "reverse_controls" / "reverse_controls.json"
R9 = BASE / "experiments" / "bridge009" / "results"
R10 = BASE / "experiments" / "bridge010" / "results"
ROIS = ["cuneus", "heschl", "mfg_anterior", "precuneus_anterior", "putamen", "thalamus", "global_clean"]


def load_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def pearson(a, b):
    ma, mb = st.fmean(a), st.fmean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den


def boot_ci(d, n=20000, seed=0):
    rng = random.Random(seed)
    k = len(d)
    bs = sorted(st.fmean(rng.choice(d) for _ in range(k)) for _ in range(n))
    return [bs[int(0.025 * n)], bs[int(0.975 * n)]]


def signflip_one_sided(d, n=200000, seed=1):
    rng = random.Random(seed)
    m = st.fmean(d)
    return (sum(1 for _ in range(n) if st.fmean(x * rng.choice((1, -1)) for x in d) >= m) + 1) / (n + 1)


def method_split_scores(rows, method):
    """{split: {scan: r}} from the confirmation rows of one method (last record per split wins)."""
    out = {}
    for r in rows:
        if r.get("method") == method and "per_scan" in r:
            out[r["split"]] = {s: (st.fmean(v) if isinstance(v, list) else v) for s, v in r["per_scan"].items()}
    return out


def nb_scores(split_names, pred_dir, first=4):
    out = {}
    for sp in split_names:
        files = [pred_dir / f"{sp}__{roi}.json" for roi in ROIS]
        if not all(f.exists() for f in files):
            continue
        d = [json.loads(f.read_text()) for f in files]
        out[sp] = {scan: st.fmean(pearson(x[scan]["p"][first:], x[scan]["t"][first:]) for x in d) for scan in d[0]}
    return out


def subject_level(set_name, splits, c1, pred_dir):
    names = [s["name"] for s in splits[set_name]]
    meth = {m: method_split_scores(c1, m) for m in ("ours", "mel_mlp", "mel_ridge")}
    meth["neurobolt"] = nb_scores(names, pred_dir)
    per = {}
    for m, sc in meth.items():
        acc = defaultdict(list)
        for sp in names:
            for scan, r in sc.get(sp, {}).items():
                acc[scan.split("-")[0]].append(r)
        per[m] = {s: st.fmean(v) for s, v in acc.items()}
    subs = sorted(set.intersection(*(set(v) for v in per.values())))
    comp = {}
    for base in ("neurobolt", "mel_mlp", "mel_ridge"):
        d = [per["ours"][s] - per[base][s] for s in subs]
        comp[base] = {"n": len(d), "gain": st.fmean(d), "ci95": boot_ci(d), "wins": sum(x > 0 for x in d),
                      "p_one_sided": signflip_one_sided(d)}
    return {"per_subject": per, "subjects": subs, "ours_vs": comp}


def main():
    fd = json.loads(FIG_DATA.read_text())
    out = {"fig_data": fd}
    out["confirm_summary"] = json.loads((R9 / "confirm_summary.json").read_text())
    out["c4_summary"] = json.loads((R9 / "c4_summary.json").read_text())
    out["zeroshot_summary"] = json.loads((R9 / "zeroshot_summary.json").read_text())
    out["shift_diag"] = json.loads((R9 / "shift_diag.json").read_text())
    out["b10_summary"] = json.loads((R10 / "b10_summary.json").read_text())
    out["reverse_controls"] = json.loads(REVERSE.read_text())

    eff = json.loads((R9 / "data_efficiency.json").read_text())
    agg = {}
    for m in ("ours", "mel_ridge"):
        agg[m] = {}
        for n in (4, 8, 12, 16):
            by_held = defaultdict(list)
            for r in eff:
                if r["n"] == n:
                    by_held[r["held"]].append(r[m])
            per = [st.fmean(v) for v in by_held.values()]
            agg[m][n] = {"mean": st.fmean(per), "sem": st.stdev(per) / len(per) ** 0.5, "n_held": len(per)}
    out["efficiency"] = agg

    c2 = load_jsonl(R9 / "c2_results.jsonl")
    out["c2"] = {}
    for r in c2:
        if "per_scan" in r:
            out["c2"][r["method"]] = {k: st.fmean(st.fmean(v) if isinstance(v, list) else v
                                                for v in r["per_scan"][k].values()) for k in ("own", "pooled")}

    sd = out["shift_diag"]
    out["shift_oracle"] = {"r0": st.fmean(v["r0"] for v in sd.values()),
                           "r_best_scan": st.fmean(v["r_best"] for v in sd.values()),
                           "r_best_roi": st.fmean(v["r_best_per_roi"] for v in sd.values()),
                           "n_scans": len(sd), "shifts": sorted({v["best_shift"] for v in sd.values()})}

    rv = {}
    for v in out["reverse_controls"]:
        rv[v["variant"]] = {}
        for k in ("band5", "global_alpha", "null_band5", "null_alpha"):
            x = list(v["per_subject"][k].values())
            rv[v["variant"]][k] = {"mean": st.fmean(x), "ci95": boot_ci(x), "min": min(x), "max": max(x), "n": len(x)}
    out["reverse_summary"] = rv

    if len(sys.argv) > 1:
        pred_dir = Path(sys.argv[1])
        splits = json.loads((R9 / "confirm_splits.json").read_text())
        c1 = load_jsonl(R9 / "confirm_results.jsonl")
        out["c1b_subject_level"] = subject_level("C1b", splits, c1, pred_dir)
    elif (HERE / "paper_data.json").exists():               # keep the committed subject-level analysis
        prev = json.loads((HERE / "paper_data.json").read_text())
        if "c1b_subject_level" in prev:
            out["c1b_subject_level"] = prev["c1b_subject_level"]
    (HERE / "paper_data.json").write_text(json.dumps(out, indent=1))
    print("wrote", HERE / "paper_data.json")
    if "c1b_subject_level" in out:
        for k, v in out["c1b_subject_level"]["ours_vs"].items():
            print("C1b subject-level vs", k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    print("efficiency", {m: {n: round(x["mean"], 3) for n, x in v.items()} for m, v in agg.items()})
    print("c2", out["c2"])
    print("shift oracle", out["shift_oracle"])
    print("reverse", {k: {kk: round(vv["mean"], 3) for kk, vv in v.items()} for k, v in rv.items()})


if __name__ == "__main__":
    main()
