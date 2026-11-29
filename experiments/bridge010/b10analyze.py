"""BRIDGE-010 analysis (pure Python): per-set method means and paired tests of ours vs each competitor.

    python b10analyze.py     -> results/b10_summary.json
Units: S1 = split (mean over test scans), S2/S3 = subject (mean over that subject's runs).
Paired sign-flip test (exact up to 2^20 assignments, else 10,000 draws) and 95% bootstrap CI of the mean gain.
"""
import itertools
import json
import random
import statistics as st
from pathlib import Path

R = Path(__file__).parent / "results"


def units(rows, s, method, k):
    out = {}
    for r in rows:
        if r["set"] != s or r["method"] != method:
            continue
        if s == "S1":
            out[r["split"]] = st.fmean(v[k] for v in r["per_run"].values())
        else:
            for run, v in r["per_run"].items():
                out.setdefault(run.split("-scan")[0], []).append(v[k])
    return {u: (st.fmean(v) if isinstance(v, list) else v) for u, v in out.items()}


def paired(a, b):
    common = sorted(set(a) & set(b))
    d = [a[u] - b[u] for u in common]
    n = len(d); obs = st.fmean(d)
    if n <= 20:
        flips = itertools.product((1, -1), repeat=n)
        null = [st.fmean(s * x for s, x in zip(f, d)) for f in flips]
    else:
        rng = random.Random(0)
        null = [st.fmean(x * rng.choice((1, -1)) for x in d) for _ in range(10000)]
    p = sum(abs(v) >= abs(obs) - 1e-12 for v in null) / len(null)
    rng = random.Random(1)
    boots = sorted(st.fmean(rng.choice(d) for _ in range(n)) for _ in range(10000))
    return {"n": n, "mean_ours": st.fmean(a[u] for u in common), "mean_other": st.fmean(b[u] for u in common),
            "gain": obs, "wins": sum(x > 0 for x in d), "p_signflip": p, "ci95": [boots[249], boots[9749]]}


def main():
    rows = []
    for f in sorted(R.glob("b10_S*.jsonl")):
        rows += [json.loads(l) for l in open(f, encoding="utf-8")]
    # keep the last result per (set, split, method)
    last = {}
    for r in rows:
        last[(r["set"], r["split"], r["method"])] = r
    rows = list(last.values())
    out = {}
    for s in sorted({r["set"] for r in rows}):
        methods = sorted({r["method"] for r in rows if r["set"] == s})
        out[s] = {}
        for k, metric in ((0, "median_r"), (1, "global_alpha")):
            res = {m: units(rows, s, m, k) for m in methods}
            out[s][metric] = {"means": {m: st.fmean(v.values()) for m, v in res.items() if v},
                              "n_units": {m: len(v) for m, v in res.items()}}
            if "ours" in res:
                out[s][metric]["ours_vs"] = {m: paired(res["ours"], res[m]) for m in methods
                                             if m != "ours" and len(set(res["ours"]) & set(res[m])) >= 3}
    (R / "b10_summary.json").write_text(json.dumps(out, indent=1))
    for s, d in out.items():
        for metric, e in d.items():
            print(f"== {s} {metric}  " + "  ".join(f"{m} {v:.4f} (n {e['n_units'][m]})" for m, v in
                                                   sorted(e["means"].items(), key=lambda t: -t[1])))
            for m, p in e.get("ours_vs", {}).items():
                print(f"   ours vs {m:<12} gain {p['gain']:+.4f}  wins {p['wins']}/{p['n']}  p {p['p_signflip']:.2g}  "
                      f"CI [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
