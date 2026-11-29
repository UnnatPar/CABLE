"""BRIDGE-009 C4 analysis (A12; pure Python): ds000116, unit = subject, paired sign-flip test and bootstrap CI.

    python b9analyze4.py     -> results/c4_summary.json
NeuroBOLT predictions: results/nb_c4_preds/c4_XX__<roi>.json (in-dataset, --TR 2.0, so its targets equal our Ynb) and
results/nb_zs4_preds/zeroshot__<roi>.json (zero-shot; its code ran at its default TR 2.1, so its own targets use a
0.158 Hz instead of 0.150 Hz low-pass; scored against those, as the nearest like-for-like).
"""
import json
import statistics as st
from pathlib import Path

import b9analyze as A

R = Path(__file__).parent / "results"


def by_subject(per_scan):
    out = {}
    for s, v in per_scan.items():
        out.setdefault(s.split("-scan")[0], []).append(v)
    return {k: st.fmean(v) for k, v in out.items()}


def main():
    rows = A.load_jsonl(R / "c4_results.jsonl")
    res = {}
    for m in sorted({r["method"] for r in rows if "per_scan" in r}):
        per = {s: st.fmean(v) for r in rows if r.get("method") == m and "per_scan" in r for s, v in r["per_scan"].items()}
        res[m] = {"mean_over_scans": st.fmean(per.values()), "n_scans": len(per), "by_subject": by_subject(per)}
    nb = A.nb_scores([f"c4_{j:02d}" for j in range(6)], R / "nb_c4_preds")
    if nb:
        per = {s: v for sp in nb.values() for s, v in sp.items()}
        res["neurobolt_v26"] = {"mean_over_scans": st.fmean(per.values()), "n_scans": len(per), "by_subject": by_subject(per),
                                "folds_complete": len(nb)}
    zs = A.nb_scores(["zeroshot"], R / "nb_zs4_preds")
    if zs:
        inv = {v: k for k, v in json.loads((R / "nb_zeroshot4_mapping.json").read_text()).items()}
        per = {inv[s]: v for s, v in zs["zeroshot"].items()}
        res["neurobolt_zeroshot"] = {"mean_over_scans": st.fmean(per.values()), "n_scans": len(per), "by_subject": by_subject(per)}
    pairs = [("ours_native", "mel_mlp_native"), ("ours_native", "mel_ridge_native"), ("oursv26_", "mel_mlpv26_"),
             ("oursv26_", "mel_ridgev26_"), ("oursv26_", "neurobolt_v26"), ("ours_native", "neurobolt_v26"),
             ("zeroshot_ours_nb_to_ds000116", "neurobolt_zeroshot")]
    for a, b in pairs:
        if a in res and b in res:
            common = sorted(set(res[a]["by_subject"]) & set(res[b]["by_subject"]))
            if len(common) >= 5:
                res[f"{a}_vs_{b}"] = A.paired(res[a]["by_subject"], res[b]["by_subject"], common)
    (R / "c4_summary.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if "_vs_" in k:
            print(f"{k:<52} n {v['n']}  {v['mean_a']:.4f} vs {v['mean_b']:.4f}  gain {v['gain']:+.4f} ({v['rel_gain']:+.0%})  "
                  f"wins {v['wins']}  p {v['p_signflip']:.2g}  CI [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
        else:
            print(f"{k:<52} scans {v['n_scans']}  mean {v['mean_over_scans']:.4f}")


if __name__ == "__main__":
    main()
