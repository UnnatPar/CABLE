"""BRIDGE-009 C4 folds (amendment A12): apply the QC exclusions, then 6 subject-grouped folds over ds000116, seed 116.
Uses only QC logs (no EEG-fMRI quantity).

    python b9splits4.py      -> results/c4_folds.json
"""
import json
import random
from pathlib import Path

R = Path(__file__).parent / "results"


def last(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "run" in r:
            out[r["run"]] = r
    return out


eeg, fmri, feat = last(R / "ds116_eeg.jsonl"), last(R / "ds116_fmri.jsonl"), last(R / "ds116_feat3.jsonl")
names = sorted(set(eeg) | set(fmri) | set(feat))
excluded = {}
for n in names:
    if n not in eeg or n not in fmri or n not in feat or any("error" in d.get(n, {}) for d in (eeg, fmri, feat)):
        excluded[n] = "stage failure"
    elif fmri[n]["mean_fd_mm"] > 0.5:
        excluded[n] = f"mean FD {fmri[n]['mean_fd_mm']} mm > 0.5"
    elif feat[n]["valid"] < 0.5:
        excluded[n] = f"valid EEG bins {feat[n]['valid']} < 0.5"
runs = [n for n in names if n not in excluded]
subs = sorted({n.split("-scan")[0] for n in runs})
rng = random.Random(116)
order = subs[:]; rng.shuffle(order)
sizes = [3, 3, 3, 3, 3, 2] if len(order) == 17 else [len(order) // 6 + (i < len(order) % 6) for i in range(6)]
folds, i = [], 0
for j, k in enumerate(sizes):
    test_s = order[i:i + k]; i += k
    train_s = [s for s in subs if s not in test_s]
    val_s = sorted(random.Random(116 + j).sample(train_s, 3))
    folds.append({"name": f"c4_{j:02d}", "test": [n for n in runs if n.split("-scan")[0] in test_s],
                  "val": [n for n in runs if n.split("-scan")[0] in val_s]})
(R / "c4_folds.json").write_text(json.dumps({"runs": runs, "excluded": excluded, "folds": folds}, indent=1))
print(len(runs), "runs,", len(subs), "subjects; excluded:", excluded)
for f in folds:
    print(f["name"], sorted({n.split('-scan')[0] for n in f["test"]}), "val", sorted({n.split('-scan')[0] for n in f["val"]}))
