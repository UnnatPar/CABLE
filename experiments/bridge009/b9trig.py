"""BRIDGE-009 integrity check (Modal): volume-trigger (R149) timing in every NeuroBOLT EEG file vs our assumed t0 = 0."""
from pathlib import Path
import modal
app = modal.App("cable-b9trig")
volume = modal.Volume.from_name("cable-data")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.18.1", "mne==1.13.2", "pymatreader==1.1.0")

@app.function(image=image, cpu=2.0, memory=8192, timeout=1800, volumes={"/evidence": volume}, max_containers=30)
def trig(stem: str) -> str:
    import json, mne, numpy as np
    try:
        return json.dumps(_trig(stem), default=str)
    except Exception as e:
        return json.dumps({"stem": stem, "error": repr(e)[:300]})


def _trig(stem):
    import mne, numpy as np
    raw = mne.io.read_raw_eeglab(f"/evidence/neurobolt_data/EEG/{stem}_eeg.set", preload=False, verbose="ERROR")
    ann = raw.annotations
    desc = {}
    for d in ann.description:
        desc[d] = desc.get(d, 0) + 1
    on = np.array([o for o, d in zip(ann.onset, ann.description) if "149" in d])
    return {"stem": stem, "sf": float(raw.info["sfreq"]), "dur_s": round(raw.n_times / raw.info["sfreq"], 2),
            "events": {str(k): int(v) for k, v in sorted(desc.items(), key=lambda x: -x[1])[:6]},
            "n149": int(len(on)), "first149": float(on[0]) if len(on) else None, "last149": float(on[-1]) if len(on) else None,
            "median_dt": float(np.median(np.diff(on))) if len(on) > 1 else None}

@app.local_entrypoint()
def main():
    import os, json
    stems = sorted({f.replace("_eeg.set", "") for f in [e.path.split("/")[-1] for e in volume.listdir("/neurobolt_data/EEG")] if f.endswith(".set")})
    for r in trig.map(stems, return_exceptions=True):
        print(r if isinstance(r, str) else repr(r)[:300])
