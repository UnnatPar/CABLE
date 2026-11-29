"""BRIDGE-010 prep (Modal): one cache of fMRI predictors and EEG band-power targets for NB and EXT (ds003768).

Per run -> /evidence/bridge010/{nb,ext}/<subNN-scanRR>.npz with
  X      (n, R)   fMRI regional series (64 DiFuMo + globals), low-passed 0.15 Hz, z-scored (b8lib.filt 'lp')
  E      (n, C, 5) EEG 5-band log power, band-passed 0.01-0.15 Hz, z-scored (b8lib.filt 'bp'), NaN at invalid bins
  valid  (n,)     all EEG targets finite before filtering
  channels, roi_names
Same transforms as BRIDGE-008 b8rev.py (the frozen 'ours' configuration).

    modal run b10prep.py
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
EXP = HERE.parent
app = modal.App("cable-b10prep")
volume = modal.Volume.from_name("cable-data")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.18.1")
         .add_local_file(EXP / "bridge003" / "b3lib.py", "/root/b3lib.py")
         .add_local_file(EXP / "bridge008" / "b8lib.py", "/root/b8lib.py"))
OUT = "/evidence/bridge010"


def _norm(c):
    return c.replace("'", "").upper()


@app.function(image=image, cpu=4.0, memory=16384, timeout=3600, volumes={"/evidence": volume})
def prep() -> dict:
    import numpy as np
    from b8lib import filt
    rep = {}
    # NB: channels common to all scans, as in b8rev.load
    base = sorted(Path("/evidence/bridge005/nb").glob("*.npz"))
    chs = None
    for f in base:
        c = set(str(x) for x in np.load(f, allow_pickle=True)["channels"]); chs = c if chs is None else chs & c
    common = [c for c in [str(x) for x in np.load(base[0], allow_pickle=True)["channels"]] if c in chs]
    Path(f"{OUT}/nb").mkdir(parents=True, exist_ok=True)
    for f in base:
        z = np.load(f, allow_pickle=True); ch = [str(c) for c in z["channels"]]
        E5 = z["eeg_logpow"][:, [ch.index(c) for c in common], :].astype(float)
        n = min(len(E5), len(z["roi_all"]))
        valid = np.isfinite(E5[:n].reshape(n, -1)).all(1)
        E = filt(E5[:n].reshape(n, -1), "bp").reshape(n, len(common), 5)
        E[~valid] = np.nan
        X = filt(z["roi_all"][:n].astype(float), "lp")
        names = [str(x) for x in z["roi_names"]] if "roi_names" in z.files else [f"r{j}" for j in range(X.shape[1])]
        np.savez(f"{OUT}/nb/{f.stem}.npz", X=X.astype(np.float32), E=E.astype(np.float32), valid=valid,
                 channels=np.array(common), roi_names=np.array(names))
    rep["nb"] = {"runs": len(base), "channels": common, "R": int(X.shape[1]), "roi_names_tail": names[-3:]}
    # EXT: ds003768 BRIDGE-009 cache (b5 = 5-band log power, Yall = DiFuMo-64 + globals, target_lp'd)
    Path(f"{OUT}/ext").mkdir(parents=True, exist_ok=True)
    ext = sorted(Path("/evidence/bridge009/ds003768/cache").glob("*.npz"))
    for f in ext:
        sub, run = f.stem.split("-run")
        name = f"sub{int(sub.split('-')[1]):02d}-scan{int(run):02d}"
        z = np.load(f, allow_pickle=True); ch = [str(c) for c in z["channels"]]
        n = len(z["b5"]); B = z["b5"].astype(float).reshape(n, len(ch), 5)
        valid = np.isfinite(B.reshape(n, -1)).all(1)
        E = filt(B.reshape(n, -1), "bp").reshape(n, len(ch), 5); E[~valid] = np.nan
        X = filt(z["Yall"].astype(float), "lp")
        np.savez(f"{OUT}/ext/{name}.npz", X=X.astype(np.float32), E=E.astype(np.float32), valid=valid,
                 channels=np.array(ch), roi_names=z["roi_names"])
    zl = np.load(ext[0], allow_pickle=True)
    shared = [c for c in common if _norm(c) in {_norm(x) for x in zl["channels"]}]
    rep["ext"] = {"runs": len(ext), "channels": [str(c) for c in zl["channels"]], "R": int(zl["Yall"].shape[1]),
                  "roi_names_tail": [str(x) for x in zl["roi_names"][-3:]], "shared_with_nb": shared}
    Path(f"{OUT}/prep_report.json").write_text(json.dumps(rep, indent=1))
    volume.commit()
    return rep


@app.local_entrypoint()
def main():
    rep = prep.remote()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "prep_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
