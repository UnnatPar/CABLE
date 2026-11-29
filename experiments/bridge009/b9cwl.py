import modal, json
app = modal.App("cable-b9cwl")
volume = modal.Volume.from_name("cable-data")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.18.1", "mne==1.13.2", "pymatreader==1.1.0")
@app.function(image=image, cpu=1.0, memory=4096, timeout=900, volumes={"/evidence": volume}, max_containers=30)
def chk(stem: str) -> str:
    import mne
    raw = mne.io.read_raw_eeglab(f"/evidence/neurobolt_data/EEG/{stem}_eeg.set", preload=False, verbose="ERROR")
    import numpy as np
    z = np.load(f"/evidence/bridge008/nb_cov7/{stem}.npz", allow_pickle=True)
    return json.dumps({"stem": stem, "n_ch": len(raw.ch_names), "extra": [c for c in raw.ch_names if c.upper().startswith("CWL")],
                       "cov7_channels": len(z["channels"])})
@app.local_entrypoint()
def main():
    stems = sorted({e.path.split("/")[-1].replace("_eeg.set", "") for e in volume.listdir("/neurobolt_data/EEG") if e.path.endswith(".set")})
    for r in chk.map(stems):
        print(r)
