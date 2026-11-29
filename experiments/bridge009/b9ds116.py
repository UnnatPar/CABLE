"""BRIDGE-009 C4 external dataset: OpenNeuro ds000116 (Walz et al. 2013; 17 adults; auditory + visual oddball, 3 runs each;
simultaneous EEG-fMRI; the external dataset MEL names). Licence-free preprocessing, frozen BEFORE any EEG-fMRI quantity
is computed on these data (amendment A12).

EEG (R1.0.0 `EEG_rereferenced.mat`: 34 electrodes, uV, 1000 Hz, gradient artifact already removed by the authors;
recording starts at the first volume and the clock is scanner-synced, so volume k starts at t = 2.0 k s):
  1. BCG removal: R-peaks from the ECG channel (mne.find_ecg_events); per channel OBS (mean + 3 PCs of all beat epochs
     spanning [R - 0.3 RR, R + 0.7 RR]), as for ds003768;
  2. zero-phase low-pass 70 Hz; resample to 250 Hz (as ds003768).
fMRI (BIDS bold, 64 x 64 x 32 x 170, TR 2.0 s; BIDS T1w):
  slice timing from the authors' slice_order.txt (Fourier shift to mid-TR), then exactly the ds003768 recipe
  (ANTsPy rigid motion correction; T1 -> MNI152NLin2009cAsym SyN; mean EPI -> T1 rigid; DiFuMo-64 warped to native EPI;
  3 mm smoothing; 6 motion + 6 derivative + polynomial 0-4 confounds; global signal clean).
Features (feat3): frozen A6 families on the native 34 channels and on NeuroBOLT's 26 VU channels (20 shared, 6
spherical-spline interpolated), NeuroBOLT-format TR targets (Ynb, its formula with TR = 2.0), MEL tokens, and a
NeuroBOLT-format export (EEGLAB .set with R149 triggers + DiFuMo pickle) of the VU-26 version.
Run naming: subNN-scanMM with MM = 3 (task - 1) + run (auditory 01-03, visual 04-06).

    modal run b9ds116.py --stage eeg     (then fmri, then feat3)
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("cable-b9ds116")
volume = modal.Volume.from_name("cable-data")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.2.6", "scipy==1.15.3", "mne==1.13.2", "nibabel==5.3.2", "nilearn==0.12.1",
                      "antspyx==0.6.1", "pandas==2.3.3", "eeglabio==0.0.3", "pymatreader==1.1.0")
         .add_local_file(HERE / "b9lib.py", "/root/b9lib.py")
         .add_local_file(HERE / "b9feat2.py", "/root/b9feat2.py")
         .add_local_file(HERE / "b9ext.py", "/root/b9ext.py"))
OUT = "/evidence/bridge009/ds000116"
R1 = "https://s3.amazonaws.com/openneuro/ds000116/ds000116_R1.0.0/uncompressed"
BIDS = "https://s3.amazonaws.com/openneuro.org/ds000116"
TASKS = {1: "auditoryoddballwithbuttonresponsetotargetstimuli", 2: "visualoddballwithbuttonresponsetotargetstimuli"}
CH34 = ['Fp1', 'Fp2', 'AF3', 'AF4', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'Cz', 'C4',
        'T8', 'CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4', 'P8', 'PO7', 'PO3', 'PO4', 'PO8', 'O1', 'Oz', 'O2']
SLICE_ORDER = [1, 7, 13, 19, 25, 31, 2, 8, 14, 20, 26, 32, 3, 9, 15, 21, 27, 4, 10, 16, 22, 28, 5, 11, 17, 23, 29, 6, 12,
               18, 24, 30]                                               # authors' slice_order.txt (1-based, FSL)
TR = 2.0


def name(sub, task, run):
    return f"sub{sub:02d}-scan{3 * (task - 1) + run:02d}"


def fetch(url, dest):
    import urllib.request
    import b9ext
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        b9ext._retry(lambda: urllib.request.urlretrieve(url, dest))
    return dest


def guard(fn, *a):
    try:
        return json.dumps(fn(*a))
    except Exception as e:
        import traceback
        return json.dumps({"args": list(a), "error": repr(e)[:300], "tb": traceback.format_exc()[-800:]})


# --------------------------------------------------------------------------------------------------------------- EEG
@app.function(image=image, cpu=4.0, memory=32768, timeout=3600, volumes={"/evidence": volume}, max_containers=40)
def eeg(sub: int, task: int, run: int) -> str:
    return guard(_eeg, sub, task, run)


def _eeg(sub, task, run):
    import mne
    import numpy as np
    from pymatreader import read_mat
    from scipy.signal import welch
    import b9ext
    p = fetch(f"{R1}/sub{sub:03d}/EEG/task{task:03d}_run{run:03d}/EEG_rereferenced.mat", f"/tmp/ds/{sub}_{task}_{run}.mat")
    D = np.asarray(read_mat(str(p))["data_reref"], float)                # (37, T): 34 EEG uV, ECG, stim, response
    sf = 1000.0
    info = mne.create_info(CH34 + ["ECG"], sf, ["eeg"] * 34 + ["ecg"])
    raw = mne.io.RawArray(np.vstack([D[:34], D[34:35]]) * 1e-6, info, verbose="ERROR")
    raw.filter(None, 70.0, verbose="ERROR")
    raw.resample(250.0, verbose="ERROR")
    sf2 = 250.0
    ev, _, hr = mne.preprocessing.find_ecg_events(raw, ch_name="ECG", verbose="ERROR")
    rp = ev[:, 0] - raw.first_samp
    rr = int(np.median(np.diff(rp)))
    pre, post = int(0.3 * rr), int(0.7 * rr)
    Y = raw.get_data(picks=CH34)
    keep = [r for r in rp if r - pre >= 0 and r + post <= Y.shape[1]]
    for c in range(Y.shape[0]):                                         # BCG: OBS (mean + 3 PCs), Niazy 2005
        E = np.stack([Y[c, r - pre:r + post] for r in keep])
        A = b9ext._obs_subtract(E, 3)
        for k, r in enumerate(keep):
            Y[c, r - pre:r + post] = A[k]
    n_vol = int(round(D.shape[1] / sf / TR))
    trig = np.arange(n_vol) * TR
    ecg = raw.get_data(picks=["ECG"])[0]
    stim = D[35, ::4][:Y.shape[1]]
    amp = np.percentile(np.abs(Y) * 1e6, [50, 95, 99, 99.9]).round(1).tolist()
    f, Pw = welch(Y, fs=sf2, nperseg=1024)
    band = lambda lo, hi: Pw[:, (f >= lo) & (f < hi)].mean(1)
    occ = [CH34.index(c) for c in ("O1", "O2", "Oz")]
    alpha_ratio = float((band(8, 12)[occ] / (0.5 * (band(4, 7)[occ] + band(14, 20)[occ]))).mean())
    Path(f"{OUT}/eeg").mkdir(parents=True, exist_ok=True)
    nm = name(sub, task, run)
    np.savez_compressed(f"{OUT}/eeg/{nm}.npz", eeg=Y.astype(np.float32), ecg=ecg.astype(np.float32), stim=stim.astype(np.float32),
                        sfreq=sf2, channels=np.array(CH34), trig=trig, rpeaks=np.array(keep) / sf2)
    volume.commit()
    return {"run": nm, "n_vol": n_vol, "eeg_s": round(Y.shape[1] / sf2, 1), "hr_bpm": round(float(hr), 1), "n_beats": len(keep),
            "abs_uV_pcts": amp, "occ_alpha_ratio": round(alpha_ratio, 2)}


# -------------------------------------------------------------------------------------------------------------- fMRI
@app.function(image=image, cpu=8.0, memory=32768, timeout=5400, volumes={"/evidence": volume}, max_containers=40)
def fmri(sub: int, task: int, run: int) -> str:
    return guard(_fmri, sub, task, run)


def _fmri(sub, task, run):
    import ants
    import nibabel as nib
    import numpy as np
    import pandas as pd
    from nilearn import image as nimg
    from nilearn.maskers import NiftiMapsMasker
    import b9ext
    s = f"sub-{sub:02d}"
    bold_p = fetch(f"{BIDS}/{s}/func/{s}_task-{TASKS[task]}_run-{run:02d}_bold.nii.gz", f"/tmp/ds/{s}_{task}_{run}_bold.nii.gz")
    t1_p = fetch(f"{BIDS}/{s}/anat/{s}_T1w.nii.gz", f"/tmp/ds/{s}_T1w.nii.gz")
    img = nib.load(bold_p)
    data = img.get_fdata(dtype=np.float32)
    nt = data.shape[3]
    st = np.array([SLICE_ORDER.index(z + 1) * TR / len(SLICE_ORDER) for z in range(data.shape[2])])
    freqs = np.fft.rfftfreq(nt, d=TR)
    F = np.fft.rfft(data, axis=3)
    for z in range(data.shape[2]):
        F[:, :, z, :] *= np.exp(2j * np.pi * freqs * (st[z] - TR / 2))
    data = np.fft.irfft(F, n=nt, axis=3).astype(np.float32)
    nib.save(nib.Nifti1Image(data, img.affine, img.header), "/tmp/stc.nii.gz")
    a_img = ants.image_read("/tmp/stc.nii.gz")
    mean0 = ants.get_average_of_timeseries(a_img)
    mc = ants.motion_correction(a_img, fixed=mean0, type_of_transform="Rigid")
    params = np.array([np.asarray(ants.read_transform(tx[0]).parameters[:6], float) for tx in mc["motion_parameters"]])
    mc_img = mc["motion_corrected"]
    mean_epi = ants.get_average_of_timeseries(mc_img)
    tf = b9ext._templateflow()
    tpl = ants.image_read(tf["t1"]); tpl_mask = ants.image_read(tf["mask"])
    t1 = ants.n4_bias_field_correction(ants.image_read(str(t1_p)))
    reg_t1 = ants.registration(fixed=tpl, moving=t1, type_of_transform="SyN")
    reg_epi = ants.registration(fixed=t1, moving=ants.n4_bias_field_correction(mean_epi), type_of_transform="Rigid",
                                aff_metric="mattes")
    inv = reg_t1["invtransforms"] + reg_epi["invtransforms"]; whichinv = [True, False, True]
    maps4 = nib.load(tf["difumo"])
    native_maps = []
    for j in range(maps4.shape[3]):
        nib.save(nimg.index_img(maps4, j), "/tmp/map.nii.gz")
        native_maps.append(ants.apply_transforms(fixed=mean_epi, moving=ants.image_read("/tmp/map.nii.gz"), transformlist=inv,
                                                 whichtoinvert=whichinv, interpolator="linear").numpy())
    bmask = ants.apply_transforms(fixed=mean_epi, moving=tpl_mask, transformlist=inv, whichtoinvert=whichinv,
                                  interpolator="nearestNeighbor").numpy() > 0.5
    ants.image_write(mc_img, "/tmp/mc.nii.gz")
    epi_nib = nib.load("/tmp/mc.nii.gz"); aff = epi_nib.affine
    maps_img = nib.Nifti1Image(np.stack(native_maps, 3).astype(np.float32), aff)
    mask_img = nib.Nifti1Image(bmask.astype(np.uint8), aff)
    tt = np.linspace(-1, 1, nt); polys = np.stack([tt ** p for p in range(5)], 1)
    deriv = np.vstack([np.zeros((1, 6)), np.diff(params, axis=0)])
    conf = np.c_[params, deriv, polys]
    sm = nimg.smooth_img(epi_nib, 3.0)
    R = NiftiMapsMasker(maps_img=maps_img, mask_img=mask_img, standardize=False, detrend=False).fit_transform(sm, confounds=conf[:, :12])
    beta = np.linalg.lstsq(polys, R, rcond=None)[0]; R = R - polys @ beta
    V = sm.get_fdata(dtype=np.float32)[bmask]
    gs_raw = V.mean(0)
    B = np.linalg.lstsq(conf, V.T, rcond=None)[0]
    gs_clean = (V.T - conf @ B).mean(1)
    names = [str(n) for n in pd.read_csv(tf["labels"], sep="\t")["Difumo_names"]]
    Yall = np.c_[R, gs_raw - gs_raw.mean(), gs_clean]
    fd = np.r_[0, np.abs(np.diff(params[:, 3:], axis=0)).sum(1) + 50 * np.abs(np.diff(params[:, :3], axis=0)).sum(1)]
    nm = name(sub, task, run)
    Path(f"{OUT}/fmri").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{OUT}/fmri/{nm}.npz", roi=Yall.astype(np.float32),
                        roi_names=np.array(names + ["global signal", "global signal clean"]), motion=params, fd=fd, tr=TR)
    volume.commit()
    return {"run": nm, "n_vol": int(nt), "mean_fd_mm": round(float(fd.mean()), 3), "max_fd": round(float(fd.max()), 2),
            "mask_vox": int(bmask.sum())}


# ---------------------------------------------------------------------------------------------------------- features
@app.function(image=image, cpu=8.0, memory=32768, timeout=5400, volumes={"/evidence": volume}, max_containers=40)
def feat3(sub: int, task: int, run: int) -> str:
    return guard(_feat3, sub, task, run)


def _feat3(sub, task, run):
    import mne
    import numpy as np
    import pandas as pd
    from scipy.signal import butter, filtfilt, sosfiltfilt
    import b9ext
    import b9feat2
    import b9lib
    nm = name(sub, task, run)
    e = np.load(f"{OUT}/eeg/{nm}.npz"); f = np.load(f"{OUT}/fmri/{nm}.npz")
    x = e["eeg"].astype(np.float64) * 1e6; sf = float(e["sfreq"]); chans = [str(c) for c in e["channels"]]
    n_tr = min(len(f["roi"]), len(e["trig"]))
    nb = int(np.floor(n_tr * TR / 0.8))
    names = [str(n) for n in f["roi_names"]]
    R = f["roi"][:n_tr].astype(float)
    centers = (np.arange(nb) + 0.5) * 0.8
    Yb = np.stack([np.interp(centers, np.arange(n_tr) * TR, R[:, j], left=np.nan, right=np.nan) for j in range(R.shape[1])], 1)
    low = [n.lower().replace("'", "’") for n in names]
    Y = b9lib.target_lp(Yb)
    idx7 = [low.index(r) for r in b9lib.ROIS]
    b, a = butter(N=5, Wn=0.15 / (0.5 / TR), btype="low")                # NeuroBOLT's target formula with args.TR = 2.0
    T = filtfilt(b, a, R[:, idx7].T, axis=1); T = T - T.mean(1, keepdims=True)
    T = (T / (np.quantile(np.abs(T), 0.95, axis=1, keepdims=True) + 1e-8)).T
    x26 = b9ext.vu26(x, chans, sf)
    out = {}
    for tag, xx in (("", x), ("v26_", x26)):
        fam = b9feat2.frozen_families(xx, sf, nb)
        out.update({tag + k: v.astype(np.float32) for k, v in fam.items()})
    valid = np.isfinite(out["cf2"]).all(1)
    trig = e["trig"][:n_tr]
    mel = {}
    for tag, xx in (("", x), ("v26_", x26)):
        cube = np.full((n_tr, 8, xx.shape[0], 5), np.nan, np.float32)
        for bi, (lo, hi) in enumerate(b9ext.MEL_BANDS):
            sq = sosfiltfilt(butter(4, [lo, hi], btype="band", fs=sf, output="sos"), xx, axis=1) ** 2
            cs = np.concatenate([np.zeros((sq.shape[0], 1)), np.cumsum(sq, 1)], 1)
            for k, t in enumerate(trig):
                end = int(round(t * sf))
                for j in range(8):
                    a0, e0 = end - int(round((j + 1) * 2 * sf)), end - int(round(j * 2 * sf))
                    if a0 >= 0:
                        cube[k, j, :, bi] = np.log1p((cs[:, e0] - cs[:, a0]) / (e0 - a0))
        mel[tag + "mel_zp"] = cube
    Path(f"{OUT}/cache3").mkdir(parents=True, exist_ok=True)
    np.savez(f"{OUT}/cache3/{nm}.npz", valid=valid, Y7=Y[:, idx7].astype(np.float32), Yall=Y.astype(np.float32),
             Ynb=T.astype(np.float32), roi_names=np.array(names), channels=np.array(chans), **out, **mel)
    root = Path(f"{OUT}/nbfmt"); (root / "EEG").mkdir(parents=True, exist_ok=True); (root / "fMRI_difumo").mkdir(exist_ok=True)
    rawx = mne.io.RawArray(x26 * 1e-6, mne.create_info(b9ext.VU26, sf, "eeg"), verbose="ERROR")
    rawx.set_annotations(mne.Annotations(onset=trig, duration=np.zeros(len(trig)), description=["R149"] * len(trig)))
    mne.export.export_raw(str(root / "EEG" / f"{nm}_eeg.set"), rawx, fmt="eeglab", overwrite=True, verbose="ERROR")
    pd.DataFrame(R, columns=names).to_pickle(root / "fMRI_difumo" / f"{nm}_difumo64_roi.pkl")
    volume.commit()
    return {"run": nm, "n_tr": int(n_tr), "nb": nb, "valid": round(float(valid.mean()), 3)}


@app.local_entrypoint()
def main(stage: str = "eeg", subs: str = ""):
    S = [int(s) for s in subs.split(",")] if subs else list(range(1, 18))
    fn = {"eeg": eeg, "fmri": fmri, "feat3": feat3}[stage]
    jobs = [(s, t, r) for s in S for t in (1, 2) for r in (1, 2, 3)]
    log = HERE / "results" / f"ds116_{stage}.jsonl"
    with log.open("a", encoding="utf-8") as fh:
        for r in fn.starmap(jobs, return_exceptions=True):
            line = r if isinstance(r, str) else json.dumps({"error": repr(r)[:300]})
            fh.write(line + "\n"); fh.flush(); print(line[:300])
