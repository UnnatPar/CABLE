"""BRIDGE-010 shared code (no Modal objects): loading, scoring, the frozen linear model and the deep competitors.

Targets per run: Y = [EEG band power (C channels x 5 bands, flattened channel-major), global alpha].
Scored rows: valid bins with a complete 0-16 s fMRI lead window (t < n - 20), identical for every method.
"""
from pathlib import Path

import numpy as np

LEADS = list(range(21))                       # fMRI leads 0..20 bins = 0-16 s (BOLD lags EEG)
GRID = [1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7]
L_SEG = 128                                   # training crop / inference window for the deep models (102 s)


# ------------------------------------------------------------------------------------------------------ data
def zs(x):
    return (x - np.nanmean(x, 0, keepdims=True)) / (np.nanstd(x, 0, keepdims=True) + 1e-9)


def corr_cols(a, b):
    return np.nanmean(zs(a) * zs(b), 0)


def norm_name(s):
    s = str(s).lower().replace("’", "").replace("'", "").strip()
    return "global signal raw" if s == "global signal" else s


def load(ds, root="/evidence/bridge010", keep=None, channels=None, roi_order=None):
    """Runs of dataset `ds` ('nb' or 'ext'); optional run subset, channel subset (names) and ROI order (names)."""
    runs = []
    for f in sorted(Path(f"{root}/{ds}").glob("*.npz")):
        if keep is not None and f.stem not in keep:
            continue
        z = np.load(f, allow_pickle=True)
        ch = [str(c) for c in z["channels"]]
        E = z["E"].astype(np.float64); X = z["X"].astype(np.float64)
        names = [norm_name(n) for n in z["roi_names"]]
        if channels is not None:
            up = [c.upper() for c in ch]
            E = E[:, [up.index(c.upper()) for c in channels], :]
        if roi_order is not None:
            X = X[:, [names.index(n) for n in roi_order]]; names = list(roi_order)
        n, C, _ = E.shape
        ga = np.nanmean(E[:, :, 2], 1)
        ga = (ga - np.nanmean(ga)) / (np.nanstd(ga) + 1e-9)
        Y = np.c_[E.reshape(n, C * 5), ga]
        valid = z["valid"].astype(bool) & np.isfinite(Y).all(1)
        rows = np.where(valid & (np.arange(n) < n - LEADS[-1]))[0]
        runs.append({"run": f.stem, "sub": f.stem.split("-scan")[0], "X": X, "Y": Y, "valid": valid, "rows": rows,
                     "names": names, "channels": channels or ch})
    return runs


def score(P, run):
    """(median r over the channel x band targets, global-alpha r) on the scored rows."""
    r = run["rows"]
    rc = corr_cols(P[r], run["Y"][r])
    return float(np.nanmedian(rc[:-1])), float(rc[-1])


# ------------------------------------------------------------------------------- ours (frozen BRIDGE-008 difumo_k20)
def lag_design(Z, lags):
    T, K = Z.shape
    D = np.zeros((T, K * len(lags)))
    for i, l in enumerate(lags):
        D[:T - l, i * K:(i + 1) * K] = Z[l:]                      # lead: row t sees fMRI at t + l
    return D


def ours_predict(train, test, k=20, seed=3):
    """PCA(k) of fMRI on training runs, leads 0-16 s, ridge with alpha from 4 inner subject folds (b8rev.py)."""
    rng = np.random.default_rng(seed)
    Xtr = np.concatenate([r["X"][r["valid"]] for r in train])
    mu = Xtr.mean(0); _, _, vt = np.linalg.svd(Xtr - mu, full_matrices=False); V = vt[:k]
    D = {id(r): lag_design(zs((r["X"] - mu) @ V.T), LEADS) for r in train + test}
    pre = {id(r): (D[id(r)][r["rows"]].T @ D[id(r)][r["rows"]], D[id(r)][r["rows"]].T @ r["Y"][r["rows"]]) for r in train}
    XX = sum(v[0] for v in pre.values()); XY = sum(v[1] for v in pre.values())
    subs = sorted({r["sub"] for r in train}); rng.shuffle(subs); folds = [set(subs[j::4]) for j in range(4)]
    sc = {a: [] for a in GRID}
    for fs in folds:
        ho = [r for r in train if r["sub"] in fs]
        xx = XX - sum(pre[id(r)][0] for r in ho); xy = XY - sum(pre[id(r)][1] for r in ho)
        for a in GRID:
            W = np.linalg.solve(xx + a * np.eye(len(xx)), xy)
            sc[a].append(np.mean([np.nanmedian(corr_cols((D[id(r)] @ W)[r["rows"]], r["Y"][r["rows"]])) for r in ho]))
    a = max(GRID, key=lambda g: np.mean(sc[g]))
    W = np.linalg.solve(XX + a * np.eye(len(XX)), XY)
    return {r["run"]: D[id(r)] @ W for r in test}, {"alpha": a}


# ------------------------------------------------------------------------------------------------- deep models
def build(method, R, K, h, p, kernel=9):
    import math
    import torch
    from torch import nn

    class MLPLead(nn.Module):                                    # MLP over the 0-16 s lead window
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(nn.Conv1d(R, h, len(LEADS)), nn.GELU(), nn.Dropout(p), nn.Conv1d(h, h, 1), nn.GELU(),
                                  nn.Dropout(p), nn.Conv1d(h, K, 1))

        def forward(s, x):
            return s.net(nn.functional.pad(x.transpose(1, 2), (0, len(LEADS) - 1))).transpose(1, 2)

    class TCN(nn.Module):                                        # non-causal dilated residual CNN (about +-24 s)
        def __init__(s):
            super().__init__()
            s.inp = nn.Conv1d(R, h, 1)
            s.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(h, h, 5, dilation=d, padding=2 * d), nn.BatchNorm1d(h),
                                                    nn.GELU(), nn.Dropout(p)) for d in (1, 2, 4, 8)])
            s.out = nn.Conv1d(h, K, 1)

        def forward(s, x):
            z = s.inp(x.transpose(1, 2))
            for b in s.blocks:
                z = z + b(z)
            return s.out(z).transpose(1, 2)

    class GRUNet(nn.Module):                                     # bidirectional GRU
        def __init__(s):
            super().__init__()
            s.rnn = nn.GRU(R, h, num_layers=2, batch_first=True, bidirectional=True, dropout=p)
            s.out = nn.Linear(2 * h, K)

        def forward(s, x):
            return s.out(s.rnn(x)[0])

    class TransformerNet(nn.Module):                             # Transformer encoder, sinusoidal positions
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(R, h)
            layer = nn.TransformerEncoderLayer(h, 4, 2 * h, p, batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(layer, 3)
            s.out = nn.Linear(h, K)
            pos = torch.arange(L_SEG)[:, None]; div = torch.exp(torch.arange(0, h, 2) * (-math.log(1e4) / h))
            pe = torch.zeros(L_SEG, h); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
            s.register_buffer("pe", pe)

        def forward(s, x):
            return s.out(s.enc(s.inp(x) + s.pe[:x.shape[1]]))

    class Transcoder(nn.Module):
        """Liu, Tu & Sajda (arXiv 2212.02226), adapted: fMRI decoder = 5 temporal convs, EEG encoder = 5 channel-mixing
        convs (and the mirror pair for EEG -> fMRI); batch norm + ReLU on hidden layers; trained with 4 SSE losses."""
        def __init__(s):
            super().__init__()

            def stack(cin, cout, k):
                L = []
                for i in range(5):
                    a, b = (cin if i == 0 else h), (cout if i == 4 else h)
                    L.append(nn.Conv1d(a, b, k, padding=k // 2))
                    if i < 4:
                        L += [nn.BatchNorm1d(b), nn.ReLU()]
                return nn.Sequential(*L)
            s.fdec, s.eenc = stack(R, h, kernel), stack(h, K, 1)
            s.edec, s.fenc = stack(K, h, 1), stack(h, R, kernel)

        def f2e(s, x):
            return s.eenc(s.fdec(x.transpose(1, 2))).transpose(1, 2)

        def e2f(s, e):
            return s.fenc(s.edec(e.transpose(1, 2))).transpose(1, 2)

        def forward(s, x):
            return s.f2e(x)

    return {"mlp": MLPLead, "tcn": TCN, "gru": GRUNet, "transformer": TransformerNet, "transcoder": Transcoder}[method]()


def predict_deep(model, X, device):
    """Windowed inference (L_SEG, stride L_SEG/4), overlapping windows averaged."""
    import torch
    model.eval()
    n = len(X)
    L = min(L_SEG, n)
    starts = list(range(0, n - L + 1, L // 4))
    if starts[-1] != n - L:
        starts.append(n - L)
    xb = torch.tensor(np.stack([X[s:s + L] for s in starts]), dtype=torch.float32, device=device)
    with torch.no_grad():
        out = torch.cat([model(xb[i:i + 64]) for i in range(0, len(xb), 64)]).cpu().numpy()
    acc = np.zeros((n, out.shape[2])); cnt = np.zeros(n)
    for s, o in zip(starts, out):
        acc[s:s + L] += o; cnt[s:s + L] += 1
    return acc / cnt[:, None]


def val_score(model, runs, device):
    return float(np.mean([score(predict_deep(model, r["X"], device), r)[0] for r in runs]))


def fit_deep(method, cfg, train, val, device, seed=0, epochs=None):
    """Train one model. Generic models: AdamW, batch 16 crops, early stopping on `val` (patience 8, max 60 epochs)
    unless `epochs` is given. Transcoder: Adam, batch 1, 4 SSE losses, fixed 32 epochs (paper)."""
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    R, K = train[0]["X"].shape[1], train[0]["Y"].shape[1]
    model = build(method, R, K, cfg["h"], cfg.get("p", 0.2)).to(device)
    tc = method == "transcoder"
    opt = (torch.optim.Adam(model.parameters(), lr=cfg["lr"]) if tc else
           torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2))
    data = []
    for r in train:
        m = r["valid"][:, None] & np.isfinite(r["Y"])
        data.append((np.nan_to_num(r["X"]).astype(np.float32), np.nan_to_num(r["Y"]).astype(np.float32),
                     m.astype(np.float32)))
    lens = np.array([len(d[0]) for d in data], float)
    total = lens.sum()
    bs = 1 if tc else 16
    steps = int(total // 64) if tc else 50
    max_ep = 32 if tc else (epochs or 60)
    best, best_ep, best_state, bad = -9.0, 0, None, 0
    for ep in range(1, max_ep + 1):
        model.train()
        for _ in range(steps):
            idx = rng.choice(len(data), bs, p=lens / total)
            xs, ys, ms = [], [], []
            for i in idx:
                n = len(data[i][0]); L = min(L_SEG, n); s0 = rng.integers(0, n - L + 1)
                xs.append(data[i][0][s0:s0 + L]); ys.append(data[i][1][s0:s0 + L]); ms.append(data[i][2][s0:s0 + L])
            x = torch.tensor(np.stack(xs), device=device); y = torch.tensor(np.stack(ys), device=device)
            m = torch.tensor(np.stack(ms), device=device)
            if tc:
                e_hat = model.f2e(x); f_hat = model.e2f(y * m)
                loss = (((e_hat - y) ** 2) * m).sum() + ((f_hat - x) ** 2).sum() \
                    + ((model.e2f(e_hat) - x) ** 2).sum() + (((model.f2e(f_hat) - y) ** 2) * m).sum()
            else:
                loss = (((model(x) - y) ** 2) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        if tc or epochs is not None or not val:
            continue
        v = val_score(model, val, device)
        if v > best:
            best, best_ep, bad = v, ep, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if tc and val:
        best, best_ep = val_score(model, val, device), 32
    return model, best_ep, best


GRIDS = {"mlp": [dict(h=h, lr=lr) for h in (64, 256) for lr in (1e-3, 3e-4)],
         "tcn": [dict(h=h, lr=lr) for h in (64, 256) for lr in (1e-3, 3e-4)],
         "gru": [dict(h=h, lr=lr) for h in (64, 256) for lr in (1e-3, 3e-4)],
         "transformer": [dict(h=h, lr=lr) for h in (64, 256) for lr in (1e-3, 3e-4)],
         "transcoder": [dict(h=h, lr=lr) for h in (32, 128) for lr in (1e-3, 1e-4)]}


def deep_predict(method, train, val, test, device):
    """Select a config on `val` (seed 0), then train 3 seeds on train + val with the selected epoch count and average."""
    trials = []
    for cfg in GRIDS[method]:
        _, ep, v = fit_deep(method, cfg, train, val, device, seed=0)
        trials.append((v, ep, cfg))
    v, ep, cfg = max(trials, key=lambda t: t[0])
    preds = {r["run"]: [] for r in test}
    for seed in range(3):
        model, _, _ = fit_deep(method, cfg, train + val, [], device, seed=seed, epochs=max(ep, 1))
        for r in test:
            preds[r["run"]].append(predict_deep(model, r["X"], device))
    return ({k: np.mean(v_, 0) for k, v_ in preds.items()},
            {"cfg": cfg, "epochs": ep, "val": v, "trials": [(round(t[0], 4), t[1], t[2]) for t in trials]})
