"""
Benign-only autoencoder: a small MLP trained to reconstruct benign full-flow features. Its
reconstruction error is an anomaly score that needs no attack labels, so it can flag attack
types the supervised LightGBM never saw (tested by the leave-one-attack-out runs).

Inputs are log1p-compressed (flow statistics are heavy-tailed) and robust-scaled with the
benign training median / IQR; NaN (e.g. no backward packets) becomes 0 after scaling plus a
missing-indicator column, so the network sees "absent" explicitly.
"""

import numpy as np
import torch
from torch import nn


class _AE(nn.Module):
    def __init__(self, d, hidden, bottleneck):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, bottleneck), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(bottleneck, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def forward(self, x):
        return self.dec(self.enc(x))


class BenignAutoencoder:
    def __init__(self, hidden=64, bottleneck=16, epochs=30, batch_size=1024, lr=1e-3,
                 patience=4, seed=42, threads=16):
        self.hidden, self.bottleneck = hidden, bottleneck
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience
        self.seed, self.threads = seed, threads

    def _transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        Z = np.sign(X) * np.log1p(np.abs(X))
        miss = np.isnan(Z)
        Z = (Z - self.med) / self.iqr
        Z[miss] = 0.0
        return np.hstack([Z, miss[:, self.miss_cols].astype(np.float64)]).astype(np.float32)

    def fit(self, X_benign_train, X_benign_val, log=print):
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        X = np.asarray(X_benign_train, dtype=np.float64)
        Z = np.sign(X) * np.log1p(np.abs(X))
        self.med = np.nanmedian(Z, axis=0)
        q75, q25 = np.nanpercentile(Z, [75, 25], axis=0)
        self.iqr = np.where(q75 - q25 > 1e-9, q75 - q25, 1.0)
        self.miss_cols = np.flatnonzero(np.isnan(X).any(0))
        tr = torch.from_numpy(self._transform(X))
        va = torch.from_numpy(self._transform(X_benign_val))
        self.net = _AE(tr.shape[1], self.hidden, self.bottleneck)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for epoch in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(tr), generator=g).split(self.batch_size):
                xb = tr[idx]
                loss = ((self.net(xb) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            v = float(self._errors(va).mean())
            log(f"[ae] epoch {epoch + 1}: benign val recon {v:.4f}")
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self._cache_numpy()
        return self

    @torch.no_grad()
    def _errors(self, Zt):
        self.net.eval()
        return ((self.net(Zt) - Zt) ** 2).mean(1).numpy()

    def _cache_numpy(self):
        # inference runs in plain NumPy: a single-row PyTorch call costs ~200 us of framework
        # overhead, the same forward pass in NumPy a few us (results agree to float32 precision)
        lin = [m for m in list(self.net.enc) + list(self.net.dec) if isinstance(m, nn.Linear)]
        self._np = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in lin]

    def score(self, X):
        """Reconstruction error per row (higher = less benign-like)."""
        if not hasattr(self, "_np"):
            self._cache_numpy()
        Z = self._transform(X)
        h = Z
        for i, (W, b) in enumerate(self._np):
            h = h @ W + b
            if i != len(self._np) - 1:  # ReLU after every layer except the output
                np.maximum(h, 0, out=h)
        return ((h - Z) ** 2).mean(1)

    def state(self):
        return {"net": self.net.state_dict(), "med": self.med, "iqr": self.iqr, "miss_cols": self.miss_cols,
                "dims": (self.hidden, self.bottleneck)}

    @classmethod
    def from_state(cls, s):
        obj = cls(*s["dims"])
        obj.med, obj.iqr, obj.miss_cols = s["med"], s["iqr"], s["miss_cols"]
        d = len(obj.med) + len(obj.miss_cols)
        obj.net = _AE(d, *s["dims"])
        obj.net.load_state_dict(s["net"])
        obj.net.eval()
        obj._cache_numpy()
        return obj
