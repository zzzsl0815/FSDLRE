"""Source-calibrated relation thresholds and two-hop path evidence."""

from functools import lru_cache

import numpy as np
import torch

from .data import truth
from .predicates import normalize

GRID = np.arange(-3, 3.1, 0.5)


def best(x):
    a = np.flatnonzero(np.isclose(x, x.max(), rtol=0, atol=1e-12))
    return int(a[np.argmin(np.abs(GRID[a]))])


def offsets(fields, bank, curves, ids, x, neighbors=5):
    center = bank.mean(0)
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-8)
    sim = unit(x - center) @ unit(bank - center).T
    ok = np.array([[r != s for s in fields] for r in ids])
    sim[~ok] = -np.inf
    n = min(neighbors, int(ok.sum(1).min()))
    if n < 1:
        raise ValueError("Calibration requires an eligible source relation")
    neighbors = np.argsort(-sim, axis=1, kind="stable")[:, :n]
    return dict(
        zip(ids, [float(GRID[best(v)]) for v in curves[neighbors].mean(1)], strict=True)
    )


def features(logits, h1, h2, s1, s2, device, bins=128):
    e, nrel = logits.shape
    n = int((1 + np.sqrt(1 + 4 * e)) / 2)
    h, t = np.where(~np.eye(n, dtype=bool))
    assert e == len(h)
    adjacency = np.zeros((n, n, nrel), np.float32)
    adjacency[h, t] = logits
    idx = np.arange(n)
    adjacency[idx, idx] = -np.inf
    pred = adjacency > 0
    pred &= (
        np.argsort(np.argsort(-adjacency, axis=2, kind="stable"), axis=2, kind="stable")
        < 2
    )
    pred &= (
        np.argsort(np.argsort(-adjacency, axis=1, kind="stable"), axis=1, kind="stable")
        < 2
    )
    i, j, c = np.where(pred)
    w = 1.0 / (1.0 + np.exp(-np.clip(adjacency[i, j, c], 0, 40)))
    if n < 3:
        return np.zeros((e, bins), np.float32)
    u = np.r_[i, j]
    v = np.r_[j, i]
    label = np.r_[c, c + nrel]
    value = np.tile(w, 2)

    def sketch(hashmap, sign):
        arr = np.zeros((n, n, bins), np.float32)
        np.add.at(arr, (u, v, hashmap[label]), value * sign[label])
        return torch.fft.rfft(torch.from_numpy(arr).to(device), dim=2)

    a, b = sketch(h1, s1), sketch(h2, s2)
    # Self-loops have zero mass, so multiplication sums only over intermediates distinct from both endpoints.
    actual = torch.bmm(
        a.permute(2, 0, 1).contiguous(), b.permute(2, 0, 1).contiguous()
    ).permute(1, 2, 0)

    def recover(z):
        return torch.fft.irfft(z, n=bins, dim=2)[h, t].cpu().numpy().astype(np.float32)

    return recover(actual)


class EdgeReader:
    def __init__(self, raw, features, ends):
        self.raw = raw
        self.docs = [normalize(features[a:b]) for a, b in zip(ends[:-1], ends[1:])]
        self.prototype = lru_cache(maxsize=8000)(self.prototype)

    def prototype(self, d, r):
        x = self.docs[d]
        n = len(self.raw[d]["vertexSet"])
        h, t = np.where(~np.eye(n, dtype=bool))
        pos = truth(self.raw[d], [r])[:, 0] > 0
        negative = ~pos & (np.isin(h, h[pos]) | np.isin(t, t[pos]))
        if not negative.any():
            negative = ~pos
        assert pos.any()
        if not negative.any():
            return np.zeros(x.shape[1], np.float32), 0.0
        vec = x[pos].mean(0) - x[negative].mean(0)
        scale = max(np.std(x @ vec), 0.03)
        vec = vec * pos.sum() / (pos.sum() + 2) / scale
        center = 0.5 * ((x[pos] @ vec).mean() + (x[negative] @ vec).mean())
        return vec, float(center)

    def score(self, s, q, rs, shown):
        vec, bias = [], []
        for r in rs:
            donors = [
                self.prototype(d, r)
                for d, rel in zip(s, shown, strict=True)
                if r in rel
            ]
            a, b = zip(*donors)
            vec.append(np.mean(a, 0))
            bias.append(np.mean(b))
        return np.clip(self.docs[q] @ np.stack(vec, axis=1) - bias, -3, 3)


def path_reader(raw, pairs, projection, device):
    mu, sd, coef = (projection[k] for k in ("mu", "sd", "edge"))
    rng = np.random.default_rng(42)
    size = 2 * coef.shape[1]
    hashes = [rng.integers(128, size=size) for _ in range(2)]
    signs = [rng.choice([-1.0, 1.0], size) for _ in range(2)]
    tables = [
        features(((x.astype(np.float32) - mu) / sd) @ coef, *hashes, *signs, device)
        for x in pairs
    ]
    return EdgeReader(
        raw, np.concatenate(tables), np.r_[0, np.cumsum(list(map(len, tables)))]
    )
