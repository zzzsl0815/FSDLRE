"""Joint and individual support predictions, two-hop paths and continuation."""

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


def indices(n):
    return np.where(~np.eye(n, dtype=bool))


def affinity(idx, anchors, h, t, vec, prior):
    shared_h = h[idx, None] == h[anchors]
    shared_t = t[idx, None] == t[anchors]
    pair = []
    for x in vec:
        pair.append(x[idx] @ x[anchors].T)
    a, b, c = pair
    fh, ft = shared_h.mean(1), shared_t.mean(1)
    return np.column_stack(
        (
            fh,
            ft,
            fh * prior[0],
            ft * prior[1],
            shared_h.any(1),
            shared_t.any(1),
            a.max(1),
            b.max(1),
            c.max(1),
            np.minimum(a, b).max(1),
            (a * b).max(1),
            np.where(shared_h, b, -1).max(1),
            np.where(shared_t, a, -1).max(1),
            a.mean(1),
            b.mean(1),
            c.mean(1),
            np.full(len(idx), prior[0]),
            np.full(len(idx), prior[1]),
        )
    )


def logits(x, param):
    n = x.shape[1]
    return ((x - param[:n]) / param[n : 2 * n]) @ param[2 * n : -1] + param[-1]


class Recovery:
    def __init__(self, raw, x, paths, offsets, params):
        self.raw = raw
        self.x = x
        self.path = paths
        self.offsets = offsets
        if params is not None:
            self.coef = np.array(params["param"])
            self.cut = params["cut"]
        self.geometry = lru_cache(maxsize=48)(self.geometry)
        self.prior = lru_cache(maxsize=8000)(self.prior)

    def geometry(self, q):
        n = len(self.raw[q]["vertexSet"])
        h, t = indices(n)
        v = self.x[q].astype(np.float32)
        return (
            h,
            t,
            [normalize(block - block.mean(0)) for block in np.split(v, 3, axis=1)],
        )

    def prior(self, d, r):
        # Only the current support's demonstrated label can enter this method.
        n = len(self.raw[d]["vertexSet"])
        h, t = indices(n)
        pos = truth(self.raw[d], [r])[:, 0] > 0
        assert pos.any()
        prior = []
        for role in (h[pos], t[pos]):
            freq = np.bincount(role)
            prior.append(
                (0.5 + (freq * (freq - 1)).sum()) / (1 + len(role) * (len(role) - 1))
            )
        return prior

    def single(self, dec, s, q, rs, margin):
        assert len(s) == 1 and q not in s
        score = (
            margin
            - np.array([self.offsets[r] for r in rs])
            + self.path.score(s, q, rs, (rs,))
        )
        return dec.predict(s, q, rs, (rs,), margin, score)[1]

    def candidates(self, dec, s, q, rs, shown, native, recoverable=None):
        base = native - np.array([self.offsets[r] for r in rs])
        score = base + self.path.score(s, q, rs, shown)
        shortlist, decode = dec.prepare(s, q, rs, shown, native)
        _, k3 = decode(score)
        candidates = shortlist & ~k3 & k3.any(0)
        if recoverable is not None:
            candidates &= recoverable
        if candidates.any():
            _, without_path = decode(base)
            candidates &= without_path
        offers = []
        if not candidates.any():
            return k3, offers
        h, t, vec = self.geometry(q)
        for j in np.flatnonzero(candidates.any(0)):
            r = rs[j]
            ix = np.flatnonzero(candidates[:, j])
            anchor = np.flatnonzero(k3[:, j])
            top = anchor[np.argsort(-score[anchor, j], kind="stable")[:16]]
            p = np.mean(
                [self.prior(d, r) for d, ann in zip(s, shown, strict=True) if r in ann],
                axis=0,
            )
            general = np.column_stack(
                (
                    base[ix, j],
                    score[ix, j],
                    np.full(len(ix), score[top, j].max()),
                    np.full(len(ix), np.log1p(len(anchor))),
                    np.full(len(ix), np.log1p(len(ix))),
                )
            )
            features = np.c_[general, affinity(ix, top, h, t, vec, p)].astype(
                np.float32
            )
            offers.append((j, ix, features))
        return k3, offers

    def decision(self, dec, s, q, rs, shown, native, singles):
        assert len(s) == len(shown) == 3 and q not in s
        repeated = np.array([sum(r in rel for rel in shown) >= 2 for r in rs])
        k3, offers = self.candidates(dec, s, q, rs, shown, native, repeated)
        if not k3[:, repeated].any():
            return k3
        supported = np.zeros_like(k3)
        for rel, mask in zip(shown, singles, strict=True):
            loc = [rs.index(r) for r in rel]
            supported[:, loc] |= mask
        final = k3 & (~repeated | supported)
        for j, ix, features in offers:
            final[ix, j] = logits(features, self.coef) >= self.cut
        overflow = final.sum(1) > 2
        final[overflow] &= k3[overflow]
        return final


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
