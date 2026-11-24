"""Fit directed source-predicate scores and the pair projection for two-hop paths."""

import hashlib
import json

import numpy as np
import torch
from torch import nn

from .data import truth
from .predicates import extract, network


def best_cuts(z, y):
    cuts = np.full(y.shape[1], 1.0e6)
    for j in range(y.shape[1]):
        truth = y[:, j]
        num = int(truth.sum())
        if num < 2:
            continue
        order = np.argsort(-z[:, j], kind="stable")
        v = z[order, j]
        ends = np.r_[np.flatnonzero(v[1:] != v[:-1]), len(v) - 1]
        f = 2 * np.cumsum(truth[order])[ends] / (ends + 1 + num)
        cuts[j] = v[ends[np.argmax(f)]]
    return cuts


def average_precision(score, y):
    if not y.any():
        return None
    k = np.argsort(-score, kind="stable")
    yy = y[k]
    ends = np.r_[np.flatnonzero(np.diff(score[k]) != 0), len(k) - 1]
    tp = np.cumsum(yy)[ends]
    precision = tp / (1 + ends)
    return float(100 * (np.diff(np.r_[0, tp]) * precision).sum() / tp[-1])


@torch.inference_mode()
def infer(model, x):
    model.eval()
    return torch.cat([model(a.float()).cpu() for a in x.split(4096)]).numpy()


def fit_predicates(net, tok, raw, fields, folder, seed):
    rng = np.random.default_rng(42)
    xs = []
    ys = []
    weights = []
    device = next(net.parameters()).device
    for doc, x in zip(raw, extract(net, tok, raw), strict=True):
        y = truth(doc, fields)
        fg = y.any(1)
        negative = np.flatnonzero(~fg)
        subset = np.sort(
            np.r_[
                np.flatnonzero(fg),
                rng.choice(
                    negative,
                    min(len(negative), max(64, 3 * int(fg.sum()))),
                    replace=False,
                ),
            ]
        )
        # Maintain the published per-head sampling stream between documents.
        heads = subset // (len(doc["vertexSet"]) - 1)
        for h in np.unique(heads):
            rng.permutation(np.flatnonzero(heads == h))
        xs.append(x[subset])
        ys.append(y[subset].astype(np.float32))
        weights.append(np.full(len(subset), 1.0 / (len(raw) * len(subset)), np.float32))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    w = np.concatenate(weights)
    del xs, ys, weights
    mu = w @ x
    z = x - mu
    sd = np.sqrt(w @ (z * z)).clip(0.01)
    z /= sd
    moment = (z * w[:, None]).T
    cov = moment @ z
    cov.flat[:: len(cov) + 1] += 0.20
    coef = np.linalg.solve(cov, moment @ (y - w @ y))
    coef /= np.sqrt(w @ ((z @ coef) ** 2)).clip(0.01)
    np.savez(folder / "source-edge.npz", mu=mu, sd=sd, edge=coef)
    del moment, x, y, z
    xs = [[], []]
    ys = [[], []]
    for doc, x in zip(raw, extract(net, tok, raw), strict=True):
        digest = (
            hashlib.sha256(
                json.dumps(
                    doc["sents"], ensure_ascii=False, separators=(",", ":")
                ).encode()
            ).digest()[0]
            % 8
        )
        if digest == 1:
            continue
        group = int(digest == 0)
        xs[group].append(
            ((x.astype(np.float16).astype(np.float32) - mu) / sd).astype(np.float16)
        )
        ys[group].append(truth(doc, fields))
    x = [torch.from_numpy(np.concatenate(a)).to(device) for a in xs]
    del xs
    yy = [np.concatenate(a) for a in ys]
    del ys
    y = torch.from_numpy(yy[0]).to(device)
    pos = np.flatnonzero(yy[0].any(1))
    neg = np.flatnonzero(~yy[0].any(1))
    per = [np.flatnonzero(col) for col in yy[0].T]
    trained = [j for j, idx in enumerate(per) if len(idx)]
    rng = np.random.default_rng(42)
    torch.manual_seed(seed)
    model = network(len(fields)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.015)
    best = -1
    for step in range(1, 1501):
        rare = [rng.choice(per[j]) for j in rng.choice(trained, size=128)]
        idx = torch.from_numpy(
            np.r_[rare, rng.choice(pos, 128), rng.choice(neg, 768)]
        ).to(device)
        model.train()
        scores = model(x[0][idx].float())
        loss = (
            nn.functional.binary_cross_entropy_with_logits(
                scores, y[idx].float(), reduction="none"
            )
            .sum(1)
            .mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % 300 == 0:
            scores = infer(model, x[1])
            aps = [
                average_precision(a, b) for a, b in zip(scores.T, yy[1].T, strict=True)
            ]
            metric = np.mean([v for v in aps if v is not None])
            if metric > best:
                best = metric
                np.savez(
                    folder / "predicate-best.npz",
                    **{n: v.cpu().numpy() for n, v in model.state_dict().items()},
                    cut=best_cuts(scores, yy[1]),
                )
    (folder / "predicate-best.json").write_text(json.dumps(dict(source_fields=fields)))
