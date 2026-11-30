from functools import lru_cache

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .backbone import Document
from .data import parse_document
from .structure import top_two


class Margins:
    @torch.inference_mode()
    def __init__(self, net, tok, raw, catalog, fields):
        self.raw, self.net = raw, net
        device = next(net.parameters()).device
        self.docs = {}
        for start in range(0, len(raw), 2):
            entries = [
                parse_document({k: d[k] for k in ("sents", "vertexSet")}, tok)
                for d in raw[start : start + 2]
            ]
            ids = [torch.tensor(d["tokens"], device=device) for d in entries]
            pad = pad_sequence(ids, batch_first=True, padding_value=tok.pad_token_id)
            mask = (
                torch.arange(pad.shape[1], device=device)[None, :]
                < torch.tensor(list(map(len, ids)), device=device)[:, None]
            )
            for i, doc in enumerate(
                net.documents(
                    pad, mask.float(), [d["entity_positions"] for d in entries]
                ),
                start,
            ):
                self.docs[i] = Document(**{k: v.cpu() for k, v in vars(doc).items()})
        self.document = lru_cache(maxsize=16)(
            lambda i: Document(
                **{k: v.to(device) for k, v in vars(self.docs[i]).items()}
            )
        )
        ids, mask, lookup = catalog
        at = [lookup[r] for r in fields]
        rel = net.relation_model(
            input_ids=ids[at].to(device), attention_mask=mask[at].to(device)
        )[0][:, 0]
        self.desc = dict(zip(fields, rel, strict=True))
        self.support = lru_cache(maxsize=96)(self._support)

    def _support(self, s, rs, shown):
        docs = [self.document(d) for d in s]
        labels = []
        negatives = []
        pos = {r: [] for r in rs}
        for d, doc, visible in zip(s, docs, shown, strict=True):
            ann = {
                r: [
                    (f["h"], f["t"])
                    for f in self.raw[d]["labels"]
                    if f["r"] == r and f["h"] != f["t"]
                ]
                for r in visible
            }
            y, v = self.net.support_doc(doc, ann, rs, self.desc)
            labels.append(y)
            negatives.append(doc.pairs[~y.any(1)])
            for r, value in v.items():
                pos[r].append(value)
        proto = torch.stack([torch.cat(pos[r]).mean(0) for r in rs])
        nota, proto = self.net.prototypes(proto, torch.cat(negatives))
        return (
            nota,
            proto,
            self.net.background_contrast.prepare([d.pairs for d in docs], labels),
        )

    def read(self, row, details=False):
        s, q, rs, shown = row
        nota, proto, state = self.support(s, rs, shown)
        pq = self.document(q).pairs
        slots = pq @ nota.T
        c = self.net.background_contrast.score(state, pq)
        z = (pq @ proto.T + c - slots.max(1, keepdim=True).values).cpu().numpy()
        if not details:
            return z
        v = slots.cpu().numpy()
        top = np.partition(v, -2, axis=1)[:, -2:]
        return z, (
            top[:, 1] - top[:, 0],
            top[:, 1] - np.median(v, axis=1),
            c.cpu().numpy(),
        )


class EpisodeReader:
    def candidates(self, row, measurement=None):
        s, q, rs, shown = row
        z, parts = self.margins.read(row, True) if measurement is None else measurement
        base = self.dec.predict(s, q, rs, shown, z)[1]
        shifted = z + 5.0
        borderline = (
            (z <= 0)
            & (shifted > 0)
            & top_two(shifted)
            & ~base
            & (base.sum(1) < 2)[:, None]
        )
        # Phrase completion can add only to an empty native relation column.
        # The boundary verifier considers only entries already in the shifted native mask.
        borderline = self.dec.rules.scope.apply(
            borderline, self.raw[q]["vertexSet"], rs, self.dec.locality(s, rs)
        )
        e, j = np.where(borderline)
        if not len(e):
            return base, e, j, np.empty((0, 12), np.float32)
        gap, spread, contrast = parts
        n = len(self.raw[q]["vertexSet"])
        h, t = np.where(~np.eye(n, dtype=bool))
        rev = t * (n - 1) + h - (h > t)
        rank = np.argsort(np.argsort(-z, axis=0, kind="stable"), axis=0, kind="stable")
        count = np.zeros(len(rs))
        quality = np.zeros(len(rs))
        evidence = np.zeros(len(e))
        for col in np.unique(j):
            r = rs[col]
            donors = tuple(d for d, ann in zip(s, shown, strict=True) if r in ann)
            count[col] = sum(
                f["r"] == r and f["h"] != f["t"]
                for d in donors
                for f in self.raw[d]["labels"]
            )
            pred, cut, fit, _ = self.dic.choose(donors, r)
            if fit >= 0:
                ix = j == col
                quality[col] = fit
                evidence[ix] = np.clip(
                    self.dic.detector.val[q][e[ix], pred] - cut, -8.0, 8.0
                )
        m = z[e, j]
        x = np.column_stack(
            (
                m,
                gap[e],
                spread[e],
                contrast[e, j],
                m - z.max(0)[j],
                m - np.median(z, axis=0)[j],
                np.log1p(rank[e, j]),
                m - z[rev[e], j],
                np.full(len(e), np.log(len(z))),
                np.log1p(count[j]),
                quality[j],
                evidence,
            )
        ).astype(np.float32)
        assert np.isfinite(x).all() and np.all(base.sum(1) <= 2)
        return base, e, j, x


def per_edge_order(data, scores):
    row, edge = data["row"], data["edge"]
    order = np.lexsort((data["field"], -scores, edge, row))
    new = np.r_[True, (np.diff(row[order]) != 0) | (np.diff(edge[order]) != 0)]
    start = np.maximum.accumulate(np.where(new, np.arange(len(order)), 0))
    return order[np.arange(len(order)) - start < data["capacity"][order]]


def boundary_scores(features, params):
    beta = np.asarray(params["beta"])
    return (features - params["mu"]) / params["sd"] @ beta[:-1] + beta[-1]


def improve(reader, row, params, measurement=None):
    base, e, j, x = reader.candidates(row, measurement)
    final = base.copy()
    if len(e) and params["verifier"] is not None:
        field = np.array([reader.lookup[r] for r in row[2]])[j]
        data = dict(
            features=x,
            row=np.zeros(len(e), int),
            edge=e,
            field=field,
            capacity=2 - base.sum(1)[e],
        )
        score = boundary_scores(data["features"], params)
        take = per_edge_order(data, score)
        take = take[score[take] >= params["verifier"]]
        final[e[take], j[take]] = True
    assert (final | base == final).all() and (final.sum(1) <= 2).all()
    return base, final
