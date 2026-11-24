import json
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel

from .data import parse_document, truth


def network(n):
    return nn.Sequential(
        nn.Linear(576, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(256, n),
    )


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-8)


def embed(catalog, fields, tok, bert):
    ids, mask, mapping = catalog
    order = [mapping[r] for r in fields]
    ti = ids[order]
    am = mask[order]
    m = AutoModel.from_pretrained(bert).eval()
    with torch.inference_mode():
        last = m(input_ids=ti, attention_mask=am).last_hidden_state
        keep = am.bool() & (ti != tok.cls_token_id) & (ti != tok.sep_token_id)
        assert keep.any(1).all()
        return ((last * keep[:, :, None]).sum(1) / keep.sum(1)[:, None]).cpu().numpy()


@torch.inference_mode()
def extract(net, tok, raw):
    device = next(net.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(42)
    random = (torch.randn((2, 768, 192), generator=g) / 768**0.5).to(device)
    for i in range(0, len(raw), 4):
        docs = [
            parse_document(
                dict(sents=d["sents"], vertexSet=d["vertexSet"], labels=[]), tok
            )
            for d in raw[i : i + 4]
        ]
        ids = [torch.as_tensor(doc["tokens"], device=device) for doc in docs]
        pad = pad_sequence(ids, batch_first=True, padding_value=tok.pad_token_id)
        mask = (
            torch.arange(pad.shape[1], device=device)[None, :]
            < torch.tensor([len(v) for v in ids], device=device)[:, None]
        )
        for d, doc in zip(
            net.documents(pad, mask, [doc["entity_positions"] for doc in docs]),
            raw[i : i + 4],
            strict=True,
        ):
            n = len(doc["vertexSet"])
            assert len(d.pairs) == n * (n - 1)
            h, t = d.pairs.float().chunk(2, dim=1)
            a = h @ random[0]
            b = t @ random[1]
            yield torch.cat((a, b, a * b), dim=1).cpu().numpy()


class PredicateScores:
    @torch.inference_mode()
    def __init__(self, raw, pairs, folder, device):
        self.names = json.loads((folder / "predicate-best.json").read_text())[
            "source_fields"
        ]
        self.k = len(self.names)
        with np.load(folder / "source-edge.npz") as a:
            mu, sd = a["mu"], a["sd"]
        model = network(self.k).to(device).eval()
        with np.load(folder / "predicate-best.npz") as a:
            cut = a["cut"]
            model.load_state_dict(
                {k: torch.from_numpy(a[k]) for k in model.state_dict()}
            )
        self.val = []
        for doc, x in zip(raw, pairs, strict=True):
            val = (
                model(torch.tensor((x.astype(np.float32) - mu) / sd, device=device))
                .cpu()
                .numpy()
                - cut
            )
            n = len(doc["vertexSet"])
            h, t = np.where(~np.eye(n, dtype=bool))
            reverse = t * (n - 1) + h - (h > t)
            self.val.append(np.c_[val, val[reverse]].astype(np.float32))


class Dictionary:
    def __init__(self, detector, raw, neighbors, fields):
        self.detector = detector
        self.raw = raw
        self.neighbors = neighbors
        self.fields = fields
        self.count = lru_cache(maxsize=10000)(self.count)
        self.choose = lru_cache(maxsize=12000)(self.choose)

    def count(self, d, r):
        y = truth(self.raw[d], [r])[:, 0] > 0
        assert y.any()
        zz = self.detector.val[d]
        deltas = (0.0, -1.0, 1.0, -2.0, 2.0)
        rates = []
        for delta in deltas:
            mask = zz >= delta
            rates.append([mask[y].sum(0), mask.sum(0)])
        return np.array(rates), int(y.sum())

    def choose(self, ss, r):
        tables, positive = zip(*(self.count(d, r) for d in ss), strict=True)
        counts = np.sum(tables, axis=0)
        num = sum(positive)
        cap = max(positive)
        j = self.fields.index(r)
        k = self.detector.k
        opts = self.neighbors[j]
        picks = [idx + shift for idx in opts for shift in (0, k)]
        # Rows are threshold choices, columns are ordered candidate predicates.
        tp, pr = counts[:, :, picks].transpose(1, 0, 2)
        quality = np.where(
            (tp >= 1) & (3 * tp >= 2 * pr), 2 * tp / (pr + num + 4.0), -1.0
        )
        level, col = np.unravel_index(np.argmax(quality), quality.shape)
        return (
            int(picks[col]),
            (0.0, -1.0, 1.0, -2.0, 2.0)[level],
            float(quality[level, col]),
            cap,
        )

    def decode(self, base, q, rs, s, ann, active_only=False):
        final = base.copy()
        offers = []
        for j, r in enumerate(rs):
            active = bool(base[:, j].any())
            if active_only and not active:
                continue
            ss = tuple(i for i, a in zip(s, ann, strict=True) if r in a)
            h, delta, support, cap = self.choose(ss, r)
            if support < 0:
                continue
            val = self.detector.val[q][:, h] - delta
            pool = np.flatnonzero((~base[:, j]) & (base.sum(1) < 2) & (val >= 0))
            take = pool[np.argsort(-val[pool], kind="stable")[:cap]]
            for e in take:
                offers.append((support, float(val[e]), int(e), j))
        for _, _, e, j in sorted(offers, key=lambda a: (-a[0], -a[1], a[2], a[3])):
            if final[e].sum() < 2:
                final[e, j] = True
        assert np.all(final.sum(1) <= 2) and (final | base == final).all()
        return final


class RoleThreshold:
    def __init__(self, raw):
        self.raw = raw
        self.types = [
            tuple(
                frozenset(m.get("type") for m in entity) for entity in doc["vertexSet"]
            )
            for doc in raw
        ]
        self.examples = lru_cache(maxsize=10000)(self.examples)

    def examples(self, supports, r):
        pairs = [
            (d, h, t)
            for d in supports
            for h, t in sorted(
                {
                    (f["h"], f["t"])
                    for f in self.raw[d]["labels"]
                    if f["r"] == r and f["h"] != f["t"]
                }
            )
        ]
        if len(pairs) < 2:
            return (None, None)
        types = [set().union(*(self.types[p[0]][p[i]] for p in pairs)) for i in (1, 2)]
        return tuple(
            next(iter(v)) if len(v) == 1 and v <= KNOWN_TYPES else None for v in types
        )

    def conflicts(self, row, pred):
        sup, q, rels, shown = row
        n = len(self.types[q])
        mask = np.zeros_like(pred)
        for j, r in enumerate(rels):
            edges = np.flatnonzero(pred[:, j])
            if not len(edges):
                continue
            donors = tuple(
                d for d, visible in zip(sup, shown, strict=True) if r in visible
            )
            htype, ttype = self.examples(donors, r)
            if htype is None and ttype is None:
                continue
            for e in edges:
                h, t = divmod(int(e), n - 1)
                t += int(t >= h)
                hset, tset = self.types[q][h], self.types[q][t]
                mask[e, j] = bool(
                    (htype and hset and hset <= KNOWN_TYPES and htype not in hset)
                    or (ttype and tset and tset <= KNOWN_TYPES and ttype not in tset)
                )
        return mask

    def apply(self, row, pred, margin):
        return pred & ~(self.conflicts(row, pred) & (margin < 2.0))


KNOWN_TYPES = frozenset(("PER", "ORG", "LOC", "TIME", "NUM"))
