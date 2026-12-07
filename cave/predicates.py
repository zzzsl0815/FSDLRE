import json
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel

from .data import parse_document, truth
from .structure import admit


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


def pair_projection():
    generator = torch.Generator(device="cpu").manual_seed(42)
    return torch.randn((2, 768, 192), generator=generator) / 768**0.5


def pair_features(pairs, projection):
    head, tail = pairs.float().chunk(2, dim=1)
    a, b = head @ projection[0], tail @ projection[1]
    return torch.cat((a, b, a * b), dim=1)


@torch.inference_mode()
def extract(net, tok, raw):
    device = next(net.parameters()).device
    projection = pair_projection().to(device)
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
            yield pair_features(d.pairs, projection).cpu().numpy()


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
    levels = (0.0, -1.0, 1.0, -2.0, 2.0)

    def __init__(self, detector, raw, neighbors, fields, precision):
        self.precision = precision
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
        rates = []
        for delta in self.levels:
            mask = zz >= delta
            rates.append([mask[y].sum(0), mask.sum(0)])
        return np.array(rates), int(y.sum())

    def choose(self, ss, r):
        tables, positive = zip(*(self.count(d, r) for d in ss), strict=True)
        counts = np.sum(tables, axis=0)
        num = sum(positive)
        cap = max(positive)
        candidates = self.neighbors[self.fields.index(r)]
        for candidate in candidates:
            indices = [candidate, candidate + self.detector.k]
            tp, proposed = counts[:, :, indices].transpose(1, 0, 2)
            valid = (tp >= 1) & (
                self.precision.denominator * tp >= self.precision.numerator * proposed
            )
            if valid.any():
                quality = np.where(valid, 2 * tp / (proposed + num + 4.0), -1.0)
                level, direction = np.unravel_index(quality.argmax(), quality.shape)
                confidence = float(quality[level, direction])
                return int(indices[direction]), self.levels[level], confidence, cap
        return int(candidates[0]), 0.0, -1.0, cap

    def decode(self, base, q, rs, s, ann):
        offers = []
        room = base.sum(1) < 2
        for j, r in enumerate(rs):
            ss = tuple(i for i, a in zip(s, ann, strict=True) if r in a)
            h, delta, support, cap = self.choose(ss, r)
            if support < 0:
                continue
            val = self.detector.val[q][:, h] - delta
            pool = np.flatnonzero((~base[:, j]) & room & (val >= 0))
            take = pool[np.argsort(-val[pool], kind="stable")[:cap]]
            for e in take:
                offers.append((-support, -float(val[e]), int(e), j))
        final = admit(base.copy(), offers)
        assert np.all(final.sum(1) <= 2) and (final | base == final).all()
        return final
