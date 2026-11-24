"""Query-document evidence for first-fact recovery and singleton verification."""

import re
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .predicates import normalize as norm

STOP = set(
    "the and for are but from into with such been have whose this than that which subject object item entities entity particular used when where other using use often person".split()
)


@lru_cache(maxsize=32768)
def words(text):
    return frozenset(w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP)


def text_view(doc):
    spans = defaultdict(set)
    entities = doc["vertexSet"]
    loc = []
    for entity in entities:
        hits = set()
        for m in entity:
            lo, hi = m["pos"]
            spans[m["sent_id"]].update(range(lo, hi))
            hits.add(m["sent_id"])
        loc.append(sorted(hits))
    sentences = [
        words(" ".join(word for j, word in enumerate(sent) if j not in spans[i]))
        for i, sent in enumerate(doc["sents"])
    ]
    return sentences, frozenset().union(*sentences), loc


def semantic_input(corpus, q, e, relation, weight):
    ents = corpus.raw[q]["vertexSet"]
    h, t = divmod(int(e), len(ents) - 1)
    t += t >= h
    positions = np.arange(len(corpus.sent[q]))
    ends = []
    for ent in (ents[h], ents[t]):
        mentions = [m["sent_id"] for m in ent]
        ends.append(np.abs(positions[:, None] - mentions).min(1))
    offset = np.maximum(ends[0], ends[1])
    sent = corpus.sent[q] * weight
    sent = sent / np.linalg.norm(sent, axis=1, keepdims=True).clip(1.0e-8)
    values = 6 * (sent @ corpus.desc[relation])
    near = values[offset == offset.min()]
    return [
        values.max(),
        np.logaddexp.reduce(values) - np.log(len(values)),
        near.max(),
        np.logaddexp.reduce(near) - np.log(len(near)),
        (values - 0.75 * (ends[0] + ends[1])).max(),
    ]


@torch.inference_mode()
def corpus(raw, fields, defs, bert, device, projection=None, batch_size=40):
    # Generic BERT, mean of non-special wordpieces, 78-token input budget.
    sentences = []
    for d in raw:
        covered = {
            (m["sent_id"], i)
            for v in d["vertexSet"]
            for m in v
            for i in range(*m["pos"])
        }
        sentences.extend(
            " ".join("entity" if (j, i) in covered else w for i, w in enumerate(s))
            for j, s in enumerate(d["sents"])
        )
    definitions = [defs[r]["name"] + ". " + defs[r]["description"] for r in fields]
    texts = list(dict.fromkeys(sentences + definitions))
    lookup = {s: i for i, s in enumerate(texts)}
    tok = AutoTokenizer.from_pretrained(bert)
    model = (
        AutoModel.from_pretrained(
            bert, attn_implementation="sdpa", add_pooling_layer=False
        )
        .to(device)
        .eval()
    )
    ids = tok(texts, add_special_tokens=False, truncation=True, max_length=78)[
        "input_ids"
    ]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    result = np.empty((len(ids), 768), np.float32)
    for j in range(0, len(order), batch_size):
        batch = order[j : j + batch_size]
        arr = np.zeros((len(batch), max(len(ids[i]) for i in batch) + 2), np.int64)
        inside = np.zeros_like(arr)
        for k, i in enumerate(batch):
            seq = ids[i]
            arr[k, : len(seq) + 2] = [tok.cls_token_id, *seq, tok.sep_token_id]
            inside[k, 1 : len(seq) + 1] = 1
        tokens = torch.tensor(arr, device=device)
        mask = torch.tensor(inside, device=device)
        h = model(
            input_ids=tokens, attention_mask=tokens.ne(tok.pad_token_id)
        ).last_hidden_state
        result[batch] = (
            ((h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1))
            .cpu()
            .numpy()
        )
    which = [lookup[s] for s in sentences]
    if projection is None:
        v = result[which]
        center = v.mean(0)
        v -= center
        eig, basis = np.linalg.eigh(v.T @ v / (len(v) - 1))
        projection = center, basis[:, -96:] / np.maximum(eig[-96:], 0.01) ** 0.25
    center, basis = projection
    out = norm((result - center) @ basis)
    blocks = np.split(out[which], np.cumsum([len(d["sents"]) for d in raw])[:-1])
    return SimpleNamespace(
        raw=raw,
        sent=blocks,
        desc={r: out[lookup[s]] for r, s in zip(fields, definitions, strict=True)},
        projection=projection,
    )


class Passages:
    def __init__(self, corpus, names, defs, tok, device):
        self.device = device
        self.names = sorted(names)
        self.prefix = {}
        for r in self.names:
            tokens = tok(
                defs[r]["name"] + ". " + defs[r]["description"],
                add_special_tokens=False,
            )["input_ids"]
            self.prefix[r] = [tok.cls_token_id, *tokens[:40], tok.sep_token_id]
        types = {
            "PER": "person",
            "ORG": "organization",
            "LOC": "location",
            "TIME": "time",
            "NUM": "number",
            "MISC": "entity",
        }
        lines = []
        sizes = []
        for doc in corpus.raw:
            locations = defaultdict(dict)
            for ent in doc["vertexSet"]:
                for m in ent:
                    a, b = m["pos"]
                    s = m["sent_id"]
                    for i in range(a, b):
                        locations[s][i] = (
                            types.get(m["type"], "entity") if i == a else ""
                        )
            sizes.append(len(doc["sents"]))
            for s, sent in enumerate(doc["sents"]):
                lines.append(
                    " ".join(locations[s].get(i, w) for i, w in enumerate(sent))
                )
        tokens = tok(lines, add_special_tokens=False, truncation=True, max_length=64)[
            "input_ids"
        ]
        offsets = np.r_[0, np.cumsum(sizes)]
        self.sent = [
            tokens[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)
        ]
        keys = np.stack([corpus.desc[r] for r in self.names])
        self.picks = [
            np.argsort(-(keys @ v.T), axis=1, kind="stable")[:, :3] for v in corpus.sent
        ]
        self.rel = {r: i for i, r in enumerate(self.names)}
        self.sep = tok.sep_token_id

    def batch(self, items):
        tokens = []
        types = []
        indices = []
        for q, r in items:
            take = self.picks[q][self.rel[r]]
            indices.append(take)
            pre = self.prefix[r]
            for j in take:
                rest = self.sent[q][j] + [self.sep]
                tokens.append(pre + rest)
                types.append([0] * len(pre) + [1] * len(rest))
        width = max(map(len, tokens))
        ids = np.zeros((len(tokens), width), dtype=np.int64)
        tt = np.zeros_like(ids)
        for i, (seq, typ) in enumerate(zip(tokens, types, strict=True)):
            ids[i, : len(seq)] = seq
            tt[i, : len(seq)] = typ
        return (
            torch.from_numpy(ids).to(self.device),
            torch.from_numpy(tt).to(self.device),
            indices,
        )


class ArticleReader(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            bert, attn_implementation="sdpa", add_pooling_layer=False
        )
        self.bert.requires_grad_(False)
        self.bert.encoder.layer[-2:].requires_grad_(True)
        self.head = nn.Linear(768, 1)
        torch.manual_seed(5324)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, texts, items):
        ids, types, take = texts.batch(items)
        z = self.head(
            self.bert(
                input_ids=ids, attention_mask=ids.ne(0), token_type_ids=types
            ).last_hidden_state[:, 0]
        ).flatten()
        idx = np.repeat(np.arange(len(items)), [len(js) for js in take])
        col = np.concatenate([np.arange(len(js)) for js in take])
        padded = z.new_full((len(items), 3), -1e4)
        padded[idx, col] = z
        pooled = padded.logsumexp(1) - padded.new_tensor([len(js) for js in take]).log()
        return pooled, padded, take


@torch.inference_mode()
def inference(model, texts, items):
    out = {}
    ordered = sorted(
        set(items),
        key=lambda v: (
            max(len(texts.sent[v[0]][i]) for i in texts.picks[v[0]][texts.rel[v[1]]]),
            v,
        ),
    )
    for start in range(0, len(ordered), 12):
        group = ordered[start : start + 12]
        z, _, _ = model(texts, group)
        out.update(zip(group, z.cpu().tolist(), strict=True))
    return out


def interleave(base, alternative):
    n = min(10, len(base))
    out = list(base[: min(3, n)])
    positions = [0, 0]
    lists = (alternative, base)
    side = 0
    while len(out) < n:
        seq = lists[side]
        ix = positions[side]
        while seq[ix] in out:
            ix += 1
        out.append(seq[ix])
        positions[side] = ix + 1
        side = 1 - side
    return np.asarray(out)


class ArticleEvidence:
    def __init__(self, raw, fields, defs, tok, bert, device, folder):
        import json

        self.raw = raw
        self.defs = defs
        self.idf = json.loads((folder / "idf.json").read_text())
        with np.load(folder / "article-projection.npz") as a:
            self.corpus = corpus(
                raw, fields, defs, bert, device, (a["center"], a["basis"])
            )
        passages = Passages(self.corpus, fields, defs, tok, device)
        model = ArticleReader(bert).to(device).eval()
        state = load_file(str(folder / "reader.safetensors"))
        target = {name: v for name, v in model.named_parameters() if v.requires_grad}
        if target.keys() != state.keys():
            raise ValueError("Incomplete article reader")
        with torch.no_grad():
            for name, v in target.items():
                v.copy_(state[name])
        keys = [(q, r) for q in range(len(raw)) for r in fields]
        self.article = inference(model, passages, keys)
        with np.load(folder / "semantic.npz") as z:
            self.configure(
                raw,
                defs,
                self.idf,
                self.corpus,
                z["w3"],
                z["3within_article"],
                self.article,
            )

    @classmethod
    def from_source_fold(cls, raw, defs, idf, view, weight, mat, scores):
        reader = cls.__new__(cls)
        reader.configure(raw, defs, idf, view, weight, mat, scores)
        return reader

    def configure(self, raw, defs, idf, view, weight, mat, scores):
        from copy import copy

        self.raw = raw
        self.defs = defs
        self.idf = idf
        self.corpus = copy(view)
        self.weight = weight
        self.article = scores
        self.text = [text_view(d) for d in raw]
        self.locations = [
            [sorted({m["sent_id"] for m in e}) for e in d["vertexSet"]] for d in raw
        ]
        self.types = [[e[0]["type"] for e in d["vertexSet"]] for d in raw]
        self.corpus.desc = {
            r: (v + v @ mat) / max(1e-8, np.linalg.norm(v + v @ mat))
            for r, v in self.corpus.desc.items()
        }

    def features(self, s, q, r, j, z, room, dictionary):
        n = len(self.types[q])
        pred, cut, confidence, _ = dictionary.choose((s,), r)
        rank = np.argsort(-z[:, j], kind="stable")
        values = dictionary.detector.val[q][:, pred]
        edges = (
            interleave(rank, np.argsort(-values, kind="stable"))
            if confidence >= 0
            else rank[:10]
        )
        edges = edges[room[edges] > 0]
        if len(edges) == 0:
            return None
        # The capture used for fitting stores individual edge features in float32.
        native = z[edges, j].astype(np.float32)
        pick = int(np.argmax(native))
        edge = int(edges[pick])
        h, t = divmod(edge, n - 1)
        t += int(t >= h)
        ordered = sorted(native.astype(float), reverse=True)
        facts = {
            (f["h"], f["t"])
            for f in self.raw[s]["labels"]
            if f["r"] == r and f["h"] != f["t"]
        }
        types = {(self.types[s][a], self.types[s][b]) for a, b in facts}
        loc = self.locations[q]
        distance = min(abs(u - v) for u in loc[h] for v in loc[t])
        pair = np.array(
            [
                np.log1p(len(rank)),
                np.log1p(len(facts)),
                (self.types[q][h], self.types[q][t]) in types,
                np.log1p(len(loc[h])),
                np.log1p(len(loc[t])),
                np.log1p(distance),
                int(confidence >= 0),
                np.clip(values[edge] - cut, -10, 10) if confidence >= 0 else 0,
            ],
            dtype=np.float32,
        )
        basic = [
            ordered[0],
            ordered[0] - ordered[min(1, len(ordered) - 1)],
            np.mean(ordered),
            np.std(ordered),
            *pair,
        ]
        sentences, tokens, locations = self.text[q]
        scope = [sentences[k] for k in sorted(set(locations[h]) | set(locations[t]))]
        for field in ("name", "description"):
            terms = words(self.defs[r][field])
            total = sum(self.idf.get(w, 0.0) for w in terms) or 1.0

            def coverage(text):
                return sum(self.idf.get(w, 0.0) for w in terms & text) / total

            basic.extend(
                [
                    coverage(tokens),
                    max(map(coverage, sentences), default=0.0),
                    max(map(coverage, scope), default=0.0),
                ]
            )
        return edge, np.r_[
            basic,
            semantic_input(self.corpus, q, edge, r, self.weight),
            self.article[q, r],
        ]

    def apply(self, row, old, z, dictionary, rule):
        (s,), q, rs, _ = row
        result = old.copy()
        offers = []
        room = 2 - old.sum(1)
        params = rule["parameters"]
        beta = np.asarray(params["beta"])
        for j, r in enumerate(rs):
            if old[:, j].any() or z[:, j].max() > 0:
                continue
            feature = self.features(s, q, r, j, z, room, dictionary)
            if feature is None:
                continue
            e, x = feature
            logit = ((x - params["mu"]) / params["sd"]) @ beta[:-1] + beta[-1]
            prob = np.exp(-np.logaddexp(0.0, -logit))
            if prob >= rule["add"]:
                offers.append((-prob, e, j))
        for _, e, j in sorted(offers):
            if result[e].sum() < 2:
                result[e, j] = True
        for j in np.flatnonzero(old.sum(0) == 1):
            if self.article[q, rs[j]] < rule["veto"]:
                result[:, j] = False
        return result
