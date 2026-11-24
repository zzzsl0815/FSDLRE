"""Train the shared article reader on source triples with held-relation predictions."""

import json
from collections import Counter
from hashlib import sha256

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .article import ArticleReader, Passages, corpus, inference, text_view


def key(*args):
    return sha256(repr(args).encode()).digest()


class SemanticReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.correction = nn.Parameter(torch.zeros(96))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, sent, mask, keys):
        # Keeping positive dimension weights retains the meaning of cosine similarity.
        weight = torch.exp(0.75 * torch.tanh(self.correction))
        affinity = 6 * (F.normalize(sent * weight, dim=-1) @ keys.T)
        values = affinity.masked_fill(~mask[:, :, None], -torch.inf)
        return values.logsumexp(1) - mask.sum(1).float().log()[:, None] + self.bias


def fit_reader(corpus, train_names):
    truth = torch.tensor([[r in labels for r in train_names] for labels in corpus.gold])
    n = len(truth)
    pos = truth.sum(0)
    assert (pos > 0).all() and (pos < n).all()
    weights = torch.where(truth, n / (2 * pos), n / (2 * (n - pos)))
    names = torch.from_numpy(np.stack([corpus.desc[r] for r in train_names])).float()
    rows = [torch.from_numpy(x).float() for x in corpus.sent]
    sent = nn.utils.rnn.pad_sequence(rows, batch_first=True)
    mask = (
        torch.arange(sent.shape[1])[None]
        < torch.tensor([len(row) for row in rows])[:, None]
    )
    model = SemanticReader()
    opt = torch.optim.Adam(model.parameters(), lr=0.012)
    generator = torch.Generator().manual_seed(3017)
    for _ in range(12):
        for ids in torch.randperm(n, generator=generator).split(96):
            pred = model(sent[ids], mask[ids], names)
            loss = (
                F.binary_cross_entropy_with_logits(
                    pred, truth[ids].float(), reduction="none"
                )
                * weights[ids]
            ).mean() + 0.015 * model.correction.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return np.exp(0.75 * np.tanh(model.correction.detach().numpy()))


def plan(corpus, names, docs):
    ids = sorted(docs)
    qvec = F.normalize(
        torch.tensor(np.stack([v.mean(0) for v in corpus.sent])), dim=-1
    ).numpy()
    keys = np.stack([corpus.desc[r] for r in names])
    similarities = keys @ keys.T
    np.fill_diagonal(similarities, -np.inf)
    pairs = sorted(
        {
            tuple(sorted((i, j)))
            for i in range(len(names))
            for j in np.argsort(-similarities[i], kind="stable")[:3]
        }
    )
    result = []
    for a, b in pairs:
        r, t = names[a], names[b]
        pos = [q for q in ids if r in corpus.gold[q] and t not in corpus.gold[q]]
        neg = [q for q in ids if t in corpus.gold[q] and r not in corpus.gold[q]]
        if not pos or not neg:
            continue
        # Limiting both sides before matching bounds the influence of frequent labels.
        pos = sorted(pos, key=lambda q: key("topic", r, t, q))[:90]
        neg = sorted(neg, key=lambda q: key("topic", t, r, q))[:90]
        topics = qvec[pos] @ qvec[neg].T
        used = set()
        compared = set()
        for idx in np.argsort(-topics, axis=None, kind="stable"):
            i, j = np.unravel_index(idx, topics.shape)
            if i in used or j in compared:
                continue
            used.add(i)
            compared.add(j)
            result.append((pos[i], neg[j], a, b))
            if len(used) == min(36, len(pos), len(neg)):
                break
    assert result
    return torch.tensor(result)


def potential(padded, mask, docs, dirs):
    sent = padded[docs]
    values = 6 * torch.einsum("bld,bkd->blk", sent, dirs)
    return (
        values.masked_fill(~mask[docs, :, None], -torch.inf).logsumexp(1)
        - mask[docs].sum(1).float().log()[:, None]
    )


class Contrast:
    def __init__(self, corpus, weight):
        rows = [
            F.normalize(torch.from_numpy(x) * torch.tensor(weight), dim=1)
            for x in corpus.sent
        ]
        self.sent = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        self.mask = (
            torch.arange(self.sent.shape[1])[None]
            < torch.tensor(list(map(len, rows)))[:, None]
        )
        self.corpus = corpus

    def scores(self, rows, definitions, W):
        q, u, a, b = rows.T
        dirs = torch.stack((definitions[a], definitions[b]), dim=1)
        dirs = F.normalize(dirs + (dirs @ W), dim=2)
        sv = potential(self.sent, self.mask, q, dirs)
        uv = potential(self.sent, self.mask, u, dirs)
        return sv[:, 0], sv[:, 1], uv[:, 0], uv[:, 1]

    def learn(self, names, rows):
        # A positive label and a negative label contribute equally in both objectives.
        definitions = torch.tensor(np.stack([self.corpus.desc[r] for r in names]))
        matrix = torch.zeros((96, 96), requires_grad=True)
        opt = torch.optim.Adam((matrix,), lr=0.002)
        generator = torch.Generator().manual_seed(4811)
        for _ in range(6):
            for ix in torch.randperm(len(rows), generator=generator).split(64):
                a, b, c0, d = self.scores(rows[ix], definitions, matrix)
                g, h = a - b, d - c0
                reg = 0.15 * (definitions @ matrix).square().sum(1).mean()
                loss = 0.5 * (F.softplus(1 - g) + F.softplus(1 - h)).mean() + reg
                opt.zero_grad()
                loss.backward()
                opt.step()
        return matrix.detach().numpy()


def expand(rows):
    return [(q, r) for a, b, r, s in rows for q, r in ((a, r), (a, s), (b, r), (b, s))]


def train_passages(bert, fold, rows, texts):
    model = ArticleReader(bert).to(texts.device).eval()
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.bert.encoder.layer[-2:].parameters(), lr=2e-5),
            dict(params=model.head.parameters(), lr=0.001),
        ],
        weight_decay=0.01,
    )
    groups = Counter((r, s) for q, u, r, s in rows)
    weights = np.array([groups[r, s] ** -0.5 for q, u, r, s in rows])
    weights /= weights.sum()
    schedule = np.random.default_rng(413081 + fold).choice(
        len(rows), size=(128, 3), replace=True, p=weights
    )

    for ids in schedule:
        cells = expand([rows[i] for i in ids])
        raw, _, _ = model(texts, cells)
        a, b, k, d = raw.reshape(-1, 4).T
        y = raw.new_tensor([1, 0, 0, 1]).repeat(len(ids))
        major = (
            F.binary_cross_entropy_with_logits(raw, y)
            + 0.25 * (F.softplus(1 - a + k) + F.softplus(1 - d + b)).mean()
        )
        optimizer.zero_grad()
        major.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


def fit_article(bert, tok, device, shared, raw, fields, defs, recipe, benchmark):
    # The original Re-DocRED generic sentence projection was computed on CPU.
    view = corpus(
        raw,
        fields,
        defs,
        bert,
        "cpu" if benchmark == "refredo" else device,
        batch_size=32 if benchmark == "refredo" else 40,
    )
    view.gold = [{f["r"] for f in doc["labels"] if f["h"] != f["t"]} for doc in raw]
    np.savez(
        shared / "article-projection.npz",
        center=view.projection[0],
        basis=view.projection[1],
    )
    df = Counter()
    for doc in raw:
        df.update(text_view(doc)[1])
    (shared / "idf.json").write_text(
        json.dumps(
            {
                w: float(np.log1p((len(raw) - v + 0.5) / (v + 0.5)))
                for w, v in df.items()
            }
        )
    )
    groups = recipe["relation_folds"]
    qfold = np.array(
        [
            int.from_bytes(key("contrast-article", doc["sents"])[:4], "big") % 3
            for doc in raw
        ]
    )
    wanted = sorted({(q, r) for _, q, rs in recipe["train_article"] for r in rs})
    text = Passages(view, fields, defs, tok, device)
    semantic = {}
    scores = {}
    for i in range(4):
        names = [r for r in fields if i == 3 or groups[r] != i]
        docs = np.arange(len(raw)) if i == 3 else np.flatnonzero(qfold != i)
        rows = plan(view, names, docs)
        weight = fit_reader(view, names)
        semantic[f"w{i}"] = weight
        semantic[f"{i}within_article"] = Contrast(view, weight).learn(names, rows)
        examples = [(q, u, names[a], names[b]) for q, u, a, b in rows.tolist()]
        model = train_passages(bert, i, examples, text)
        if i < 3:
            selected = [v for v in wanted if groups[v[1]] == i]
            result = inference(model, text, selected)
            scores.update(result)
        else:
            save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in model.named_parameters()
                    if v.requires_grad
                },
                str(shared / "reader.safetensors"),
            )
    np.savez(shared / "semantic.npz", **semantic)
    np.savez(
        shared / "article-fit.npz",
        q=[q for q, r in wanted],
        r=[r for q, r in wanted],
        oof=[scores[k] for k in wanted],
        fields=fields,
        desc=np.stack([view.desc[r] for r in fields]),
        lengths=list(map(len, view.sent)),
        sent=np.concatenate(view.sent),
    )
