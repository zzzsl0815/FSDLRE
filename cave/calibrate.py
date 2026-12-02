"""Fit CAVE decoding parameters on source documents and frozen source episodes."""

import argparse
import fcntl
import gzip
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .article import ArticleEvidence
from .data import document_id, parse_relations, schedule, source_docs, truth
from .configuration import ThreeDoc, checksum, calibration_location, receipt, verify
from .decode import Margins, boundary_scores, per_edge_order
from .fit_article import fit_article
from .fit_predicates import fit_predicates
from .multisupport import GRID, Recovery, logits, offsets, path_reader
from .predicates import Dictionary, PredicateScores, embed, extract, normalize
from .predict import Extractor, episode, load_model, read


def standardized(x, w):
    mu = w @ x
    scale = np.sqrt(w @ ((x - mu) ** 2)).clip(0.01, None)
    return mu, scale, (x - mu) / scale


def logistic(x, y, w):
    design = np.column_stack((x, np.ones(len(x))))
    penalty = np.r_[np.full(x.shape[1], 0.02), 0.0]
    beta = np.zeros(design.shape[1])

    def objective(par):
        z = design @ par
        return w @ (np.logaddexp(0, z) - y * z) + 0.5 * (penalty @ par**2)

    for _ in range(80):
        z = design @ beta
        prob = np.exp(-np.logaddexp(0.0, -z))
        grad = design.T @ (w * (prob - y)) + penalty * beta
        if np.max(np.abs(grad)) < 1.0e-8:
            break
        curvature = (design.T * (w * prob * (1 - prob))) @ design + np.diag(
            penalty + 1.0e-10
        )
        change = np.linalg.solve(curvature, grad)
        step = 1.0
        while step > 1.0e-6 and objective(beta - step * change) > objective(beta):
            step *= 0.5
        beta -= step * change
    assert np.isfinite(beta).all() and np.max(np.abs(grad)) < 1.0e-6
    return beta


def utility(packs):
    allr = sorted({r for _, rows, _, _ in packs for _, _, rs, _ in rows for r in rs})
    rid = {r: j for j, r in enumerate(allr)}
    c = np.zeros((2, len(GRID), len(allr), 3), int)
    for raw, rows, zs, pol in packs:
        for (s, q, rs, _), z, policy in zip(rows, zs, pol, strict=True):
            y = truth(raw[q], rs)
            elig = (
                np.argsort(np.argsort(-z, axis=1, kind="stable"), axis=1, kind="stable")
                < 2
            )
            for j, delta in enumerate(GRID):
                p = (z > delta) & elig
                c[int(policy == "uniform"), j, [rid[r] for r in rs]] += np.stack(
                    ((p & (y > 0)).sum(0), (p & (y == 0)).sum(0), (~p * y).sum(0)),
                    axis=1,
                )
    tp, fp, fn = np.moveaxis(c, 3, 0)
    g = (tp + fn).max(1) > 0
    f1 = np.divide(
        200.0 * tp,
        2 * tp + fp + fn,
        out=np.zeros_like(tp, float),
        where=(2 * tp + fp + fn) > 0,
    )
    v = ((f1 - f1[:, [len(GRID) // 2], :]) * g[:, None, :]).sum(0) / g.sum(0).clip(1)
    keep = g.any(0)
    return list(np.array(allr)[keep]), v[:, keep].T


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def coefficients(x, y, rel, exponent):
    w = np.bincount(rel)[rel].astype(float) ** -exponent
    w /= w.sum()
    mu, sd, z = standardized(np.asarray(x, dtype=float), w)
    beta = logistic(z, np.asarray(y, dtype=float), w)
    return dict(mu=mu.tolist(), sd=sd.tolist(), beta=beta.tolist())


def counts(mask, y):
    return np.stack(((mask & y).sum(0), (mask & ~y).sum(0), (~mask & y).sum(0)), axis=1)


def best_threshold(base, y, rel, scores, grid):
    values = []
    for cut in grid:
        selected = scores >= cut
        total = base.copy()
        np.add.at(
            total,
            rel[selected],
            np.stack((y[selected], 1 - y[selected], -y[selected]), axis=1),
        )
        tp, fp, fn = total[total[:, 0] + total[:, 2] > 0].T
        values.append(np.mean(200.0 * tp / (2 * tp + fp + fn)))
    return float(grid[int(np.argmax(values))])


def fold(doc):
    text = " ".join(w.casefold() for s in doc["sents"] for w in s)
    return hashlib.sha256(("in1-nota-dev-v1/" + text).encode()).digest()[0] % 4


@torch.inference_mode()
def fit_boundary(reader, rows, fields):
    parts = []
    base = np.zeros((len(fields), 3), int)
    for i, row in enumerate(rows):
        _, q, rs, _ = row
        mask, e, j, x = reader.candidates(row)
        gold = truth(reader.raw[q], rs)
        idx = np.array([reader.lookup[r] for r in rs])
        group = fold(reader.raw[q])
        if group == 2:
            base[idx] += counts(mask, gold)
        if len(e):
            parts.append(
                (
                    x,
                    gold[e, j].astype(int),
                    idx[j],
                    e,
                    2 - mask.sum(1)[e],
                    np.full(len(e), i),
                    np.full(len(e), group),
                )
            )
    x, y, rel, edge, cap, ii, groups = map(np.concatenate, zip(*parts, strict=True))
    take = groups < 2
    params = coefficients(x[take], y[take], rel[take], 1.0)
    scores = boundary_scores(x, params)
    at = per_edge_order(dict(row=ii, edge=edge, field=rel, capacity=cap), scores)
    at = at[groups[at] == 2]
    grid = np.r_[np.inf, np.arange(2.0, -6.01, -0.25)]
    cut = best_threshold(base, y[at], rel[at], scores[at], grid)
    params["verifier"] = None if np.isinf(cut) else cut
    return params


@torch.inference_mode()
def fit_three(reader, net, tok, bert, raw, catalog, recipe, folder, fields, neighbors=5, assets=None):
    packs = []
    for panel in recipe["three"]:
        rows = []
        policies = []
        for policy in ("natural", "uniform"):
            for s, q, rs in panel[policy]:
                rows.append(episode(raw, s, q, rs))
                policies.append(policy)
        packs.append((raw, rows, [reader.margins.read(row) for row in rows], policies))

    def bank(parts):
        rr, curves = utility(parts)
        return rr, embed(catalog, rr, tok, bert), curves

    rr, emb, curves = bank(packs)
    np.savez(folder / "calibration.npz", fields=rr, bank=emb, curves=curves)
    rr, emb, curves = bank(packs[:1])
    _, rows, margins, _ = packs[0]
    visible = sorted({r for row in rows for r in row[2]})
    shifts = offsets(rr, emb, curves, visible, embed(catalog, visible, tok, bert), neighbors)
    pairs = [x.astype(np.float16) for x in extract(net, tok, raw)]
    with np.load((assets or folder) / "source-edge.npz") as proj:
        paths = path_reader(raw, pairs, proj, next(net.parameters()).device)
    rec = Recovery(raw, pairs, paths, shifts, None)
    data = []
    base = np.zeros((len(fields), 3), int)
    for row, z in zip(rows, margins, strict=True):
        s, q, rs, shown = row
        mask, offers = rec.candidates(reader.dec, s, q, rs, shown, z)
        yy = truth(raw[q], rs)
        indices = [reader.lookup[r] for r in rs]
        base[indices] += counts(mask, yy)
        for j, ix, x in offers:
            data.append(
                (
                    x,
                    yy[ix, j].astype(int),
                    np.full(len(ix), indices[j]),
                    np.full(len(ix), q),
                )
            )
    x, y, rel, docs = map(np.concatenate, zip(*data, strict=True))

    def train(mask):
        p = coefficients(x[mask], y[mask], rel[mask], 0.5)
        return np.r_[p["mu"], p["sd"], p["beta"]]

    scores = np.empty(len(y))
    for group in np.array_split(
        np.random.default_rng(42).permutation(np.unique(docs)), 4
    ):
        keep = np.isin(docs, group)
        scores[keep] = logits(x[keep], train(~keep))
    cut = best_threshold(
        base,
        y,
        rel,
        scores,
        np.r_[1e6, np.quantile(scores, np.linspace(0.95, 0.05, 19)), -1e6],
    )
    write(
        folder / "continuation-head.json",
        dict(
            heads=dict(
                anchor=dict(cut=cut, param=train(np.ones(len(y), bool)).tolist())
            )
        ),
    )


def article_rows(raw, original, recipe):
    if "dev_article" in recipe:
        return [episode(raw, s, q, rs) for s, q, rs in recipe["dev_article"]]
    seen = {(s, q) for s, q, _, _ in original}
    rows = []
    for e in schedule(raw, 1, 1400, 231123, False):
        for q in e["query"]:
            row = episode(raw, e["support"], q, e["relations"])
            if (row[0], q) not in seen and fold(raw[q]) == 2:
                rows.append(row)
                seen.add((row[0], q))
    return rows


@torch.inference_mode()
def fit_article_rule(
    net,
    tok,
    bert,
    raw,
    fields,
    defs,
    catalog,
    shared,
    folder,
    recipe,
    dev,
    dev_fields,
    reader,
    dev_rows,
):
    device = next(net.parameters()).device
    with np.load(shared / "article-fit.npz") as a:
        if fields != a["fields"].tolist():
            raise ValueError("Shared article vocabulary mismatch")
        view = SimpleNamespace(
            raw=raw,
            sent=np.split(a["sent"], np.cumsum(a["lengths"])[:-1]),
            desc=dict(zip(fields, a["desc"], strict=True)),
        )
        scores = dict(
            zip(zip(a["q"], a["r"].tolist(), strict=True), a["oof"], strict=True)
        )
    idf = read(shared / "idf.json")
    ctx = []
    with np.load(shared / "semantic.npz") as a:
        for i in range(3):
            ctx.append(
                ArticleEvidence.from_source_fold(
                    raw, defs, idf, view, a[f"w{i}"], a[f"{i}within_article"], scores
                )
            )
    plan = recipe["train_article"]
    ids = sorted({i for s, q, _ in plan for i in (s, q)})
    subset = [raw[i] for i in ids]
    detector = PredicateScores(
        subset,
        (x.astype(np.float16) for x in extract(net, tok, subset)),
        folder,
        device,
    )
    detector.val = dict(zip(ids, detector.val, strict=True))
    with np.load(shared / "source-definitions.npz") as bank:
        keys = bank["defs"]
        keys = normalize(keys - keys.mean(0))
    sim = keys @ keys.T
    np.fill_diagonal(sim, -np.inf)
    dic = Dictionary(
        detector, raw, np.argsort(-sim, axis=1, kind="stable")[:, :5], fields
    )
    # Encode only the participants in each block of source episodes.
    examples = []
    y = []
    rr = []
    for start in range(0, len(plan), 12):
        block = plan[start : start + 12]
        ids = sorted({i for s, q, _ in block for i in (s, q)})
        pos = {i: j for j, i in enumerate(ids)}
        batch = [raw[i] for i in ids]
        margin = Margins(
            net, tok, batch, catalog, sorted({r for _, _, rs in block for r in rs})
        )
        for s, q, rs in block:
            z = margin.read(episode(batch, [pos[s]], pos[q], rs))
            target = truth(raw[q], rs).any(0)
            for j, r in enumerate(rs):
                if z[:, j].max() > 0:
                    continue
                feature = ctx[recipe["relation_folds"][r]].features(
                    s, q, r, j, z, np.full(len(z), 2), dic
                )
                if feature is not None:
                    examples.append(feature[1])
                    y.append(target[j])
                    rr.append(fields.index(r))
        margin.support.cache_clear()
        margin.document.cache_clear()
        del margin
    params = coefficients(np.array(examples), y, np.array(rr), 0.5)
    ctx = ArticleEvidence(dev, dev_fields, defs, tok, bert, device, shared)
    prob = []
    singletons = []
    for row in dev_rows:
        (s,), q, rs, _ = row
        measurement = reader.margins.read(row, True)
        z = measurement[0]
        old = reader.single_base(row, measurement)
        room = 2 - old.sum(1)
        singletons.extend(
            ctx.article[q, rs[j]] for j in np.flatnonzero(old.sum(0) == 1)
        )
        for j in np.flatnonzero(~old.any(0) & (z.max(0) <= 0)):
            val = ctx.features(s, q, rs[j], j, z, room, reader.dic)
            if val is not None:
                prob.append(
                    np.exp(-np.logaddexp(0.0, -boundary_scores(val[1], params)))
                )
    write(
        folder / "article-rule.json",
        dict(
            parameters=params,
            add=float(np.quantile(prob, 0.975)),
            veto=float(np.quantile(singletons, 0.1)),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "shared"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--bert", default="bert-base-cased")
    ThreeDoc.arguments(p)
    args = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    net, tok, meta = load_model(args.run, args.bert, "cuda")
    net.requires_grad_(False)
    b, k = meta["benchmark"], meta["shots"]
    config = ThreeDoc.from_args(args, k)
    recipe = json.loads(
        gzip.decompress(
            (Path(__file__).parent / "recipes" / (b + ".json.gz")).read_bytes()
        )
    )
    raw, dev = [source_docs(args.data, b, split) for split in ("train", "dev")]
    for split, docs in [("train", raw), ("dev", dev)]:
        digest = hashlib.sha256("\n".join(map(document_id, docs)).encode()).hexdigest()
        if digest != recipe[split + "_digest"]:
            raise ValueError("Unexpected source documents for " + split)
    fields, dev_fields = [
        sorted({f["r"] for d in docs for f in d["labels"] if f["h"] != f["t"]})
        for docs in (raw, dev)
    ]
    file = args.data / "meta/rel_info_with_descriptions.json"
    defs = read(file)
    cat, dev_cat = [parse_relations(file, tok, rr) for rr in (fields, dev_fields)]
    shared = args.shared
    shared.mkdir(exist_ok=True, parents=True)
    with (shared / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity = dict(benchmark=b, bert=str(args.bert), source=recipe["train_digest"])
        if (shared / "benchmark.json").exists() and read(
            shared / "benchmark.json"
        ) != identity:
            raise ValueError("Shared directory belongs to another benchmark or encoder")
        write(shared / "benchmark.json", identity)
        write(shared / "shape-prior.json", dict(log_ratio=recipe["shape_prior"]))
        if not (shared / "source-definitions.npz").exists():
            np.savez(
                shared / "source-definitions.npz",
                fields=fields,
                defs=embed(cat, fields, tok, args.bert),
            )
        if k == 1 and not (shared / "article-ready.json").exists():
            fit_article(args.bert, tok, "cuda", shared, raw, fields, defs, recipe, b)
            write(shared / "article-ready.json", identity)
    assets = args.run
    if k == 3:
        config.apply(net)
        identity, folder = calibration_location(args.run, meta, checksum(args.run / "model.pt"), config)
        assets = folder.parent
        assets.mkdir(parents=True, exist_ok=True)
        with (assets / "fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if folder.exists():
                verify(folder, identity, assets)
                return
            if not (assets / "predicates-ready.json").exists():
                fit_predicates(net, tok, raw, fields, assets, meta["seed"])
                write(assets / "predicates-ready.json", {"checkpoint": identity["checkpoint"]})
    else:
        fit_predicates(net, tok, raw, fields, assets, meta["seed"])
    reader = Extractor(
        net,
        tok,
        args.bert,
        dev,
        defs,
        dev_cat,
        dev_fields,
        assets,
        shared,
        k,
        calibrating=True,
    )
    if k == 3:
        with (assets / "fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if folder.exists():
                verify(folder, identity, assets)
                return
            with tempfile.TemporaryDirectory(dir=assets) as tmp:
                stage = Path(tmp) / "calibration"
                stage.mkdir()
                fit_three(reader, net, tok, args.bert, dev, dev_cat, recipe, stage,
                          dev_fields, config.k_cal, assets)
                write(stage / "manifest.json", receipt(stage, identity, assets))
                stage.rename(folder)
    else:
        rows = [
            episode(dev, e["support"], q, e["relations"])
            for e in schedule(dev, 1, 500, 42, False)
            for q in e["query"]
        ]
        reader.boundary = fit_boundary(reader, rows, dev_fields)
        write(args.run / "boundary.json", dict(parameters=reader.boundary))
        fit_article_rule(
            net,
            tok,
            args.bert,
            raw,
            fields,
            defs,
            cat,
            shared,
            args.run,
            recipe,
            dev,
            dev_fields,
            reader,
            article_rows(dev, rows, recipe),
        )


if __name__ == "__main__":
    main()
