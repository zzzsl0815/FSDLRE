"""Decode the published FREDo/ReFREDo episodes and compute relation-macro F1."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .article import ArticleEvidence
from .backbone import CAVE
from .configuration import ThreeDoc, checksum, calibration_location, verify
from .data import parse_relations, truth
from .decode import EpisodeReader, Margins, improve
from .multisupport import Recovery, offsets, path_reader
from .predicates import (
    Dictionary,
    PredicateScores,
    RoleThreshold,
    embed,
    extract,
    normalize,
)
from .structure import Decoder


def read(path):
    return json.loads(Path(path).read_bytes())


def episode(raw, support, query, relations):
    s, q, rs = tuple(support), query, tuple(relations)
    if (
        len(s) not in (1, 3)
        or len(set(s)) != len(s)
        or q in s
        or not rs
        or len(set(rs)) != len(rs)
    ):
        raise ValueError("Invalid support, query or visible relations")
    labels = [{f["r"] for f in raw[d]["labels"] if f["h"] != f["t"]} for d in s]
    shown = tuple(tuple(r for r in rs if r in seen) for seen in labels)
    if not all(shown) or set(rs) != set().union(*shown):
        raise ValueError("Every support and every relation must have a demonstration")
    return s, q, rs, shown


def macro(counts):
    if not counts:
        return 0.0
    total = np.array(list(counts.values()), dtype=np.float64)
    tp, fp, fn = total[total[:, 0] + total[:, 2] > 0].T
    return float(np.mean(200 * tp / (2 * tp + fp + fn))) if len(tp) else 0.0


class Extractor(EpisodeReader):
    @torch.inference_mode()
    def __init__(
        self,
        net,
        tok,
        bert,
        raw,
        defs,
        catalog,
        fields,
        run,
        shared,
        k,
        types=False,
        calibrating=False,
        config=None,
    ):
        if k == 3 and not calibrating:
            config = config or ThreeDoc()
            task = read(run / "task.json")
            if task["shots"] != k:
                raise ValueError("Checkpoint support size differs from requested task")
            self.identity, calibration = calibration_location(
                run, task, checksum(run / "model.pt"), config
            )
            run = calibration.parent
            verify(calibration, self.identity, run)
            config.apply(net)
        self.raw = raw
        self.lookup = {r: i for i, r in enumerate(fields)}
        self.shots = k
        public = [{key: d[key] for key in ("sents", "vertexSet")} for d in raw]
        self.dec = Decoder(raw, read(shared / "shape-prior.json")["log_ratio"])
        self.margins = Margins(net, tok, raw, catalog, fields)
        device = next(net.parameters()).device
        pairs = [p.astype(np.float16) for p in extract(net, tok, public)]
        detector = PredicateScores(raw, pairs, run, device)
        self.type_rule = RoleThreshold(raw) if types else None
        embeddings = embed(catalog, fields, tok, bert)
        with np.load(shared / "source-definitions.npz") as store:
            source_fields = store["fields"].tolist()
            source = store["defs"]
        if detector.names != source_fields:
            raise ValueError("Source predicate order mismatch")
        center = source.mean(0)
        neighbors = np.argsort(
            -(normalize(embeddings - center) @ normalize(source - center).T),
            axis=1,
            kind="stable",
        )[:, :5]
        self.dic = Dictionary(detector, raw, neighbors, fields)
        if calibrating:
            return
        if k == 3:
            with np.load(calibration / "calibration.npz") as bank:
                shifts = offsets(
                    bank["fields"].tolist(),
                    bank["bank"],
                    bank["curves"],
                    fields,
                    embeddings,
                    config.k_cal,
                )
            with np.load(run / "source-edge.npz") as bank:
                paths = path_reader(raw, pairs, bank, device)
            self.recovery = Recovery(
                raw,
                pairs,
                paths,
                shifts,
                read(calibration / "continuation-head.json")["heads"]["anchor"],
            )
            self.single = lru_cache(maxsize=512)(self._single)
        else:
            self.boundary = read(run / "boundary.json")["parameters"]
            self.article = ArticleEvidence(raw, fields, defs, tok, bert, device, shared)
            self.article_rule = read(run / "article-rule.json")

    def _single(self, d, q, rs):
        margin = self.margins.read(((d,), q, rs, (rs,)))
        return self.recovery.single(self.dec, (d,), q, rs, margin)

    def single_base(self, row, measurement=None):
        base = improve(self, row, self.boundary, measurement)[1]
        s, q, rs, shown = row
        return self.dic.decode(base, q, rs, s, shown, active_only=True)

    @torch.inference_mode()
    def predict(self, row):
        s, q, rs, shown = row
        if len(s) != self.shots:
            raise ValueError("Episode support size differs from trained task")
        if len(s) == 1:
            measurement = self.margins.read(row, True)
            z = measurement[0]
            out = self.article.apply(
                row, self.single_base(row, measurement), z, self.dic, self.article_rule
            )
        else:
            z = self.margins.read(row)
            votes = (self.single(d, q, rr) for d, rr in zip(s, shown, strict=True))
            joint = self.recovery.decision(self.dec, s, q, rs, shown, z, votes)
            out = self.dic.decode(joint, q, rs, s, shown)
        if self.type_rule is not None:
            out = self.type_rule.apply(row, out, z)
        return out


def load_model(run, bert, device):
    meta = read(run / "task.json")
    tok = AutoTokenizer.from_pretrained(bert)
    net = CAVE(bert, tok, meta["domain"]).to(device)
    net.load_state_dict(
        torch.load(run / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    )
    return net.eval(), tok, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "shared"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--bert", default="bert-base-cased")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, help="Write decoded triples as JSON lines")
    p.add_argument("--metrics", type=Path, help="Save official relation counts and run identity")
    ThreeDoc.arguments(p)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    net, tok, meta = load_model(args.run, args.bert, args.device)
    b, d, k = meta["benchmark"], meta["domain"], meta["shots"]
    config = ThreeDoc.from_args(args, k)
    if read(args.shared / "benchmark.json")["benchmark"] != b:
        raise ValueError(
            "Shared assets and trained task belong to different benchmarks"
        )
    corpus = (
        "scierc"
        if d == "crossdomain"
        else {"fredo": "docred", "refredo": "redocred"}[b]
    )
    defs = (
        args.data
        / "meta"
        / (
            "scierc_rel_info_with_descriptions.json"
            if d == "crossdomain"
            else "rel_info_with_descriptions.json"
        )
    )
    raw = read(args.data / "dataset" / f"test_{corpus}.json")
    panel_path = args.data / "dataset" / f"test_{corpus}_{k}_doc_indices.json"
    panel = read(panel_path)
    fields = sorted({r for ep in panel for r in ep["labeled_relations"]})
    model = Extractor(
        net,
        tok,
        args.bert,
        raw,
        read(defs),
        parse_relations(defs, tok),
        fields,
        args.run,
        args.shared,
        k,
        b == "fredo" and d == "indomain",
        config=config,
    )
    counts = {r: np.zeros(3, dtype=np.int64) for r in fields}
    from contextlib import nullcontext

    output = args.output.open("x") if args.output else nullcontext()
    n = 0
    with output as file:
        for i, ep in enumerate(panel):
            for q in ep["query"]:
                row = episode(raw, ep["support"], q, ep["labeled_relations"])
                mask = model.predict(row)
                rs = row[2]
                y = truth(raw[q], rs)
                for j, r in enumerate(rs):
                    counts[r] += [
                        np.sum(mask[:, j] & y[:, j]),
                        np.sum(mask[:, j] & ~y[:, j]),
                        np.sum(~mask[:, j] & y[:, j]),
                    ]
                if file:
                    entities = len(raw[q]["vertexSet"])
                    triples = []
                    for e, j in zip(*np.where(mask)):
                        h, t = divmod(int(e), entities - 1)
                        triples.append([h, rs[j], t + int(t >= h)])
                    file.write(
                        json.dumps(dict(episode=i, query=q, triples=triples)) + "\n"
                    )
                n += 1
    identity = model.identity if k == 3 else {**meta, "checkpoint": checksum(args.run / "model.pt")}
    metrics = dict(
        **identity,
        panel_sha256=checksum(panel_path),
        queries=n,
        macro_f1=macro(counts),
        per_relation={r: v.tolist() for r, v in counts.items()},
    )
    if args.metrics:
        with args.metrics.open("x") as file:
            json.dump(metrics, file, indent=2)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
