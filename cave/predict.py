"""Evaluate a shared source-trained checkpoint on an official one- or three-document index."""

import argparse
import json
import math
from contextlib import nullcontext
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .backbone import CAVE
from .configuration import Ablation, Matching, calibration_location, checksum, verify
from .data import parse_relations, truth
from .decode import Margins
from .multisupport import offsets, path_reader
from .predicates import Dictionary, PredicateScores, embed, extract, normalize
from .structure import Decoder, top_two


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


class Extractor:
    @torch.inference_mode()
    def __init__(self, net, tok, bert, raw, catalog, fields, bank, shared,
                 matching, ablation, path_weight, precision):
        matching.apply(net)
        self.margins = Margins(net, tok, raw, catalog, fields)
        self.cutoffs = dict.fromkeys(fields, 0.0)
        if ablation.source_threshold or ablation.predicate:
            descriptions = embed(catalog, fields, tok, bert)
        if ablation.source_threshold:
            with np.load(bank / "calibration.npz") as data:
                self.cutoffs = offsets(data["fields"].tolist(), data["bank"], data["curves"],
                                       fields, descriptions, matching.k_cal)
        self.path_weight = path_weight
        self.paths = self.structure = self.dictionary = None
        if ablation.document_structure or ablation.predicate:
            pairs = [x.astype(np.float16) for x in extract(net, tok, raw)]
            device = next(net.parameters()).device
            if ablation.document_structure:
                with np.load(bank.parent / "source-edge.npz") as projection:
                    self.paths = path_reader(raw, pairs, projection, device)
                prior = read(shared / "shape-prior.json")["log_ratio"]
                self.structure = Decoder(raw, prior)
            if ablation.predicate:
                detector = PredicateScores(raw, pairs, bank.parent, device)
                with np.load(shared / "source-definitions.npz") as source:
                    if source["fields"].tolist() != detector.names:
                        raise ValueError("Source predicate order mismatch")
                    vectors = source["defs"]
                center = vectors.mean(0)
                similarity = normalize(descriptions - center) @ normalize(vectors - center).T
                neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :5]
                self.dictionary = Dictionary(detector, raw, neighbors, fields, precision)

    @torch.inference_mode()
    def predict(self, row):
        support, query, relations, shown = row
        if query in support:
            raise ValueError("Query document also used as support")
        native = self.margins.read(row)
        score = native - np.array([self.cutoffs[r] for r in relations])
        if self.paths is not None:
            score += self.path_weight * self.paths.score(*row)
        output = (score > 0) & top_two(native)
        if self.structure is not None:
            output = self.structure.apply(*row, output, score)
        if self.dictionary is not None:
            output = self.dictionary.decode(output, query, relations, support, shown)
        return output


def load_model(run, bert, device):
    meta = read(run / "task.json")
    if (meta["domain"], meta["shots"]) != ("indomain", 3):
        raise ValueError("Expected a shared three-document source checkpoint")
    tok = AutoTokenizer.from_pretrained(bert)
    net = CAVE(bert, tok).to(device)
    net.load_state_dict(
        torch.load(run / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    )
    return net.eval(), tok, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--assets-dir", type=Path, help="Calibration directory (default: RUN)")
    p.add_argument("--shared", type=Path, help="Shared source assets (default: ASSETS_DIR/shared)")
    p.add_argument("--bert", default="bert-base-cased")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, help="Write decoded triples as JSON lines")
    p.add_argument("--metrics", type=Path, help="Save official relation counts and run identity")
    p.add_argument("--shots", type=int, choices=(1, 3), default=3)
    p.add_argument("--domain", choices=("indomain", "crossdomain"), default="indomain")
    p.add_argument("--path-weight", type=float, help="P (ReFREDo 0.5, FREDo 1.125)")
    p.add_argument("--precision", type=Fraction, default=Fraction(2, 3), help="B, e.g. 2/3")
    Matching.arguments(p)
    Ablation.arguments(p)
    args = p.parse_args()
    assets_dir = args.assets_dir or args.run
    shared = args.shared or assets_dir / "shared"
    torch.set_float32_matmul_precision("highest")
    net, tok, meta = load_model(args.run, args.bert, args.device)
    b, d, k = meta["benchmark"], args.domain, args.shots
    config = Matching.from_args(args)
    ablation = Ablation.from_args(args)
    supervised = meta.get("source_supervision")
    if supervised is None:
        training = args.run / "training.json"
        if training.exists():
            supervised = {"T": True, "C": False}.get(read(training).get("choice"))
    if supervised != ablation.source_supervision:
        raise ValueError("Choose the checkpoint trained with the requested source supervision")
    weight = args.path_weight if args.path_weight is not None else {"fredo": 1.125, "refredo": 0.5}[b]
    if not math.isfinite(weight) or weight < 0 or not 0 <= args.precision <= 1:
        p.error("P must be finite and nonnegative and B must be between 0 and 1")
    identity, bank = calibration_location(assets_dir, meta, checksum(args.run / "model.pt"), config)
    verify(bank, identity, bank.parent, ablation)
    if (ablation.document_structure or ablation.predicate) and read(shared / "benchmark.json")["benchmark"] != b:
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
    model = Extractor(net, tok, args.bert, raw, parse_relations(defs, tok, fields), fields,
                      bank, shared, config, ablation, weight, args.precision)
    counts = {r: np.zeros(3, dtype=np.int64) for r in fields}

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
    metrics = dict(
        checkpoint=identity["checkpoint"], benchmark=b, domain=d, shots=k, seed=meta["seed"],
        matching=asdict(config), ablation=asdict(ablation),
        path_weight=weight, precision=str(args.precision),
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
