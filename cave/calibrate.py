"""Fit the predicate scores, path projection and relation thresholds on source data."""

import argparse
import fcntl
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .configuration import Matching, calibration_location, checksum, receipt, verify
from .data import document_id, parse_relations, source_docs, truth
from .decode import Margins
from .fit_predicates import fit_predicates
from .multisupport import GRID
from .predicates import embed
from .predict import episode, load_model, read
from .structure import top_two


def calibration_curves(margins, documents, fields, panels):
    columns = {field: i for i, field in enumerate(fields)}
    counts = np.zeros((2, len(GRID), len(fields), 3), dtype=np.int64)
    for panel in panels:
        for policy, name in enumerate(("natural", "uniform")):
            for support, query, relations in panel[name]:
                scores = margins.read(episode(documents, support, query, relations))
                eligible = top_two(scores)
                gold = truth(documents[query], relations)
                indices = [columns[r] for r in relations]
                for j, threshold in enumerate(GRID):
                    selected = eligible & (scores > threshold)
                    counts[policy, j, indices] += np.stack(
                        ((selected & gold).sum(0), (selected & ~gold).sum(0),
                         (~selected & gold).sum(0)), axis=1
                    )
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    present = (tp + fn).max(1) > 0
    denominator = 2 * tp + fp + fn
    f1 = np.divide(200.0 * tp, denominator, out=np.zeros_like(tp, float), where=denominator > 0)
    gain = f1 - f1[:, [len(GRID) // 2], :]
    curves = (gain * present[:, None, :]).sum(0) / present.sum(0).clip(1)
    keep = present.any(0)
    return np.asarray(fields)[keep].tolist(), curves[:, keep].T


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--assets-dir", type=Path, help="Calibration directory (default: RUN)")
    p.add_argument("--shared", type=Path, help="Shared source assets (default: ASSETS_DIR/shared)")
    p.add_argument("--bert", default="bert-base-cased")
    Matching.arguments(p)
    args = p.parse_args()
    assets_dir = args.assets_dir or args.run
    shared = args.shared or assets_dir / "shared"
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    net, tok, meta = load_model(args.run, args.bert, "cuda")
    net.requires_grad_(False)
    b = meta["benchmark"]
    config = Matching.from_args(args)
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
    cat, dev_cat = [parse_relations(file, tok, rr) for rr in (fields, dev_fields)]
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
    config.apply(net)
    identity, folder = calibration_location(assets_dir, meta, checksum(args.run / "model.pt"), config)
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
        with torch.inference_mode(), tempfile.TemporaryDirectory(dir=assets) as tmp:
            margins = Margins(net, tok, dev, dev_cat, dev_fields)
            names, curves = calibration_curves(margins, dev, dev_fields, recipe["three"])
            stage = Path(tmp) / "calibration"
            stage.mkdir()
            vectors = embed(dev_cat, names, tok, args.bert)
            np.savez(stage / "calibration.npz", fields=names, bank=vectors, curves=curves)
            write(stage / "manifest.json", receipt(stage, identity, assets))
            stage.rename(folder)


if __name__ == "__main__":
    main()
