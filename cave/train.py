"""Train the episodic backbone and retain the best source-development checkpoint."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .backbone import CAVE
from .configuration import Ablation
from .data import batch, parse_document, parse_relations, schedule, source_docs, truth
from .predicates import network, pair_features, pair_projection
from .predict import macro


@torch.inference_mode()
def validate(net, docs, rows, catalog, device):
    net.eval()
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    for start in range(0, len(rows), 4):
        group = rows[start : start + 4]
        s, sm, sp, sl, q, qm, qp, _, fields = batch(group, docs)
        output = net(
            s.to(device),
            sm.to(device),
            sp,
            sl,
            q.to(device),
            qm.to(device),
            qp,
            None,
            fields,
            *catalog,
            2,
        )
        for ep, masks in zip(group, output, strict=True):
            for i, triples in zip(ep["query"], masks, strict=True):
                gold = {
                    (f["h"], f["t"], f["r"])
                    for f in docs[i]["labels"]
                    if f["h"] != f["t"] and f["r"] in ep["relations"]
                }
                pred = set(map(tuple, triples))
                for pos, items in enumerate((gold & pred, pred - gold, gold - pred)):
                    for _, _, r in items:
                        counts[r][pos] += 1
    return macro(counts)


def source_loss(probe, projection, queries, records, fields, seed, step, supervise):
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, 93]))
    terms = []
    device = projection.device
    with (
        torch.autocast(device_type=device.type, enabled=False),
        torch.random.fork_rng(devices=[device]),
    ):
        torch.cuda.manual_seed(20260000 + step)
        for query, record in zip(queries, records, strict=True):
            labels = truth(
                {"vertexSet": record["entity_positions"], "labels": record["labels"]}, fields
            )
            positive = labels.any(1)
            foreground = np.flatnonzero(positive)
            background = np.flatnonzero(~positive)
            size = min(len(background), 3 * max(1, len(foreground)))
            sampled = rng.choice(background, size=size, replace=False)
            indices = np.r_[foreground, sampled]
            pairs = query.pairs[indices]
            if not supervise:
                pairs = pairs.detach()
            scores = probe(pair_features(pairs, projection))
            target = torch.from_numpy(labels[indices]).to(scores)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, target, reduction="sum")
            terms.append(loss / len(indices))
    return torch.stack(terms).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--benchmark", choices=["fredo", "refredo"], required=True)
    p.add_argument("--domain", choices=["indomain"], default="indomain")
    p.add_argument("--shots", type=int, choices=(3,), default=3)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sampling-seed", type=int)
    p.add_argument("--bert", default="bert-base-cased")
    p.add_argument("--source-weight", type=float, default=0.1)
    Ablation.arguments(p)
    args = p.parse_args()
    supervise = Ablation.from_args(args).source_supervision
    if not math.isfinite(args.source_weight) or args.source_weight <= 0:
        p.error("--source-weight must be finite and positive")
    folder = args.run
    folder.mkdir(exist_ok=True, parents=True)
    seed = args.seed
    sampler = seed if args.sampling_seed is None else args.sampling_seed
    meta = dict(
        benchmark=args.benchmark,
        domain=args.domain,
        shots=args.shots,
        seed=seed,
        sampling_seed=sampler,
        source_supervision=supervise,
        source_weight=args.source_weight,
    )
    with (folder / "task.json").open("x") as file:
        json.dump(meta, file, indent=2)
    tok = AutoTokenizer.from_pretrained(args.bert)
    device = torch.device("cuda")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    docs, panels, catalogs = {}, {}, {}
    for split in ("train", "dev"):
        training = split == "train"
        raw = source_docs(args.data, args.benchmark, split)
        if training:
            source_fields = sorted({f["r"] for doc in raw for f in doc["labels"] if f["h"] != f["t"]})
        docs[split] = [parse_document(d, tok) for d in raw]
        panels[split] = schedule(
            raw,
            args.shots,
            50000 if training else 500,
            sampler if training else 42,
            training,
        )
        fields = sorted({f["r"] for doc in raw for f in doc["labels"]})
        ids, mask, labels = parse_relations(
            args.data / "meta/rel_info_with_descriptions.json", tok, fields
        )
        catalogs[split] = (ids.to(device), mask.to(device), labels)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = CAVE(args.bert, tok, args.domain).to(device)
    base = [
        p for n, p in net.named_parameters() if not n.startswith("background_contrast.")
    ]
    with torch.random.fork_rng(devices=[]):
        probe = network(len(source_fields)).to(device)
    projection = pair_projection().to(device)
    opt = torch.optim.AdamW(
        [
            {"params": base, "lr": 1e-5},
            {"params": [*net.background_contrast.parameters(), *probe.parameters()], "lr": 3e-4},
        ],
        eps=1e-6,
        weight_decay=0.0,
        fused=True,
    )
    lr = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(s / 500, (7500 - s) / 7000)
    )
    best = -1.0
    for step in range(7500):
        net.train()
        items = panels["train"][step * 4 : step * 4 + 4]
        s, sm, sp, sl, q, qm, qp, ql, fields = batch(items, docs["train"])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            queries, loss = net(
                s.to(device),
                sm.to(device),
                sp,
                sl,
                q.to(device),
                qm.to(device),
                qp,
                ql,
                fields,
                *catalogs["train"],
                1,
                return_queries=True,
            )
        records = (docs["train"][q] for item in items for q in item["query"])
        auxiliary = source_loss(
            probe, projection, queries, records, source_fields, seed, step, supervise
        )
        loss = loss + args.source_weight * auxiliary
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if (step + 1) % 500 == 0:
            score = validate(net, docs["dev"], panels["dev"], catalogs["dev"], device)
            print(step + 1, score, flush=True)
            if score > best:
                best = score
                tmp = folder / "model.pending"
                torch.save(net.state_dict(), tmp)
                tmp.replace(folder / "model.pt")
                (folder / "best.json").write_text(
                    json.dumps(dict(step=step + 1, dev_macro_f1=best))
                )


if __name__ == "__main__":
    main()
