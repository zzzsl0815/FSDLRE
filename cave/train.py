"""Train the episodic backbone and retain the best source-development checkpoint."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .backbone import CAVE
from .data import batch, parse_document, parse_relations, schedule, source_docs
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--benchmark", choices=["fredo", "refredo"], required=True)
    p.add_argument("--domain", choices=["indomain", "crossdomain"], required=True)
    p.add_argument("--shots", type=int, choices=(1, 3), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sampling-seed", type=int)
    p.add_argument("--bert", default="bert-base-cased")
    args = p.parse_args()
    folder = args.run
    folder.mkdir(exist_ok=True, parents=True)
    seed = args.seed
    sampler = 42 if (args.domain, args.shots, seed) == ("indomain", 1, 137) else seed
    if args.sampling_seed is not None:
        sampler = args.sampling_seed
    meta = dict(
        benchmark=args.benchmark,
        domain=args.domain,
        shots=args.shots,
        seed=seed,
        sampling_seed=sampler,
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
    opt = torch.optim.AdamW(
        [
            {"params": base, "lr": 1e-5},
            {"params": net.background_contrast.parameters(), "lr": 3e-4},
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
            _, loss = net(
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
            )
        loss.backward()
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
