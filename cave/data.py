"""RAPL tokenization and episode construction (see RAPL-LICENSE)."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


def tokenize_and_reindex(sentences, entity_markers, tokenizer):
    """Insert BERT mention markers and retain each mention's wordpiece span."""
    sentence_lengths = [len(s) for s in sentences]
    all_tokens = []
    for sent in sentences:
        all_tokens.extend(sent)

    l_offset = 1
    all_tokens = [tokenizer.cls_token, *all_tokens, tokenizer.sep_token]

    start_tokens = [[] for _ in all_tokens]
    end_tokens = [[] for _ in all_tokens]

    sentence_offsets = [0]
    for s in sentence_lengths[:-1]:
        sentence_offsets.append(s + sentence_offsets[-1])

    m = 0
    mention_map = []
    for i, mentions in enumerate(entity_markers):
        for ment in mentions:
            start_tokens[
                sentence_offsets[ment["sent_id"]] + ment["pos"][0] + l_offset
            ].append(m)
            end_tokens[
                sentence_offsets[ment["sent_id"]] + ment["pos"][1] + l_offset
            ].append(m)
            mention_map.append(i)
            m += 1

    tokenized_text = []
    open_spans = [[-1, -1] for _ in range(m)]

    for tk, span_starts, span_ends in zip(all_tokens, start_tokens, end_tokens):
        for sp_e in span_ends:
            tokenized_text.extend(tokenizer.tokenize("*"))
            open_spans[sp_e][1] = len(tokenized_text)

        for sp_s in span_starts:
            open_spans[sp_s][0] = len(tokenized_text)
            tokenized_text.extend(tokenizer.tokenize("*"))

        tokenized_text.extend(tokenizer.tokenize(tk))

    for e in open_spans:
        if -1 in e:
            raise ValueError("Mention extends beyond document tokens")

    entity_positions = [[] for _ in entity_markers]
    for i, span in enumerate(open_spans):
        entity_positions[mention_map[i]].append(span)

    return tokenizer.convert_tokens_to_ids(tokenized_text), entity_positions


def parse_document(doc, tok):
    ids, spans = tokenize_and_reindex(doc["sents"], doc["vertexSet"], tok)
    return dict(tokens=ids, entity_positions=spans, labels=doc.get("labels", []))


def select_labels(doc, fields):
    labels = {r: [] for r in fields}
    for f in doc["labels"]:
        if f["r"] in labels and f["h"] != f["t"]:
            labels[f["r"]].append((f["h"], f["t"]))
    return dict(
        tokens=doc["tokens"], entity_positions=doc["entity_positions"], labels=labels
    )


def collate_fn(batch):
    n_tokens = [len(e["tokens"]) for f in batch for e in f["exemplars"]] + [
        len(e["tokens"]) for f in batch for e in f["test_examples"]
    ]
    # get max dimensions for padding
    max_len = max(n_tokens)

    # exemplars
    # pad token_ids and create a mask to indicate padding
    exemplar_tokens = []
    exemplar_mask = []
    for x in [f["exemplars"] for f in batch]:
        exemplar_tokens.append(
            [e["tokens"] + [0] * (max_len - len(e["tokens"])) for e in x]
        )
        exemplar_mask.append(
            [[1.0] * len(e["tokens"]) + [0.0] * (max_len - len(e["tokens"])) for e in x]
        )
    exemplar_tokens = torch.tensor(
        exemplar_tokens, dtype=torch.long
    )  # [b, s_doc_num, max_len]
    exemplar_mask = torch.tensor(
        exemplar_mask, dtype=torch.float
    )  # [b, s_doc_num, max_len]

    # queries
    # pad token_ids and create a mask to indicate padding
    query_tokens = []
    query_mask = []
    for x in [f["test_examples"] for f in batch]:
        query_tokens.append(
            [e["tokens"] + [0] * (max_len - len(e["tokens"])) for e in x]
        )
        query_mask.append(
            [[1.0] * len(e["tokens"]) + [0.0] * (max_len - len(e["tokens"])) for e in x]
        )
    query_tokens = torch.tensor(
        query_tokens, dtype=torch.long
    )  # [b, q_doc_num, max_len]
    query_mask = torch.tensor(query_mask, dtype=torch.float)  # [b, q_doc_num, max_len]

    # labels
    exemplar_labels = []  # [b, s_doc_num] dict
    for x in [f["exemplars"] for f in batch]:
        exemplar_labels.append([e["labels"] for e in x])
    query_labels = []  # [b, q_doc_num] dict
    for x in [f["test_examples"] for f in batch]:
        query_labels.append([e["labels"] for e in x])

    # entity positions
    exemplar_positions = []  # [b, s_doc_num, e, m] (start, end)
    for x in [f["exemplars"] for f in batch]:
        exemplar_positions.append([e["entity_positions"] for e in x])
    query_positions = []  # [b, q_doc_num, e, m] (start, end)
    for x in [f["test_examples"] for f in batch]:
        query_positions.append([e["entity_positions"] for e in x])

    label_types = [["NOTA"] for _ in batch]  # [b, r_types_in_an_episode]
    for i, x in enumerate([f["exemplars"] for f in batch]):
        rts = [
            rel_type for rel_type in list(x[0]["labels"].keys()) if rel_type != "NOTA"
        ]
        label_types[i].extend(rts)

    return (
        exemplar_tokens,
        exemplar_mask,
        exemplar_positions,
        exemplar_labels,
        query_tokens,
        query_mask,
        query_positions,
        query_labels,
        label_types,
    )


def parse_relations(relation_info_file, tokenizer, fields=None):
    with open(relation_info_file, "r", encoding="utf-8") as f:
        relation_info = json.load(f)

    relation_list = []
    relation_map = {}
    keys = relation_info if fields is None else fields
    for i, key in enumerate(keys):
        value = relation_info[key]
        relation_map[key] = i
        relation = value["name"] + ": " + value["description"]
        relation_list.append(relation)

    encoded_relations = tokenizer(relation_list, padding=True, return_tensors="pt")
    return (
        encoded_relations["input_ids"],
        encoded_relations["attention_mask"],
        relation_map,
    )


def truth(doc, fields):
    n = len(doc["vertexSet"])
    result = np.zeros((n * (n - 1), len(fields)), bool)
    index = {r: i for i, r in enumerate(fields)}
    for f in doc["labels"]:
        h, t, r = f["h"], f["t"], f["r"]
        if h != t and r in index:
            result[h * (n - 1) + t - int(t > h), index[r]] = True
    return result


def document_id(doc):
    return hashlib.sha256(
        " ".join(w.casefold() for s in doc["sents"] for w in s).encode()
    ).hexdigest()


def source_docs(root, benchmark, split):
    corpus = {"fredo": "docred", "refredo": "redocred"}[benchmark]
    items = json.loads((Path(root) / "dataset" / f"{split}_{corpus}.json").read_bytes())
    low, high = {"train": (0, 75), "dev": (75, 90)}[split]
    result = []
    for d in items:
        key = document_id(d)
        if low <= int(key[:16], 16) % 100 < high:
            if (
                benchmark == "refredo"
                and split == "train"
                and key
                == "502d4a584b1a7deae02e845d9a9a7bab5b9e8d2ff2b44cb7a9096b45f42e4fa4"
            ):
                continue
            result.append(d)
    return result


def schedule(docs, k, count, seed, training):
    if k != 3:
        raise ValueError("Source episodes require three support documents")
    rng = random.Random(seed)
    donors = {}
    labels = []
    for i, doc in enumerate(docs):
        fields = list(dict.fromkeys(f["r"] for f in doc["labels"]))
        labels.append(fields)
        for r in fields:
            donors.setdefault(r, []).append(i)
    donors = {r: v for r, v in donors.items() if len(v) > k}
    counts = dict.fromkeys(donors, 0)
    rows = []
    for _ in range(count):
        least = min(counts.values())
        r = rng.choice([r for r, n in counts.items() if n == least])
        s = rng.sample(donors[r], k)
        rs = (
            [r]
            if training
            else sorted({v for i in s for v in labels[i] if v in donors})
        )
        for v in rs:
            counts[v] += 1
        rows.append(dict(support=s, relations=rs, anchor=r))
    valid = [i for i, d in enumerate(docs) if len(d["vertexSet"]) >= 2]
    for row in rows:
        s = row["support"]
        r = row.pop("anchor")
        pool = [i for i in valid if i not in s]
        q = rng.sample(pool, 1)
        if not any(i in donors[r] for i in q):
            q[0] = rng.choice([i for i in donors[r] if i not in s])
        row["query"] = q
    if training:
        order = torch.utils.data.DataLoader(
            range(count),
            batch_size=4,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        visible = [{f["r"] for f in doc["labels"] if f["h"] != f["t"]} for doc in docs]
        for row in rows:
            row["relations"] = sorted(
                set().union(*(visible[i] for i in row["support"]))
            )
        return [rows[i] for group in order for i in group.tolist()]
    return rows


def batch(rows, docs):
    items = [
        dict(
            exemplars=[select_labels(docs[i], ep["relations"]) for i in ep["support"]],
            test_examples=[
                select_labels(docs[i], ep["relations"]) for i in ep["query"]
            ],
        )
        for ep in rows
    ]
    return collate_fn(items)
