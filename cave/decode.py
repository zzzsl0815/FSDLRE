from functools import lru_cache

import torch
from torch.nn.utils.rnn import pad_sequence

from .backbone import Document
from .data import parse_document


class Margins:
    @torch.inference_mode()
    def __init__(self, net, tok, raw, catalog, fields):
        self.raw, self.net = raw, net
        device = next(net.parameters()).device
        self.docs = {}
        for start in range(0, len(raw), 2):
            entries = [
                parse_document({k: d[k] for k in ("sents", "vertexSet")}, tok)
                for d in raw[start : start + 2]
            ]
            ids = [torch.tensor(d["tokens"], device=device) for d in entries]
            pad = pad_sequence(ids, batch_first=True, padding_value=tok.pad_token_id)
            mask = (
                torch.arange(pad.shape[1], device=device)[None, :]
                < torch.tensor(list(map(len, ids)), device=device)[:, None]
            )
            for i, doc in enumerate(
                net.documents(
                    pad, mask.float(), [d["entity_positions"] for d in entries]
                ),
                start,
            ):
                self.docs[i] = Document(**{k: v.cpu() for k, v in vars(doc).items()})
        self.document = lru_cache(maxsize=16)(
            lambda i: Document(
                **{k: v.to(device) for k, v in vars(self.docs[i]).items()}
            )
        )
        ids, mask, lookup = catalog
        at = [lookup[r] for r in fields]
        rel = net.relation_model(
            input_ids=ids[at].to(device), attention_mask=mask[at].to(device)
        )[0][:, 0]
        self.desc = dict(zip(fields, rel, strict=True))
        self.support = lru_cache(maxsize=96)(self._support)

    def _support(self, s, rs, shown):
        docs = [self.document(d) for d in s]
        labels = []
        negatives = []
        pos = {r: [] for r in rs}
        for d, doc, visible in zip(s, docs, shown, strict=True):
            ann = {
                r: [
                    (f["h"], f["t"])
                    for f in self.raw[d]["labels"]
                    if f["r"] == r and f["h"] != f["t"]
                ]
                for r in visible
            }
            y, v = self.net.support_doc(doc, ann, rs, self.desc)
            labels.append(y)
            negatives.append(doc.pairs[~y.any(1)])
            for r, value in v.items():
                pos[r].append(value)
        proto = torch.stack([torch.cat(pos[r]).mean(0) for r in rs])
        nota, proto = self.net.prototypes(proto, torch.cat(negatives))
        return (
            nota,
            proto,
            self.net.background_contrast.prepare([d.pairs for d in docs], labels),
        )

    def read(self, row):
        s, q, rs, shown = row
        nota, proto, state = self.support(s, rs, shown)
        pq = self.document(q).pairs
        slots = pq @ nota.T
        c = self.net.background_contrast.score(state, pq)
        return (pq @ proto.T + c - slots.max(1, keepdim=True).values).cpu().numpy()
