"""BERT document representations and relation prototypes, adapted from RAPL (see RAPL-LICENSE)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

from .roles import AnchorLikelihood


def process_long_input(model, input_ids, attention_mask, start_tokens, end_tokens):
    # Source: https://github.com/wzhouad/ATLOP/blob/main/long_seq.py
    # Split the input to 2 overlapping chunks. Now BERT can encode inputs of which the length are up to 1024.
    n, c = input_ids.size()
    start_tokens = torch.tensor(start_tokens).to(input_ids)
    end_tokens = torch.tensor(end_tokens).to(input_ids)
    len_start = start_tokens.size(0)
    len_end = end_tokens.size(0)
    if c <= 512:
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        sequence_output = output[0]
        attention = output[-1][-1]
    else:
        new_input_ids, new_attention_mask, num_seg = [], [], []
        seq_len = attention_mask.sum(1).cpu().numpy().astype(np.int32).tolist()
        for i, l_i in enumerate(seq_len):
            if l_i <= 512:
                new_input_ids.append(input_ids[i, :512])
                new_attention_mask.append(attention_mask[i, :512])
                num_seg.append(1)
            else:
                input_ids1 = torch.cat(
                    [input_ids[i, : 512 - len_end], end_tokens], dim=-1
                )
                input_ids2 = torch.cat(
                    [start_tokens, input_ids[i, (l_i - 512 + len_start) : l_i]], dim=-1
                )
                attention_mask1 = attention_mask[i, :512]
                attention_mask2 = attention_mask[i, (l_i - 512) : l_i]
                new_input_ids.extend([input_ids1, input_ids2])
                new_attention_mask.extend([attention_mask1, attention_mask2])
                num_seg.append(2)
        input_ids = torch.stack(new_input_ids, dim=0)
        attention_mask = torch.stack(new_attention_mask, dim=0)
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        sequence_output = output[0]
        attention = output[-1][-1]
        i = 0
        new_output, new_attention = [], []
        for n_s, l_i in zip(num_seg, seq_len):
            if n_s == 1:
                output = F.pad(sequence_output[i], (0, 0, 0, c - 512))
                att = F.pad(attention[i], (0, c - 512, 0, c - 512))
                new_output.append(output)
                new_attention.append(att)
            elif n_s == 2:
                output1 = sequence_output[i][: 512 - len_end]
                mask1 = attention_mask[i][: 512 - len_end]
                att1 = attention[i][:, : 512 - len_end, : 512 - len_end]
                output1 = F.pad(output1, (0, 0, 0, c - 512 + len_end))
                mask1 = F.pad(mask1, (0, c - 512 + len_end))
                att1 = F.pad(att1, (0, c - 512 + len_end, 0, c - 512 + len_end))

                output2 = sequence_output[i + 1][len_start:]
                mask2 = attention_mask[i + 1][len_start:]
                att2 = attention[i + 1][:, len_start:, len_start:]
                output2 = F.pad(output2, (0, 0, l_i - 512 + len_start, c - l_i))
                mask2 = F.pad(mask2, (l_i - 512 + len_start, c - l_i))
                att2 = F.pad(
                    att2,
                    [l_i - 512 + len_start, c - l_i, l_i - 512 + len_start, c - l_i],
                )
                mask = mask1 + mask2 + 1e-10
                output = (output1 + output2) / mask.unsqueeze(-1)
                att = att1 + att2
                att = att / (att.sum(-1, keepdim=True) + 1e-10)
                new_output.append(output)
                new_attention.append(att)
            i += n_s
        sequence_output = torch.stack(new_output, dim=0)
        attention = torch.stack(new_attention, dim=0)
    return sequence_output, attention


class ClsLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, labels):
        x = (logits[:, 1:] - logits[:, :1]).float()
        y = labels[:, 1:].float()
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid
        los_pos = y * torch.log(xs_pos.clamp(min=1e-8))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=1e-8))
        loss = -(los_pos + los_neg).sum()
        loss /= labels.shape[0]
        return loss

    def get_label(self, logits, num_labels=-1):
        th_logit = logits[:, 0].unsqueeze(1)
        output = torch.zeros_like(logits).to(logits)
        mask = logits > th_logit
        if num_labels > 0:
            top_v, _ = torch.topk(logits, num_labels, dim=1)
            top_v = top_v[:, -1]
            mask = (logits >= top_v.unsqueeze(1)) & mask
        output[mask] = 1.0
        output[:, 0] = (output.sum(1) == 0.0).to(logits)
        return output


class RelWeightConLoss(nn.Module):
    """Relation-weighted contrastive loss on the demonstrated positive pairs."""

    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels, relation_similarity):
        labels = labels.view(-1, 1)
        same = labels.eq(labels.T).float()
        other = torch.ones_like(same).fill_diagonal_(0)
        logits = (features @ features.T) / self.temperature
        logits = logits - logits.max(1, keepdim=True).values.detach()
        weights = other + relation_similarity * (1 - same)
        log_prob = logits - torch.log(
            (logits.exp() * weights).sum(1, keepdim=True) + 1e-6
        )
        positives = same * other
        return -((positives * log_prob).sum(1) / positives.sum(1).clamp_min(1)).mean()


@dataclass
class Document:
    sequence: torch.Tensor
    entities: torch.Tensor
    head: torch.Tensor
    tail: torch.Tensor
    attention: torch.Tensor
    pairs: torch.Tensor


def positive_labels(annotations, classes, n, device):
    targets = torch.zeros((n * (n - 1), len(classes)), device=device, dtype=torch.bool)
    for j, r in enumerate(classes):
        edges = annotations.get(r, ())
        if edges:
            rows = [h * (n - 1) + t - int(t > h) for h, t in edges]
            targets[rows, j] = True
    return targets


class CAVE(nn.Module):
    def __init__(self, bert, tokenizer, domain):
        super().__init__()

        def backbone():
            return AutoModel.from_pretrained(
                bert, attn_implementation="sdpa", add_pooling_layer=False
            )

        self.model = backbone()
        self.relation_model = backbone()
        width = self.model.config.hidden_size
        if width != 768 or self.model.config.model_type != "bert":
            raise ValueError("The paper model uses a 768-dimensional BERT encoder")
        self.cls_token_id = tokenizer.cls_token_id
        self.sep_token_id = tokenizer.sep_token_id
        self.k_percentage, self.base_nota_num, self.nota_rectification_factor = {
            "indomain": (15, 15, 0.10),
            "crossdomain": (10, 20, 0.05),
        }[domain]
        self.head_extractor = nn.Linear(2 * width, width)
        self.tail_extractor = nn.Linear(2 * width, width)
        self.relation_to_context_attention = nn.MultiheadAttention(
            width, 1, batch_first=True
        )
        self.nota_embeddings = nn.Parameter(torch.empty(15, 2 * width))
        nn.init.uniform_(self.nota_embeddings, -1, 1)
        # The cross-domain configuration expands the NOTA bank before its first episode.
        if self.base_nota_num != 15:
            self.nota_embeddings = nn.Parameter(
                torch.zeros(self.base_nota_num, 2 * width)
            )
        self.loss_fnt = ClsLoss()
        self.loss_sup = RelWeightConLoss(temperature=0.4)
        self.lamda = 0.1
        self.first_run = True
        self.register_buffer("nota_initialized", torch.tensor(False))
        with torch.random.fork_rng(devices=[]):
            self.background_contrast = AnchorLikelihood()

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.first_run = not self.nota_initialized.item()

    def _segment(self, input_ids, attention_mask, output_attentions=True):
        hidden = self.model.embeddings(input_ids=input_ids)
        mask = (~attention_mask.bool()[:, None, None, :]).to(
            hidden.dtype
        ) * torch.finfo(hidden.dtype).min
        layers = self.model.encoder.layer
        for layer in layers[:-1]:
            hidden = layer(hidden, attention_mask=mask)[0]
        hidden, attention = layers[-1](
            hidden, attention_mask=mask, output_attentions=True
        )[:2]
        return hidden, (attention,)

    def encode(self, input_ids, attention_mask):
        return process_long_input(
            self._segment,
            input_ids,
            attention_mask,
            [self.cls_token_id],
            [self.sep_token_id],
        )

    def project(self, entities, h, t, context):
        hvec = self.head_extractor(torch.cat([entities[h], context], 1)).tanh()
        tvec = self.tail_extractor(torch.cat([entities[t], context], 1)).tanh()
        return torch.cat([hvec, tvec], 1)

    def documents(self, ids, masks, spans):
        """Encode flattened documents without annotations. Multi-mention pooling follows upstream RAPL."""
        seqs, atts = self.encode(ids, masks)
        lengths = masks.sum(1).int().tolist()
        docs = []
        for seq, att, positions, length in zip(seqs, atts, spans, lengths, strict=True):
            seq = seq[:length]
            att = att[:, :length, :length]
            owners, starts = [], []
            for entity, mentions in enumerate(positions):
                for start, _ in mentions:
                    if start < length:
                        owners.append(entity)
                        starts.append(start)
            n = len(positions)
            device = seq.device
            owners = torch.tensor(owners, device=device, dtype=torch.long)
            starts = torch.tensor(starts, device=device, dtype=torch.long)
            mention = seq[starts].float()
            owner_ix = owners[:, None].expand_as(mention)
            peaks = mention.new_full((n, mention.size(1)), -torch.inf)
            peaks.scatter_reduce_(0, owner_ix, mention.detach(), reduce="amax")
            peaks = peaks.masked_fill(~torch.isfinite(peaks), 0.0)
            totals = torch.zeros_like(peaks).index_add_(
                0, owners, (mention - peaks[owners]).exp()
            )
            entities = peaks + totals.clamp_min(1.0).log()
            mention_att = att[:, starts].transpose(0, 1).float()
            sum_att = mention_att.new_zeros((n, att.size(0), length)).index_add_(
                0, owners, mention_att
            )
            multiplicity = torch.bincount(owners, minlength=n).clamp_min(1)[
                :, None, None
            ]
            entity_att = sum_att / multiplicity
            h, t = (~torch.eye(n, device=device, dtype=torch.bool)).nonzero(
                as_tuple=True
            )
            # At each token compute all pairwise head-averaged attention products.
            with torch.autocast(device_type=device.type, enabled=False):
                per_token = entity_att.permute(2, 0, 1)
                pair = torch.bmm(per_token, per_token.transpose(1, 2)).permute(1, 2, 0)[
                    h, t
                ] / att.size(0)
                weights = F.normalize(pair, p=1, dim=1)
            candidates = self.project(entities, h, t, weights @ seq)
            docs.append(Document(seq, entities, h, t, weights, candidates))
        return docs

    def support_doc(self, doc, annotations, classes, descriptions):
        y = positive_labels(
            annotations, classes, len(doc.entities), doc.sequence.device
        )
        visible = [j for j, r in enumerate(classes) if annotations.get(r)]
        positive = {}
        if visible:
            rel = torch.stack([descriptions[classes[j]] for j in visible])[None]
            seq = doc.sequence[None]
            rel_att = self.relation_to_context_attention(rel, seq, seq)[1][0].float()
            k = max(1, len(doc.sequence) * self.k_percentage // 100)
            for j, ra in zip(visible, rel_att, strict=True):
                rows = y[:, j].nonzero(as_tuple=True)[0]
                w = doc.attention[rows]
                joint = w * ra
                top = joint.topk(k, dim=-1).values[:, -1:]
                w = F.normalize(w + (joint >= top) * ra, p=1, dim=1)
                positive[classes[j]] = self.project(
                    doc.entities, doc.head[rows], doc.tail[rows], w @ doc.sequence
                )
        return y, positive

    def prototypes(self, positive, negative):
        if self.training and self.first_run:
            if not len(negative):
                raise ValueError("The first training task requires support negatives")
            idx = torch.randperm(len(negative))
            if len(idx) < self.base_nota_num:
                idx = idx.repeat((self.base_nota_num + len(idx) - 1) // len(idx))
            with torch.no_grad():
                self.nota_embeddings.copy_(negative[idx[: self.base_nota_num]])
                self.nota_initialized.fill_(True)
            self.first_run = False
        nota = self.nota_embeddings
        if len(negative):
            with (
                torch.no_grad(),
                torch.autocast(device_type=negative.device.type, enabled=False),
            ):
                neg = negative.float()
                best = (
                    neg @ nota.detach().float().T
                    - (neg @ positive.detach().float().T).max(1, keepdim=True).values
                ).argmax(0)
            alpha = self.nota_rectification_factor
            nota = nota * (1 - alpha) + negative[best] * alpha
        return nota, positive

    def forward(
        self,
        exemplar_input_ids,
        exemplar_masks,
        exemplar_entity_positions,
        exemplar_labels,
        query_input_ids,
        query_masks,
        query_entity_positions,
        query_labels,
        type_labels,
        relation_ids,
        relation_masks,
        relation_map,
        num_classes=1,
        *,
        return_queries=False,
    ):
        batch, k = exemplar_input_ids.shape[:2]
        nq = query_input_ids.size(1)
        supports = self.documents(
            exemplar_input_ids.flatten(0, 1),
            exemplar_masks.flatten(0, 1),
            [d for ep in exemplar_entity_positions for d in ep],
        )
        queries = self.documents(
            query_input_ids.flatten(0, 1),
            query_masks.flatten(0, 1),
            [d for ep in query_entity_positions for d in ep],
        )
        relations = sorted({r for ep in type_labels for r in ep[1:]})
        indices = [relation_map[r] for r in relations]
        rel_cls = self.relation_model(
            input_ids=relation_ids[indices], attention_mask=relation_masks[indices]
        )[0][:, 0]
        descriptions = dict(zip(relations, rel_cls, strict=True))
        totals = []
        features = []
        semantic_labels = []
        predictions = []
        for i in range(batch):
            classes = type_labels[i][1:]
            sup = supports[i * k : (i + 1) * k]
            masks = []
            positives = {r: [] for r in classes}
            negatives = []
            for doc, annotations in zip(sup, exemplar_labels[i], strict=True):
                y, p = self.support_doc(doc, annotations, classes, descriptions)
                masks.append(y)
                negatives.append(doc.pairs[~y.any(1)])
                for r, val in p.items():
                    positives[r].append(val)
            blocks = [torch.cat(positives[r]) for r in classes]
            proto = torch.stack([v.mean(0) for v in blocks])
            nota, proto = self.prototypes(proto, torch.cat(negatives))
            contrast = self.background_contrast
            background = contrast.prepare([s.pairs for s in sup], masks)
            if query_labels is not None:
                features.extend(blocks)
                semantic_labels.extend(
                    [relations.index(r)] * len(v)
                    for r, v in zip(classes, blocks, strict=True)
                )
            matches = []
            for j, q in enumerate(queries[nq * i : nq * (i + 1)]):
                # Keep similarity and NOTA subtraction in FP32 under BF16 encoder training.
                with torch.autocast(device_type=q.pairs.device.type, enabled=False):
                    pq = q.pairs.float()
                    values = pq @ proto.float().T
                    threshold = (pq @ nota.float().T).max(1, keepdim=True).values
                values = values + contrast.score(background, q.pairs)
                score = torch.cat([threshold, values], dim=1)
                if query_labels is None:
                    chosen = self.loss_fnt.get_label(
                        score, num_labels=min(num_classes, score.size(1))
                    )[:, 1:]
                    rows, cols = chosen.nonzero(as_tuple=True)
                    triples = torch.stack(
                        [q.head[rows], q.tail[rows], cols], dim=1
                    ).tolist()
                    matches.append([[h, t, classes[c]] for h, t, c in triples])
                else:
                    y = positive_labels(
                        query_labels[i][j], classes, len(q.entities), score.device
                    )
                    native_y = F.pad(y, (1, 0))
                    totals.append(self.loss_fnt(score, native_y.float()))
            predictions.append(matches)
        if query_labels is None:
            return predictions
        loss = torch.stack(totals).sum()
        with torch.autocast(device_type=loss.device.type, enabled=False):
            v = F.normalize(torch.cat(features).float(), dim=1)
            labels = torch.tensor(
                [x for block in semantic_labels for x in block], device=v.device
            )
            ds = F.normalize(rel_cls.detach()[labels].float(), dim=1)
            con = self.loss_sup(
                v, labels=labels, relation_similarity=(ds @ ds.T + 1) / 2
            )
            scale = (loss.detach() / con.detach().clamp_min(1e-8)).clamp(max=1.0)
            loss = loss + self.lamda * torch.where(
                con.detach() > 0, con * scale, con * 0
            )
        return (queries if return_queries else None), loss / batch
