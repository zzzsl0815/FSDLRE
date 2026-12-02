from dataclasses import dataclass
from functools import lru_cache
from math import isqrt, log

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _endpoints(rows, device):
    n = (1 + isqrt(1 + 4 * rows)) // 2
    if n < 2 or n * (n - 1) != rows:
        raise ValueError("Expected one row per ordered pair of distinct entities")
    row = torch.arange(rows, device=device)
    h = row // (n - 1)
    t = row % (n - 1)
    t = t + (t >= h).long()
    return n, h, t


class SupportLabelMass(nn.Module):
    def __init__(self, width=1536, rank=64, temperature=0.12, eps=1e-8, chunk=256):
        super().__init__()
        if min(rank, width, eps, chunk) <= 0 or temperature < 0.025:
            raise ValueError(
                "Invalid rank, dimension, epsilon, tile size or FP32 temperature"
            )
        self.projection = nn.Linear(width, rank, bias=False)
        self.temperature = temperature
        self.eps = eps
        self.chunk = chunk

    def embed(self, pairs):
        with torch.autocast(pairs.device.type, enabled=False):
            z = self.projection(pairs.float())
            return F.normalize(z - z.mean(dim=0), dim=1)

    def _mass(self, support, query, memberships):
        with torch.autocast(query.device.type, enabled=False):
            parts = []
            for q in query.split(self.chunk):
                value = q.new_zeros(len(q), memberships.size(1))
                for s, w in zip(
                    support.split(self.chunk),
                    memberships.split(self.chunk),
                    strict=True,
                ):
                    weights = ((q @ s.T).clamp(-1, 1) / self.temperature).exp()
                    value = value + weights @ w
                parts.append(value)
            return torch.cat(parts)


@dataclass
class SupportEvidence:
    embeddings: torch.Tensor
    groups: torch.Tensor
    reliability: torch.Tensor
    uniqueness: torch.Tensor


class AnchorLikelihood(nn.Module):
    def __init__(self, width=1536, rank=64):
        super().__init__()
        self.kernel = SupportLabelMass(width=width, rank=rank)
        self.shrinkage = 3.0
        self.smoothing = 0.25
        self.gain = nn.Parameter(torch.ones(()))
        self.role_weight = nn.Parameter(torch.full((2,), -1.25))
        self.rival_weight = nn.Parameter(torch.full((2,), -1.25))

    @staticmethod
    def support_groups(labels):
        n, h, t = _endpoints(len(labels), labels.device)
        y = labels.float()
        num = y.sum(0)
        columns = [y / num.clamp_min(1), torch.ones_like(y[:, :1]) / len(y)]
        counts = []
        occupied = []
        for role in (h, t):
            deg = y.new_zeros(n, y.shape[1]).index_add_(0, role, y)
            alt = n - 1 - deg
            valid = alt[role] > 0
            positive = y * valid
            matched = positive.sum(0)
            # Each positive supplies exactly one unit of negative mass, split over its anchor's false alternatives.
            negative = (1 - y) * (deg / alt.clamp_min(1))[role] * valid
            columns.extend(
                [positive / matched.clamp_min(1), negative / matched.clamp_min(1)]
            )
            counts.append(matched)
            occupied.append((deg > 0).sum(0))
        return (
            torch.cat(columns, dim=1),
            torch.stack(counts),
            torch.stack(occupied),
            num,
        )

    def prepare(self, pairs, labels):
        blocks = [self.support_groups(m) for m in labels]
        # Normalize each column after stacking so each demonstrating article contributes equal mass.
        w = torch.cat([b[0] for b in blocks])
        groups = w / w.sum(0).clamp_min(1)
        matched = sum(b[1] for b in blocks)
        active = sum(b[2] for b in blocks)
        total = sum(b[3] for b in blocks)
        return SupportEvidence(
            torch.cat([self.kernel.embed(x) for x in pairs]),
            groups,
            matched / (matched + self.shrinkage),
            active / total.clamp_min(1),
        )

    def score(self, state, query_pairs):
        with torch.autocast(query_pairs.device.type, enabled=False):
            q = self.kernel.embed(query_pairs)
            c = state.uniqueness.shape[1]
            masses = self.kernel._mass(state.embeddings, q, state.groups)
            positive, background, ph, nh, pt, nt = masses.split(
                (c, 1, c, c, c, c), dim=1
            )
            global_evidence = (
                positive.clamp_min(1e-8) / background.clamp_min(1e-8)
            ).log()
            result = self.gain * global_evidence
            n, h, t = _endpoints(len(q), q.device)
            for side, (pos, neg) in enumerate(((ph, nh), (pt, nt))):
                # Symmetric pseudo-observation prevents an empty or tiny neighborhood from dominating.
                contrast = ((pos + self.smoothing * background) / (neg + self.smoothing * background)).log()
                rel = state.reliability[side]
                result = result + F.softplus(self.role_weight[side]) * rel * contrast
                evidence = global_evidence + rel * contrast
                square = q.new_full((n, n, c), -torch.inf)
                square[h, t] = evidence
                center = (
                    square.logsumexp(1)[h] if side == 0 else square.logsumexp(0)[t]
                ) - log(n - 1)
                result = result + F.softplus(
                    self.rival_weight[side]
                ) * state.uniqueness[side] * (evidence - center).clamp(-6, 6)
            return result
