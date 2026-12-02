"""Locality and phrase evidence from the labeled support documents."""

from collections import defaultdict
from functools import lru_cache
from heapq import nsmallest

import numpy as np


def shape(name):
    alpha = [ch for ch in name if ch.isalpha()]
    if not alpha:
        kind = 0
    elif name.islower():
        kind = 1
    elif name.isupper():
        kind = 2
    elif alpha[0].isupper():
        kind = 3
    else:
        kind = 4
    length = min(3, max(1, len(name.split())))
    return kind * 3 + length - 1


def add(graph, label, h, t):
    if h == t:
        return
    graph[label].add((h, t))
    graph["~" + label].add((t, h))


def text_edges(doc):
    by = defaultdict(list)
    out = defaultdict(set)
    for i, entity in enumerate(doc["vertexSet"]):
        for m in entity:
            by[m["sent_id"]].append((*m["pos"], i))
    for s, spans in by.items():
        spans = sorted(set(spans))
        for a, b in zip(spans, spans[1:]):
            if not 0 <= b[0] - a[1] <= 4:
                continue
            phrase = " ".join(
                str(w).lower() for w in doc["sents"][s][a[1] : b[0]]
            ).strip()
            if len(phrase) > 36:
                continue
            add(out, "x:" + phrase, a[2], b[2])
    return out


def neighborhood(graph):
    forward = defaultdict(lambda: defaultdict(set))
    for label, pairs in graph.items():
        for h, t in pairs:
            forward[h][t].add(label)
    return forward


def apply_rule(graph, rule, cache):
    if rule in cache:
        return cache[rule]
    if len(rule) == 1:
        result = graph.get(rule[0], set())
    else:
        if rule[0] not in graph or rule[1] not in graph:
            return set()
        a, b = rule
        if b not in cache:
            idx = defaultdict(set)
            for m, t in graph[b]:
                idx[m].add(t)
            cache[b] = idx
        result = {(h, t) for h, m in graph[a] for t in cache[b].get(m, ()) if t != h}
    cache[rule] = result
    return result


def induce(graph, neighbor, goal, cache):
    candidates = set()
    for h, t in goal:
        candidates.update((k,) for k in neighbor[h][t])
        for m in neighbor[h]:
            if m == t:
                continue
            candidates.update(
                (a, b)
                for a in neighbor[h][m]
                for b in neighbor[m].get(t, ())
            )
    ret = []
    for rule in sorted(candidates):
        p = apply_rule(graph, rule, cache)
        # Denominator includes every support pair satisfying the body, even when no head relation is annotated.
        confidence = (len(p & goal) + 0.25) / (len(p) + 1)
        if confidence >= 0.60:
            ret.append((rule, confidence))
    return ret


class EvidenceScope:
    def __init__(self, source_log_ratio, threshold=0.15):
        self.log_ratio = np.asarray(source_log_ratio, dtype=float)
        if self.log_ratio.shape != (15, 15) or not 0 <= threshold <= 1:
            raise ValueError("Invalid source table or threshold")
        self.threshold = threshold

    @staticmethod
    def describe(entities):
        return [set(m["sent_id"] for m in e) for e in entities], [
            shape(e[0]["name"]) for e in entities
        ]

    def support(self, documents, relations):
        by = {r: [] for r in relations}
        for doc in documents:
            sents, cats = self.describe(doc["vertexSet"])
            for h, t, r in sorted(
                {
                    (f["h"], f["t"], f["r"])
                    for f in doc["labels"]
                    if f["h"] != f["t"] and f["r"] in by
                }
            ):
                by[r].append(
                    (not bool(sents[h] & sents[t]), self.log_ratio[cats[h], cats[t]])
                )
        if any(not v for v in by.values()):
            raise ValueError("Every visible relation requires a support fact")
        total = sum(len(v) for v in by.values())
        remote = sum(x for vs in by.values() for x, y in vs)
        rate = (1 + remote) / (2 + total)
        return {
            r: (
                (sum(x for x, y in v) + 4 * rate) / (len(v) + 4),
                np.mean([y for x, y in v]),
            )
            for r, v in by.items()
        }

    def apply(self, mask, query_entities, relations, support):
        pred = np.asarray(mask, dtype=bool).copy()
        n = len(query_entities)
        if pred.shape != (n * (n - 1), len(relations)):
            raise ValueError(
                "Candidate mask shape does not match entities and visible relations"
            )
        sents, cats = self.describe(query_entities)
        for row, col in zip(*np.nonzero(pred)):
            h, t = divmod(int(row), n - 1)
            t += int(t >= h)
            r = relations[col]
            prior, style = support[r]
            if (
                not (sents[h] & sents[t])
                and prior < self.threshold
                and style + self.log_ratio[cats[h], cats[t]] >= 0
            ):
                pred[row, col] = False
        return pred


class LocalRuleCompletion:
    def __init__(self, source_log_ratio):
        self.scope = EvidenceScope(source_log_ratio)

    def prepare(self, support_document, relations):
        # The decoder accepts only phrase paths without the reserved relation marker.
        graph = {k: v for k, v in text_edges(support_document).items() if "r:" not in k}
        neighbor = neighborhood(graph)
        facts = {r: set() for r in relations}
        for f in support_document["labels"]:
            if f["r"] in facts and f["h"] != f["t"]:
                facts[f["r"]].add((f["h"], f["t"]))
        cache = {}
        return {r: induce(graph, neighbor, goal, cache) for r, goal in facts.items()}

    def predict(self, query, relations, prepared, incumbent, native):
        locality, rules = prepared
        entities = query["vertexSet"]
        n = len(entities)
        kept = self.scope.apply(incumbent, entities, relations, locality)
        if np.shape(native) != kept.shape:
            raise ValueError(
                "Expected one native score per ordered pair and visible relation"
            )
        sentences, types = self.scope.describe(entities)
        graph = text_edges(query)
        cache = {}
        offers = []
        for j, r in enumerate(relations):
            post, style = locality[r]
            if post >= self.scope.threshold or incumbent[:, j].any():
                continue
            candidates = {}
            for rule, confidence in rules[r]:
                for u, v in apply_rule(graph, rule, cache):
                    h, t = u, v
                    if (
                        not sentences[h] & sentences[t]
                        or style + self.scope.log_ratio[types[h], types[t]] < 0
                    ):
                        continue
                    row = h * (n - 1) + t - int(t > h)
                    if incumbent[row].sum() >= 2:
                        continue
                    candidates[row] = max(confidence, candidates.get(row, 0))
            if candidates:
                a = min(
                    candidates, key=lambda row: (-candidates[row], -native[row, j], row)
                )
                offers.append((-candidates[a], -native[a, j], r, a, j))
        return admit(kept, offers)


def admit(predictions, offers):
    """Each stage offers distinct new (pair, relation) entries, lowest priority key first."""
    by_pair = defaultdict(list)
    for offer in offers:
        by_pair[offer[-2]].append(offer)
    for pair, options in by_pair.items():
        room = 2 - int(predictions[pair].sum())
        for offer in nsmallest(room, options):
            predictions[pair, offer[-1]] = True
    return predictions


def top_two(scores):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    keep = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(keep, order, True, axis=1)
    return keep


class Decoder:
    def __init__(self, raw, shape_prior):
        self.raw = raw
        self.rules = LocalRuleCompletion(shape_prior)
        self.single = lru_cache(maxsize=1000)(
            lambda d, rs: self.rules.prepare(raw[d], rs)
        )
        self.locality = lru_cache(maxsize=96)(
            lambda sup, rs: self.rules.scope.support([raw[d] for d in sup], rs)
        )

    def prepare(self, sup, q, rs, terms, z):
        """Share one native shortlist and the support rules across decision scores."""
        if q in sup:
            raise ValueError("Query document also used as support")
        pri = self.locality(tuple(sup), tuple(rs))
        compiled = [self.single(d, t) for d, t in zip(sup, terms)]
        rules = {}
        for r in rs:
            w = defaultdict(list)
            for a in compiled:
                for rule, weight in a.get(r, []):
                    w[rule].append(weight)
            rules[r] = [(t, float(np.mean(ws))) for t, ws in w.items()]
        eligible = top_two(z)
        doc = {key: self.raw[q][key] for key in ("sents", "vertexSet")}

        def decode(score):
            native = (score > 0) & eligible
            return native, self.rules.predict(doc, rs, (pri, rules), native, score)

        return eligible, decode

    def predict(self, sup, q, rs, terms, z, score=None):
        _, decode = self.prepare(sup, q, rs, terms, z)
        return decode(z if score is None else score)
