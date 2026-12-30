"""The two programs. Runs in .venv/tracr.

Two programs, built the same way:
  registered: [x1, x2, cue], x in {a,b,c,d}, cue in {L, R}         (32 inputs)
  selftest:   [x1, x2, x3, cue], x in {e,f,g,h,i}, cue in {P, Q, S} (375 inputs; all development happens here)

Each has a route head, an attention-identical inert decoy `dup`, and the decoys `first` and `prev`. The final
SequenceMaps keep `route` and ignore everything else, so the decoys are causally inert by construction.
"""
from __future__ import annotations

import itertools

from tracr.rasp import rasp

BOS = "BOS"

SPECS = {
    "registered": {"values": ["a", "b", "c", "d"], "cues": ["L", "R"]},
    "selftest": {"values": ["e", "f", "g", "h", "i"], "cues": ["P", "Q", "S"]},
}


def answer(name: str, x: list) -> str:
    """The answer key, independent of RASP: the value at the position the (last) cue names."""
    cues = SPECS[name]["cues"]
    return x[cues.index(x[-1])]


def inputs(name: str) -> list[list]:
    s = SPECS[name]
    n = len(s["cues"])
    return [[*xs, c] for xs in itertools.product(s["values"], repeat=n) for c in s["cues"]]


def _route_selector(cues: list[str]) -> rasp.Selector:
    target = {c: i for i, c in enumerate(cues)}
    return rasp.Select(rasp.indices, rasp.tokens, lambda k, q: target.get(q) == k)


def build(name: str) -> rasp.SOp:
    cues = SPECS[name]["cues"]
    route = lambda: rasp.Aggregate(_route_selector(cues), rasp.tokens)
    first = lambda: rasp.Aggregate(rasp.Select(rasp.indices, rasp.indices, lambda k, q: k == 0), rasp.tokens)
    prev = lambda: rasp.Aggregate(rasp.Select(rasp.indices, rasp.indices, lambda k, q: k == q - 1), rasp.tokens)

    r = route().named("route")
    d = route().named("dup")
    f = first().named("first")
    p = prev().named("prev")

    if name == "registered":
        w = rasp.SequenceMap(lambda a, b: a, f, p).named("w")
        z = rasp.SequenceMap(lambda a, b: a, d, w).named("z")
        return rasp.SequenceMap(lambda a, b: a, r, z).named("out")
    # selftest: Tracr numbers s-ops breadth-first from the output and orders heads by that number, not by
    # construction order. Nesting `route` deepest moves its head off index 0, so the two programs' route heads differ.
    # out = route still; first, dup and prev stay inert.
    w = rasp.SequenceMap(lambda a, b: b, p, r).named("w")
    z = rasp.SequenceMap(lambda a, b: b, d, w).named("z")
    return rasp.SequenceMap(lambda a, b: b, f, z).named("out")


def vocab(name: str) -> set[str]:
    s = SPECS[name]
    return set(s["values"]) | set(s["cues"])


def max_seq_len(name: str) -> int:
    return len(SPECS[name]["cues"]) + 1
