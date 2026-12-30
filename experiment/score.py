"""Score the identification. Reads the answer key (residual labels) AFTER the identification exists.

  .venv/tl/bin/python -I experiment/score.py {registered,selftest}

True heads: the head whose W_O writes into an s-op's residual directions (labels "<sop>_<id>:<value>").
Endpoints, all exact:
  E1 declared head = true route head
  E2 its q-patch: route on every D pair, null on every S pair
  E3 its z-patch: copy on every D pair
  E4 route map: cue i -> position i + 1 (BOS = 0)
  E5 every other head's q-patch and z-patch change the answer on 0 D pairs
Descriptive: attention-argmax agreement between the route and dup heads at the answer position.
Also records a blindness audit of instrument.py's source.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FORBIDDEN = ["meta.json", "params.npz", "ref.npz", "residual_labels", "import tracr", "from tracr", "tl_load",
             "program"]


def true_heads(name: str) -> dict[str, str]:
    meta = json.loads((HERE / "out" / f"{name}.meta.json").read_text())
    params = np.load(HERE / "out" / f"{name}.params.npz")
    labels = meta["residual_labels"]
    sop = [re.sub(r"_\d+$", "", lab.split(":")[0]) for lab in labels]
    nh, dh = meta["model_config"]["num_heads"], meta["model_config"]["key_size"]
    owners = {}
    for layer in range(meta["model_config"]["num_layers"]):
        w = params[f"transformer/layer_{layer}/attn/linear|w"]  # [heads * key_size, d_model]
        for h in range(nh):
            cols = np.nonzero(np.abs(w[h * dh:(h + 1) * dh]).sum(0))[0]
            names = sorted({sop[c] for c in cols})
            if names:
                owners[f"{layer}.{h}"] = "+".join(names)
    return owners


def main(name: str) -> None:
    ident = json.loads((HERE / "out" / f"{name}.identification.json").read_text())
    task = json.loads((HERE / "out" / f"{name}.task.json").read_text())
    owners = true_heads(name)
    route = [k for k, v in owners.items() if v == "route"]
    dup = [k for k, v in owners.items() if v == "dup"]
    assert len(route) == 1 and len(dup) == 1, owners
    route, dup = route[0], dup[0]

    decl = ident["declared_route_head"]
    t = ident["per_head"]
    nD, nS = ident["pairs_D"], ident["pairs_S"]
    cues = sorted({x[-1] for x in task["inputs"]}, key=lambda c: next(i for i, x in enumerate(task["inputs"]) if x[-1] == c))
    cue_order = [x[-1] for x in task["inputs"]][: len(cues)]
    expected_map = {c: i + 1 for i, c in enumerate(cue_order)}

    e1 = decl == route
    d = t.get(decl, {}) if decl else {}
    e2 = bool(d) and d["q_D"]["classes"].get("route", 0) == nD and d["q_S"]["classes"].get("null", 0) == nS
    e3 = bool(d) and d["z_D"]["classes"].get("copy", 0) == nD
    e4 = ident["route_map"] == expected_map
    others = [k for k in t if k != decl]
    e5 = all(t[k]["q_D"]["changed"] == 0 and t[k]["z_D"]["changed"] == 0 for k in others)

    a = ident["argmax_key_at_answer"]
    agree = sum(x == y for x, y in zip(a[route], a[dup]))
    src = (HERE / "instrument.py").read_text().split('"""', 2)[2]  # code after the module docstring
    audit = {f: (f in src) for f in FORBIDDEN}

    res = {
        "name": name,
        "true_head_owners": owners,
        "true_route_head": route,
        "declared_route_head": decl,
        "E1_identification": e1,
        "E2_route": e2,
        "E3_copy": e3,
        "E4_route_map": e4,
        "E5_specificity": e5,
        "PASS": all([e1, e2, e3, e4, e5]),
        "declared_tables": d,
        "expected_route_map": expected_map,
        "declared_route_map": ident["route_map"],
        "descriptive_route_dup_attention_agreement": f"{agree} / {len(a[route])}",
        "blindness_audit_forbidden_strings_in_instrument": audit,
        "blind": not any(audit.values()),
    }
    (HERE / "out" / f"{name}.score.json").write_text(json.dumps(res, indent=1) + "\n")
    print({k: res[k] for k in ("name", "true_head_owners", "true_route_head", "declared_route_head", "E1_identification",
                               "E2_route", "E3_copy", "E4_route_map", "E5_specificity", "PASS",
                               "descriptive_route_dup_attention_agreement", "blind")})


if __name__ == "__main__":
    main(sys.argv[1])
