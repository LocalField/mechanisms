"""Find the head that routes the answer, by patching. Blind: runs in .venv/tl and reads ONLY
  experiment/out/<name>.tl.pt      weights, config, token encodings (no residual labels)
  experiment/out/<name>.task.json  inputs, answers, answer position
It never opens the exported metadata, the parameter archive, the RASP program, or anything from Tracr.

  .venv/tl/bin/python -I experiment/instrument.py {registered,selftest}

Procedure:
  pairs     receivers: inputs whose value positions are all distinct; donors: f(d) not among the receiver's values.
            D = donor cue differs (route, null, copy are three distinct tokens); S = same cue.
  step 1    z-patch (hook_z at the answer position, donor -> receiver) for every (layer, head) over D.
            effect = share of D pairs whose decoded answer changes. Candidates: effect >= 0.5.
  step 2    q-patch (hook_q at the answer position) for every head over D and S; outcomes classified as
            route = f(receiver values with the donor's cue), null = f(receiver), copy = f(donor), other.
  step 3    route head = the candidate with the most `route` outcomes on D (a tie declares nothing).
            Route map: per cue, the key position holding attention >= 0.99 at the answer position on every input
            with that cue.
Writes experiment/out/<name>.identification.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import torch
from transformer_lens.config.transformer_bridge_config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge

HERE = Path(__file__).resolve().parent
EFFECT_MIN = 0.5
ATTN_MIN = 0.99


def load(name: str):
    blob = torch.load(HERE / "out" / f"{name}.tl.pt", weights_only=False)
    tl = TransformerBridge.boot_native(TransformerBridgeConfig(**blob["cfg"]))
    _, unexpected = tl.load_state_dict(blob["state_dict"], strict=False)
    assert not unexpected, unexpected
    tl.eval()
    task = json.loads((HERE / "out" / f"{name}.task.json").read_text())
    return tl, blob, task


def main(name: str) -> None:
    tl, blob, task = load(name)
    enc, inv = blob["input_encoding_map"], {v: k for k, v in blob["output_encoding_map"].items()}
    xs, ans, pos = task["inputs"], task["answers"], task["answer_position"]
    key = {tuple(x): a for x, a in zip(xs, ans)}
    toks = lambda batch: torch.tensor([[enc[task["bos"]]] + [enc[t] for t in x] for x in batch])

    def answers(batch, hooks=()):
        with torch.no_grad():
            logits = tl.run_with_hooks(toks(batch), return_type="logits", fwd_hooks=list(hooks))
        return [inv[i] for i in logits[:, pos].argmax(-1).tolist()]

    # pairs
    recv = [x for x in xs if len(set(x[:-1])) == len(x[:-1])]
    D, S = [], []
    for r in recv:
        for d in xs:
            if key[tuple(d)] in r[:-1]:
                continue
            (D if d[-1] != r[-1] else S).append((r, d))

    def classify(r, d, out):
        route, null, copy = key[tuple(r[:-1] + [d[-1]])], key[tuple(r)], key[tuple(d)]
        if out == copy:
            return "copy"
        if out == route and route != null:
            return "route"
        if out == null:
            return "null"
        return "other"

    def patch(pairs, hook_name, layer, head):
        R = [r for r, _ in pairs]
        Dn = [d for _, d in pairs]
        with torch.no_grad():
            _, cache = tl.run_with_cache(toks(Dn))
        donor = cache[hook_name][:, pos, head].clone()

        def fn(act, hook):
            act[:, pos, head] = donor
            return act

        base = answers(R)
        out = answers(R, [(hook_name, fn)])
        cls = Counter(classify(r, d, o) for (r, d), o in zip(pairs, out))
        changed = sum(o != b for o, b in zip(out, base))
        return {"classes": dict(cls), "changed": changed, "n": len(pairs)}

    heads = [(l, h) for l in range(tl.cfg.n_layers) for h in range(tl.cfg.n_heads)]
    table = {}
    for l, h in heads:
        z = patch(D, f"blocks.{l}.attn.hook_z", l, h)
        table[f"{l}.{h}"] = {
            "effect": z["changed"] / z["n"],
            "z_D": z,
            "q_D": patch(D, f"blocks.{l}.attn.hook_q", l, h),
            "q_S": patch(S, f"blocks.{l}.attn.hook_q", l, h),
        }
    cands = [k for k, v in table.items() if v["effect"] >= EFFECT_MIN]
    best = max((table[k]["q_D"]["classes"].get("route", 0) for k in cands), default=None)
    top = [k for k in cands if table[k]["q_D"]["classes"].get("route", 0) == best]
    declared = top[0] if len(top) == 1 else None

    # attention, unpatched, at the answer position
    with torch.no_grad():
        _, cache = tl.run_with_cache(toks(xs))
    argmax_key = {}
    for l, h in heads:
        pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h, pos]  # [batch, key]
        argmax_key[f"{l}.{h}"] = pat.argmax(-1).tolist()
    route_map = None
    if declared is not None:
        l, h = map(int, declared.split("."))
        pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h, pos]
        route_map = {}
        for c in sorted({x[-1] for x in xs}):
            rows = pat[[i for i, x in enumerate(xs) if x[-1] == c]]
            hit = [k for k in range(rows.shape[1]) if bool((rows[:, k] >= ATTN_MIN).all())]
            route_map[c] = hit[0] if len(hit) == 1 else None

    res = {"name": name, "pairs_D": len(D), "pairs_S": len(S), "candidates": cands, "declared_route_head": declared,
           "route_map": route_map, "per_head": table, "argmax_key_at_answer": argmax_key}
    (HERE / "out" / f"{name}.identification.json").write_text(json.dumps(res, indent=1) + "\n")
    print({k: res[k] for k in ("name", "pairs_D", "pairs_S", "candidates", "declared_route_head", "route_map")})


if __name__ == "__main__":
    main(sys.argv[1])
