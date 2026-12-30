"""Rebuild an exported model in TransformerLens, check it, and save the instrument's weights file (.venv/tl).

  .venv/tl/bin/python -I experiment/convert.py {registered,selftest}

Checks:
  C3  TransformerLens = Tracr on every input: decoded answers at every non-BOS position, and every attention and
      MLP output within 1e-4.
  C4  from the weights alone: the heads with a nonzero W_Q, per layer.
Writes experiment/out/<name>.tl.pt: config kwargs, state dict and token encodings. **No residual labels**: the converter
reads them (to build the unembedding), the instrument never does.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tl_load import build, decode, encode, shim  # noqa: E402
from transformer_lens.utilities.tracr import (  # noqa: E402
    make_tracr_transformer_bridge_config,
    make_tracr_transformer_bridge_state_dict,
)

CFG_FIELDS = ["n_layers", "d_model", "d_head", "n_ctx", "d_vocab", "d_vocab_out", "d_mlp", "n_heads", "act_fn",
              "attention_dir", "normalization_type"]


def main(name: str) -> None:
    stem = HERE / "out" / name
    tl, m = build(stem)
    ref = np.load(stem.with_suffix(".ref.npz"))
    xs = m.meta["inputs"]
    n_dec = n_layer = 0
    worst = 0.0
    for i, x in enumerate(xs):
        x = [eval(t) for t in x]
        with torch.no_grad():
            logits, cache = tl.run_with_cache(encode(m, x), return_type="logits")
        want = [eval(t) for t in ref[f"decoded_{i}"]]
        n_dec += decode(m, logits)[1:] == want[1:]
        ok = True
        for layer in range(tl.cfg.n_layers):
            for j, hook in ((2 * layer, f"blocks.{layer}.attn.hook_out"), (2 * layer + 1, f"blocks.{layer}.mlp.hook_out")):
                d = float(np.abs(cache[hook][0].numpy() - ref[f"layer_{i}_{j}"]).max())
                worst = max(worst, d)
                ok &= d < 1e-4
        n_layer += ok

    sd = make_tracr_transformer_bridge_state_dict(m, m.meta["output_label"])
    cfg = make_tracr_transformer_bridge_config(m)
    dh = cfg.d_head
    nonzero_q = {
        layer: [h for h in range(cfg.n_heads) if sd[f"layers.{layer}.attn.q.weight"][h * dh:(h + 1) * dh].abs().sum() > 0]
        for layer in range(cfg.n_layers)
    }
    torch.save(
        {
            "cfg": {k: getattr(cfg, k) for k in CFG_FIELDS},
            "state_dict": sd,
            "input_encoding_map": dict(m.input_encoder.encoding_map),
            "output_encoding_map": dict(m.output_encoder.encoding_map),
        },
        stem.with_suffix(".tl.pt"),
    )
    res = {"name": name, "inputs": len(xs), "C3_decoded_agree": n_dec, "C3_layers_agree_1e-4": n_layer,
           "C3_max_abs_diff": worst, "C4_heads_with_nonzero_WQ": nonzero_q}
    (HERE / "out" / f"{name}.checks34.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res)


if __name__ == "__main__":
    main(sys.argv[1])
