"""Compile a program and export it (runs in .venv/tracr).

  .venv/tracr/bin/python -I experiment/compile_export.py {registered,selftest}

Writes experiment/out/<name>.{params.npz, meta.json, ref.npz} (tracr_export) and
experiment/out/<name>.task.json, the only file besides the TransformerLens weights that the instrument reads: inputs and answers, no labels.
Also runs checks C1 (RASP evaluator = answer key) and C2 (compiled model = answer key) at the last position.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tracr.compiler import compiling  # noqa: E402
from tracr.rasp import rasp  # noqa: E402

import program  # noqa: E402
from tracr_export import export  # noqa: E402


def main(name: str) -> None:
    out = program.build(name)
    xs = program.inputs(name)
    key = [program.answer(name, x) for x in xs]

    c1 = sum(rasp.evaluate(out, x)[-1] == k for x, k in zip(xs, key))
    model = compiling.compile_rasp_to_model(
        out, vocab=program.vocab(name), max_seq_len=program.max_seq_len(name), causal=True, compiler_bos=program.BOS
    )
    c2 = sum(model.apply([program.BOS, *x]).decoded[-1] == k for x, k in zip(xs, key))

    stem = HERE / "out" / name
    export(model, out.label, [[program.BOS, *x] for x in xs], stem)
    task = {"name": name, "bos": program.BOS, "inputs": xs, "answers": key, "answer_position": len(xs[0])}
    stem.with_suffix(".task.json").write_text(json.dumps(task))
    res = {"name": name, "inputs": len(xs), "C1_rasp_eq_key": c1, "C2_compiled_eq_key": c2,
           "layers": int(model.model_config.num_layers), "heads_per_layer": int(model.model_config.num_heads)}
    (HERE / "out" / f"{name}.checks12.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res)


if __name__ == "__main__":
    main(sys.argv[1])
