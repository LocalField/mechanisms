# Finding a routing head without the labels

A test of a patching procedure on a transformer whose mechanism is known, because it was compiled by Tracr from the program in
[program.py](program.py).

**The model.** Input `[x1, x2, cue]`, with `x1, x2` in {a, b, c, d} and the cue in {L, R}: 32 inputs. The answer is `x1` for L
and `x2` for R. Layer 0 has four heads:

| head | what it does | affects the output |
|---|---|---|
| `route` | reads the position the cue names | yes |
| `dup` | exactly the same | no |
| `first` | reads the first value | no |
| `prev` | reads the value before the cue | no |

`route` and `dup` attend to the same position on all 32 inputs, so no method that only looks at attention can tell them apart.

**The procedure** ([instrument.py](instrument.py)) reads the weights and the inputs, and never the labels. It patches one head at a
time with values from a second input, whose answer does not occur in the first. Then three outcomes have three different
answers: the head now looks elsewhere (*route*), nothing changed (*null*), or the second input's answer came along (*copy*).

**Results**, with the pass conditions fixed before the run:

| condition | result |
|---|---|
| the head it names is the real one | yes, head 0.0 |
| patching that head's query makes it look where the new cue points | 192 of 192 pairs |
| the same patch with an unchanged cue does nothing | 192 of 192 pairs |
| patching that head's output copies the other input's answer | 192 of 192 pairs |
| patching any other head changes no answer | 0 of 192 changed, for each of the 3 |

A second program (`selftest`, 375 inputs, three cues) was used to develop the procedure. Its real head is at a different
index.

**Limits.** The compiled mechanism is exact and sits in one head. In trained models it is usually spread over several, and
`Identification.lean` proves that patching one head at a time can then find nothing.

## Run it

Tracr and TransformerLens need different versions of NumPy, so there are two environments. Everything runs on a CPU in seconds.

```
uv venv --python 3.11 .venv/tracr && uv pip install --python .venv/tracr -r experiment/requirements-tracr.lock
uv venv --python 3.11 .venv/tl && uv pip install --python .venv/tl --extra-index-url https://download.pytorch.org/whl/cpu -r experiment/requirements-tl.lock

.venv/tracr/bin/python -I experiment/compile_export.py registered
.venv/tl/bin/python -I experiment/convert.py registered
.venv/tl/bin/python -I experiment/instrument.py registered
.venv/tl/bin/python -I experiment/score.py registered
.venv/tl/bin/python -I experiment/export_lean.py
```

The last command rewrites `Mechanisms/Compiled/Weights.lean`. Its header records the hashes of the files it read.
Running all of this again on 30 December 2026 gave the same result files and the same Lean file, byte for byte.
