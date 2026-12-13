# Replaying the interrupted B1 branch without a provider

**Resource diagnostic, not a new efficacy observation.** The original
[structure_002 B1 failure](../structural_rescue_matched_v1_20261213_attempt2/report.md)
remains in the original cohort. This [separate replay](results.json)
used the stored validated hint, zero provider calls and no new cases.

The local Llama-3.2-3B-Instruct worker reproduced the recorded 117-token
prefix, greedy B0 text and both B0 logits hashes. The wrapped hint added
22 tokens. The unedited simulation completed all seven continuation
forwards, including length 146, the estimated length at the original failure.
All three stages restored the original context. The 34 metered forwards
were 20 shared setup, 3 B0, 10 B1 and 1 full-cache reference.

| Same 139-token hinted input | Full cache | Transient logits |
| --- | ---: | ---: |
| Allocated tensor bytes | 9,505,410,816 | 8,476,151,552 |
| Returned activation elements | 272,252,211 | 0 |

The reduction at that boundary was **981.58 MiB (10.83%)**. The two
transient repeat logits hashes exactly matched the full-cache reference.
These are synchronized MPS snapshots immediately after each forward,
while the result is live, not allocator high-water marks. Driver-reserved
bytes are recorded separately. The full-cache reference ran once at the
same boundary, not for the whole continuation. The previous live OOM
occurred in a different session under different host load. This does not
prove a unique OOM cause, peak savings, CPU agreement or a speedup.

The worker generated `[Writing advice: Use a finite.` after the prefix.
The format imitation problem remains. No score is backfilled.

## Input identity for subsequent replays

The interrupted run and the [first replay at b6caff7](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/tree/b6caff7131117b518c0057163b89675b251eeca7)
did not store the hinted input hash for structure_002. Neither receipt
has been modified. A tokenizer-only reconstruction used the checkpoint's
verified `tokenizer.json`, separately encoding the prompt, generated prefix
and `\n[Writing advice: <stored hint>]\n` without special tokens. The
concatenated IDs (little-endian int64) reproduced the recorded 104-token
and 123-token hashes for structure_000 and the 117-token pre-hint hash for
structure_002. The **reconstructed**, not originally observed, 139-token
SHA-256 is `f9013bfbafd108361cd26410cbd1e03d4fa7dde756441bfc90ae5538df25e600`.
New replays record the first actual input of both B1 and the full-cache
reference in `hinted_inputs` and stop before inference on a mismatch.

## Reproduce separately

From the repository root, use an unused directory. The script verifies
the public source receipt, original manifest and local checkpoint hashes.
It retains the original MPS FP16, 0.7 memory fraction and 10 GiB disk
floor. The diagnostic has its own 900-second budget. It never constructs
a provider client.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -B -m scripts.replay_structure_b1_cache \
  --worker-model-path "$LOCAL_LLAMA_3B" --output-dir "$NEW_DIAGNOSTIC_DIR"
```

Receipt SHA-256: `08ce46850cdd8a0b2b22eb59277414e6ca7fec46732495731cc0d90a16e1641c`.
