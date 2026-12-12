# Replaying the interrupted B1 branch without a provider

**Resource diagnostic, not a new efficacy observation.** The original
[structure_002 B1 failure](../structural_rescue_matched_v1_20261213_attempt2/report.md)
remains in the original cohort. This [separate replay](results.json)
used the stored validated hint, zero provider calls and no new cases.

The local Llama-3.2-3B-Instruct worker reproduced the recorded 117-token
prefix, greedy B0 text and both B0 logits hashes. The wrapped hint added
22 tokens. The unedited simulation completed all seven continuation
forwards, including length 146 where the original attempt stopped.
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
