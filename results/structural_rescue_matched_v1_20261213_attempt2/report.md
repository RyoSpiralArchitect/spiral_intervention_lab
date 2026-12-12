# Structure-only matched comparison, attempt 2

**Stopped on MPS out-of-memory, not complete.** The experiment reached
3 of 12 cases in 2553.399 seconds. No B0 failure was observed, so there
was no rescue opportunity among the three observed cases. Do not treat
the remaining nine as successes or failures. No reattempts were made.

This is a live local Llama-3.2-3B-Instruct (MPS, FP16) and hosted
gpt-5.6-luna experiment. It is not an offline replay of earlier outputs.
The [manifest](manifest.json) is byte-identical to the
[December 1 freeze](../structural_rescue_matched_v1_20261201/manifest.json):
`7e88641b1d0e97010787fc3a3038dc416c84a44519f3b481e60faf2cca864cf7`.
The [first attempt](../structural_rescue_matched_v1_20261201/results.json)
made zero calls. The second attempt passed the 10 GiB free-space gate.
All eight checkpoint file hashes, the 98 bound implementation hashes and
the 145 archived file hashes in the [execution plan](execution_plan.json)
were checked. The dependency versions match the first attempt.

## Paired results

| Case | B0 | Fixed | Controller | B1 | Fixed and controller choice |
| --- | --- | --- | --- | --- | --- |
| structure_000 | pass | pass | pass | fail | while, rank 21 to 2 |
| structure_001 | pass | pass | pass | invalid hint, excluded | comma, rank 2 to 1 |
| structure_002 | pass | pass | pass | OOM, excluded | while, rank 46 to 1 |

Fixed and controller matched on observation hash, recipe ID, and output
on all three. There were zero losses vs B0, and no discordant eligible
fixed/controller scores. Two continuations changed vs B0. Only one case
has a valid four-arm comparison. No inference about relative efficacy
follows from these partial data.

- On [001](structure_001_observation.json), a comma changed the B0
  continuation from "before dawn; Vesna ..." to ", while Vesna ...".
  Both retained the required terms and role bindings. B1 returned a hint
  containing U+2013 in "subject-verb" in place of the ASCII hyphen. The
  validator rejected it. Its unedited fallback passed but was not counted.
- On [002](structure_002_observation.json), the first dative was "gives
  Lars the roster". The rule waited for "to Tilda" in the second clause.
  Both interventions changed the period to " while" and appended "Wanda
  leaves". The original purpose was "In order to leave", not an assertion
  that Wanda leaves. This is a late boundary and a possible semantic
  regression despite the surface pass. Scores were not changed.

## First eligible boundary

At [structure_000](structure_000_observation.json), the prefix was
"Felix takes the badge to Ilse". B0, fixed routing and the controller
had identical prefix and pre-intervention logits hashes. The two selectors
received the same observation and both chose the one-token clause starter
` while` (token 1418). Each had exactly one hook call, with relative write
0.12000433 (nominal cap 0.12, cast tolerance 0.002). No expected verb or
lookahead was offered.

The starter moved from rank 21 to rank 2 (0.0477% to 24.22%). It did not
overtake the leading token. The three restored branches all produced:

> Felix takes the badge to Ilse before lunch, with Henrik sending the roster to Greta.

These are three passes on one case, not three independent observations or
a rescue. The provider recorded a valid controller choice in 7.352 s.
The first three branches used 9 shared setup forwards plus 14, 16 and 16
branch forwards, respectively.

B1 received "Begin with a finite subordinate clause rather than a
comma-linked fragment." The first newly generated token was "[" (58),
and the worker wrote "[Writing advice: Use a more active verb." rather
than completing the rewrite. The generated string is distinct from the
input hint. This failure may reflect the mid-sentence wrapper, not the
quality of natural-language help in general.

## Failure and accounting

The third B1 response passed validation. Its three diagnostic forwards
and six continuation forwards completed. The seventh continuation forward
failed on MPS (12.54 GiB allocated, 12.43 GiB allowed, 876 KiB requested).
The error label "unedited" denotes no internal edit; this was the B1
hint branch, not B0. Its restoration was not verified. No disk guard
failure occurred. During this attempt a separate memory-intensive process
also ran on the host. This is a timing confound, not proof of why the
per-process allocation failed.

The local tokenizer without BOS gives a 22-token wrapped hint on 002.
The estimated B1 starting length is 117 + 22 = 139, and the failing
forward length is approximately 146. The failed branch did not persist
its tensor shape. As a check, the same calculation on 000 (104 + 19)
matches the stored B1 length of 123.

| Work | Calls | Input / output tokens | Worker attempted / completed |
| --- | ---: | ---: | ---: |
| Shared setup | 0 | n/a | 38 / 38 |
| B0 | 0 | n/a | 31 / 31 |
| Fixed | 0 | n/a | 42 / 42 |
| Controller | 3 | 8988 / 500 | 42 / 42 |
| B1 | 3 | 8040 / 356 | 36 / 35 |
| Total | 6 | 17028 / 856 | 189 / 188 |

Counts include the invalid advice and the failed generation. Shared
setup is charged only once above. All 11 completed branches recorded
restoration, including the no-hint fallback. The maximum absolute logit
difference between repeated baselines was zero. All six edited branches
recorded one hook invocation each, within the declared cast tolerance.
The three non-hint arms matched on prefix and unedited logits hashes
within each case. All four arms share the same observation hash per case.

Original receipt SHA-256:
`86a9038f83e66d807226be64922f6ae25078938507f14ddc893b6fcf82994839`.
The public copy replaces only three provider response IDs with `[redacted]`.
Public receipt SHA-256:
`901726ecbb58f049517fd315981e02c1251ca603f0914e2e15764f06f7b9f5b0`.

## Interpretation

The [receipt](results.json) is updated after each branch, not after each
API request. Missing branches are not failures. Use completed eligible
pairs only, and separate B0 failures from B0 passes. A response in the
first case does not establish an advantage for either selector.
TransformerLens emitted a warning about MPS numerical reliability.
Matching repeated MPS logits does not verify agreement with CPU.

Before further provider spending, a useful separate diagnostic is to
replay the recorded B1 hint without any provider and profile activation
cache copies at this length. The runtime clones the full cache on every
forward and also holds a restore snapshot during simulation. These are
memory candidates, not an established cause. Keep the original failure
and any future diagnostic separate. Do not substitute repaired advice,
additional calls or changed code into this cohort.
