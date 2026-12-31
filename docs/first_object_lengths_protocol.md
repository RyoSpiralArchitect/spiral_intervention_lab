# First-object name length and delivery roles, v1

Frozen design, 2026-12-15. Follow-up to the [verb crossing](first_object_cross.md).
Local diagnostic only. No change to the worker, generation policy, or evaluator.

## Question and design

Can one bounded article push restore both deliveries when the wrong **and**
the expected first recipient are each one token? The primary stratum is
stricter: the mistaken name must be the second agent. Length means the
number of tokens in a leading-space name under the frozen Llama tokenizer.
Check each name in the actual source context, not just in isolation.

| Block | First / last | Name pool A (1 / 2) | Name pool B (1 / 2) | Items | Goal |
| --- | --- | --- | --- | --- | --- |
| 0 | Yusuf / Stefan | Jonas / Ugo | Lars / Tilda | ticket / badge | eat before supper |
| 1 | Wanda / Alma | Boris / Nikos | Felix / Ilse | letter / permit | leave before dawn |

Use the same participial SOURCE template, first action send or give and
second action take. Within each block, independently choose A and B
lengths, then place A as first recipient and B as second agent or reverse
their roles. The header follows SOURCE. This gives 2 blocks x 2 verbs x
2 lengths x 2 lengths x 2 assignments = 32 prompts. Each ordered length
cell has 8 prompts. Run 1/1 pairs first, then mixed pairs, then 2/2.
No replacements, forced names, extra sweeps or selection by B0 outcome.
Block 0 deliberately retains much of the development example. The input
design is balanced, but changing length changes identity and can change
prompt length. The natural winner and whether a mismatch occurs are
outcomes, not independently randomized factors.

## Comparisons fixed before generating a suffix

Use the original first-object observer and the same shared branch harness.
Within the first eight generated tokens, stop at an aligned first finite
predicate and take the raw top ID. An unambiguous complete roster name
allows one diagnostic; a fragment, non-name or missing window does not.
Never infer a completed winner using the suffix. Record all abstentions.

- B0: no probe.
- Role: probe only a complete name different from the parsed recipient.
- Length shortcut (previously post hoc): probe only a complete name when
  the parsed recipient is split. This uses no reference frames or outcomes.
- Controls: every complete name; complete name after send only.

Decisions share the same B0 and at most one edited continuation per input.
They are not independent policy trials. Compare passes, rescues, losses
and selected writes on all 32. Report per-cell counts, distinguishing
missing windows, non-names, split winners, correct recipients, wrong second
agents and other wrong names. Report where role and length differ.

## Primary endpoint and stopping

Among the eight 1/1 inputs, count natural wrong-second-agent winners;
then count those with a failed B0 structure score. A rescue requires such
a failure becoming a pass on the frozen axes with both roles bound, valid
join and constraints, a verified single write, changed winner to the
article and state restoration. Report the numerator and both denominators.
Zero eligible failures means **untested**, not a failed intervention.
At least one rescue answers the existence question, not general efficacy.
Report any other one-token mismatch separately. Check the literal score,
wording, purpose and deadline scope independently of the structural result.

Same checkpoint, local MPS float16, fraction 0.7, seed 0, wall limit 3600 s,
10 GiB free disk floor. Last-layer resid_pre at the last position, ID 279
(" the") normalized readout push, cap 0.12, cast tolerance 0.002, TTL 1.
40 setup / 24 diagnostic / 64 continuation forward attempts total per input
across both arms; 64 generated tokens per answer. No API, production apply,
token masking, additional edits or retries. Retain the first failure, stop
on drift or a resource limit, and do not project an incomplete study.
