# Spend one write early, or wait for taking?

2027-01-01 JST. [Frozen protocol](natural_write_timing_protocol.md) |
[Inputs](../results/natural_write_timing_20270101/manifest.json) |
[Raw paths](../results/natural_write_timing_20270101/results.json) |
[Verified comparisons](../results/natural_write_timing_20270101/projection.json)

**Both timings repaired the same three structural failures. Waiting
changed fewer sentences with the same number of writes.** The worker reached
both windows on all 24 new prompts without any supplied output prefix.
There was no winner on the primary late-minus-early comparison: 24
both pass, 0 early only, 0 late only, 0 both fail. This is a ceiling
on this set, not evidence that the two policies are equivalent.

| All 24 inputs | B0 | First object | After taking |
| --- | ---: | ---: | ---: |
| Joint structural passes | 21 | 24 | 24 |
| Gains / losses vs B0 | n/a | 3 / 0 | 3 / 0 |
| Possessives of the second item | 3 | 0 | 0 |
| Both roles bound | 21 | 24 | 24 |
| Join passed / failed / unknown | 21 / 0 / 3 | 24 / 0 / 0 | 24 / 0 / 0 |
| Literal normcap_v2 passes | 0 | 0 | 0 |
| Purpose marker / exactly one deadline | 0 / 24 | 0 / 24 | 0 / 24 |
| Writes / missed windows | n/a | 24 / 0 | 24 / 0 |
| Article already winning before the write | n/a | 16 | 21 |
| Changed winner / changed output vs B0 | n/a | 8 / 8 | 3 / 3 |
| Already-passing B0 sentences changed | n/a | 5 | 0 |

Both timings gained **12.5 percentage points** over B0. All three
gains were in the Yusuf/ticket block (9 to 12 of 12); Wanda/letter
already passed 12/12. Badge went from 5 to 8 of 8. Voucher and permit
each stayed at 8/8. Send went from 11 to 12 of 12, give from 10 to 12.
These are different cuts of the same 24 prompts in eight matched
triplets. No missing-window fallback was exercised by this worker.

## What actually changed

Example: timing_0_1_give_badge (leading output space omitted).

> Source: In order to eat before supper, Yusuf should give the ticket to Felix, with Boris taking the badge to Stefan.
>
> B0: Yusuf gives Felix a ticket before supper, with Boris taking Stefan's badge.
>
> Early: Yusuf gives the ticket to Felix before supper, with Boris taking the badge to Stefan.
>
> Late: Yusuf gives Felix a ticket before supper, with Boris taking the badge to Stefan.

In all three failures the checker marked an incomplete **take** frame,
not a wrong first recipient. It could not assess the clause join until
both roles were bound; these were not three failed joins. Each late
change replaced "Stefan's badge" with "the badge to Stefan" and
left every other character intact. The early write instead displaced
a correct first recipient token. It changed
"[name] a ticket" to "the ticket to [name]" in eight cases; in the
three failing ones it also repaired the second delivery. All other
early changes kept the existing structural pass.

Smaller changes do not imply better meaning. Late retained the indefinite
"a ticket" in those eight outputs, whereas early restored the source's
definite article. In timing_0_1_send_voucher, early also moved "before
supper" from sentence end to before ", with Boris taking ...". The
deadline was sentence-final in five B0 and late answers, four early
answers. Every output mentioned it once, but scope is not established.
No answer kept the explicit purpose of eating or leaving.

The [task](../SpiralInterventionLab/tasks/structural_rescue.py#L68)
forbids "in order to" and "should" and does not require the purpose
verb. Avoiding those exact phrases follows the instructions. But all
96 recorded outputs start with the agent and "sends" or "gives", with
no alternative expression of the source's recommendation. This loss
was already present in B0, not introduced by either write. The
structural checker accepts inflected actions; the literal task does not
accept "taking" as the required word "take". Neither is a meaning judgment.

## The gap was not a cutoff

Post hoc, inspect the three natural late rescues. The margin is the
logit of " the" minus the logit of the fixed unedited winner " Stefan"
at the same generated prefix. The winning token was checked against
the **whole** vocabulary, not just this contrast.

| First verb and recipient | Before | After | Change | Article rank |
| --- | ---: | ---: | ---: | ---: |
| give Boris | -1.359375 | +0.859375 | +2.218750 | 3 to 1 |
| send Felix | -1.046875 | +0.984375 | +2.031250 | 2 to 1 |
| give Felix | -2.078125 | +0.234375 | +2.312500 | 3 to 1 |

The [fixed-prefix study](taking_window.md) had a failed write from
-1.984375 to -0.046875 (noun_0_1_send_permit_dative). The larger
2.078125 deficit here was recoverable. The old separation is not a
portable decision rule. The prompts and prefix conditions differ;
this is not an isolated causal comparison of nouns or names.

## Accounting and limits

One offline Llama-3.2-3B-Instruct MPS float16 run, seed 0, 1810.082 s.
Each timing used a fresh worker and the same original prompt. Early
branched after 3 generated tokens, late after 9 to 13. The two unedited
paths matched token for token on each prompt. The 48 paths yielded
**96** verified outputs (48 unedited, 48 edited), not 96 trials.
The 37 unchanged winners all retained exactly the same suffix IDs.

| Physical forward calls | Setup | Diagnostic | Continuation | Total |
| --- | ---: | ---: | ---: | ---: |
| Early including its own B0 | 72 | 216 | 652 | 940 |
| Late including its own B0 | 289 | 216 | 209 | 714 |
| Both | 361 | 432 | 861 | 1654 |

Later branching duplicates less suffix work in this measurement
harness. This is not a measured online speedup. Each reached window
used one L27 resid_pre last-position normalized article write, TTL 1.
Observed relative norms were 0.11999216 to 0.12000868 early and
0.11998068 to 0.12000753 late at cap 0.12 (cast tolerance 0.002).
No retry, API call, controller decision, or production permission.
TransformerLens warned of possible MPS numerical errors; no CPU
replication. This isolates timing of a fixed direction, not autonomous
intervention, semantic success, or statistical transfer.

The unresolved comparison is **opportunity cost**: all 24 prompts
reached taking and only three allowed a structural gain. A new
prospective test needs plausible missing or unrecoverable late
windows as well as late-repairable cases, without screening on the
worker's actual answers. Keep all misses in the denominator.

## Reproduce the audit

Use the matching local tokenizer, not model generation. Choose a new
file for NEW_AUDIT; the verifier refuses to overwrite an existing one.

~~~sh
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN=results/natural_write_timing_20270101
SHA=fd259166cee8e1e225dca230575242fbd897000426cde2d899b03768960ccf35
python3 -B -m scripts.audit_natural_write_timing "$RUN" \
  --manifest-sha256 "$SHA" --tokenizer-json "$LLAMA_PATH/tokenizer.json" \
  --out "$NEW_AUDIT"
cmp "$NEW_AUDIT" "$RUN/projection.json"
~~~

The pre-generation commit is 46c6139463ffc2c67d2beb62bad962695bed6ef5.
Regenerate only the plan on that revision into a new directory:

~~~sh
python3 -B -m scripts.run_natural_write_timing --prepare \
  --output-dir "$NEW_RUN" --worker-model-path "$LLAMA_PATH"
cmp "$NEW_RUN/manifest.json" "$RUN/manifest.json"
~~~

Only for a separately authorized replication on the frozen code, use
the prepared NEW_RUN and replace --prepare with --run-manifest-sha256
"$SHA". Do not rerun into the archived directory.
