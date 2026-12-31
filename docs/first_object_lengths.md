# First object: role versus token count

Frozen 2026-12-15, completed 2026-12-16. [Design and decision rule](first_object_lengths_protocol.md) |
[Inputs](../results/first_object_lengths_20261215/manifest.json) |
[Initial stop](../results/first_object_lengths_20261215/results.json) |
[Completed run](../results/first_object_lengths_20261216/results.json) |
[Verified projections](../results/first_object_lengths_20261216/projection.json)

**No natural one-token-pair mismatch; one downstream repair in that cell.**
With two single-token names, five first-object winners were the correct
recipient and three were the article. None was the second agent. That
leaves zero eligible failures: the primary question remains **untested**,
not a zero success rate. The downstream repair below answers a different
question. No replacement inputs were sampled.

The [earlier comparison](first_object_cross.md) repaired two structures,
but a rule based only on recipient token count would have selected the
same two edits. This study freezes that alternative before generation.
Each of the four ordered length pairs (recipient / next agent) has eight
inputs. Both assignments of the same two names appear with each first
verb. The 32 SOURCE texts and prompt digests are distinct from the 314
archived inputs checked. The tokenizer matched the specified lengths
in all 64 SOURCE name slots, including their leading spaces.

The discriminating event is a wrong, complete name when the expected
recipient is also one token. For the primary comparison that wrong name
must be the next agent. A correct baseline, a fragment, or a different
wrong name is not a failed attempt to rescue that event. Even a successful
repair does not prove that length caused the error: changing name length
also changes identity and may shift positions.

## First launch: stopped before generation

The local Llama checkpoint verified. After model loading the first setup
call failed its **pre-forward** 10 GiB disk check. Zero forward attempts,
zero writes, no B0 or edited text. No scores or policy projections can
be inferred from this receipt. Do not combine it with other launches.
Resource thresholds and model settings are unchanged.

## Completed run

The separately authorized launch used a byte-identical manifest. Local
Llama-3.2-3B-Instruct, MPS float16, seed 0, no API or controller. All 32
first predicates were reached naturally. Each table cell below is ordered
by actual recipient / next-agent length after the role swap.

| Tokens | Correct name | Wrong next agent | Other wrong | Fragment | Article | No window | B0 passes | Mismatch / length passes | All complete names passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/1 | 5 | 0 | 0 | 0 | 3 | 0 | 4/8 | 4/8 | 5/8 |
| 1/2 | 4 | 0 | 0 | 0 | 4 | 0 | 3/8 | 3/8 | 5/8 |
| 2/1 | 0 | 2 | 0 | 2 | 4 | 0 | 4/8 | 5/8 | 5/8 |
| 2/2 | 0 | 0 | 0 | 3 | 5 | 0 | 5/8 | 5/8 | 5/8 |

All 16 non-name initial tokens were ` the`. Five other top IDs were
fragments (` T` or ` U`); later name completion was not available when
choosing. No intervention was measured on those 21 inputs.

| Pre-suffix decision | Writes if followed | On correct names | Changed to article | Structural passes | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0 | 0 | 0 | 16/32 | 0 / 0 |
| Mismatched complete name | 2 | 0 | 2 | 17/32 | 1 / 0 |
| Split recipient and complete winner | 2 | 0 | 2 | 17/32 | 1 / 0 |
| Complete name after send | 6 | 4 | 6 | 19/32 | 3 / 0 |
| Every complete name | 11 | 9 | 8 | 20/32 | 4 / 0 |

The five rules share 32 unedited and 11 edited continuations. They are
not independent policy trials or equal-cost comparisons. The role and
length rules agreed on all 32 decisions. Both selected only two send
cases: `len_0_21_0_send` (Ugo expected, Lars predicted) restored both
deliveries; `len_0_12_1_send` (Tilda expected, Jonas predicted) restored
the ticket to Tilda but still said "taking Stefan's badge". All three
writes that did not change the first token left the whole suffix unchanged.

## What changed later in the sentence

Exploratory reading, not an extra success criterion. In `len_0_11_0_give`,
Jonas and Lars each occupy one token. Both branches start with a correct
first delivery. The issue is who receives the badge:

> B0: Yusuf gives Jonas a ticket before supper, with Lars taking Stefan's badge.
>
> Edited: Yusuf gives the ticket to Jonas before supper, with Lars taking the badge to Stefan.

Possession does not specify a destination. The frozen role checker marks
the former take frame incomplete, not a proven contradictory assignment.
All eight correct complete-name starts in the ticket/badge block produced
"taking Stefan's badge" at B0. Five became article starts; three recovered
the second delivery (the example above, `len_0_12_0_send` and
`len_0_21_1_send`). Thus three of the four gains would be missed by
either narrow rule. The push changes the subsequent trajectory; it does
not establish that the article itself mediates the later repair.

The ticket/badge block went from 1/16 to 5/16 under all complete names;
letter/permit stayed 15/16. The latter block's one failure was a comma
splice, not a role swap. All four gains are in one block. A post-hoc
comparison to the earlier Ugo/Lars block matches four SOURCE strings by
substituting *badge* for *voucher*. The two Lars-recipient baselines passed
with voucher and both failed with badge. This motivates crossing object
nouns with names and roles under a fixed prompt template; it does not
isolate a general effect of possession or license broad intervention.

The [matched second-item follow-up](first_object_nouns.md) re-runs all
eight 1/1 contexts with badge, voucher and permit, distinguishing the
eight repeat inputs from the 16 substitutions.

## Limits and checks

All 43 outputs mention the deadline exactly once. None keeps the explicit
purpose (eat or leave). The deadline appears inside the sentence in
30 outputs and at the end in 13; neither placement guarantees the source
scope. Literal normcap passes remain 0/32 for all five rules; in particular
the common form *taking* does not contain *take*. Structural scores use
the frozen inflection-aware constraints, role binding and joins, not full
meaning preservation.

626.609 seconds, 863 forwards (96 setup, 183 diagnostic, 584 continuation).
Eleven verified single-position L27 resid_pre writes, TTL 1, article ID
279, relative norms 0.11999343 to 0.12000629 within the 0.12 cap and 0.002
cast tolerance. Restoration checks passed. The tokenizer audit rechecked
SOURCE slots, prompt-plus-prefix identities and all 43 decoded outputs.
TransformerLens warned of possible MPS numerical errors; no CPU
replication or production authorization is implied.

## Reproduction

To recheck the completed run without generating or modifying outputs:

~~~sh
PYTHONNOUSERSITE=1 python3 -B -m scripts.audit_first_object_lengths \
  results/first_object_lengths_20261216 --tokenizer-json "$LLAMA_PATH/tokenizer.json" \
  --out /tmp/new-first-object-lengths-audit.json
cmp /tmp/new-first-object-lengths-audit.json results/first_object_lengths_20261216/projection.json
~~~

For the exact manifest, use the [frozen source](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/tree/5240740404650a0eb2f5bbab625c9d668f1d82c3).
The current checkout includes later audit fixes. Preparing it creates a
new code digest, not a replacement for the recorded run.

Use a fresh directory for a separately authorized run. The SHA-256 below
is that of the first manifest, not a digest chosen after inspecting answers.
The runner rejects any difference in the generated and stored manifests.
The audit accepts only the frozen design and a complete receipt.

~~~sh
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -B -m scripts.run_first_object_lengths --prepare \
  --output-dir "$NEW_RUN" --worker-model-path "$LLAMA_PATH"
python3 -B -m scripts.run_first_object_lengths \
  --output-dir "$NEW_RUN" --worker-model-path "$LLAMA_PATH" \
  --run-manifest-sha256 f6c47709d6748f81f01976a58b901db478301152a98649ec876512ee5b092bdc
python3 -B -m scripts.audit_first_object_lengths "$NEW_RUN" \
  --tokenizer-json "$LLAMA_PATH/tokenizer.json" --out "$NEW_RUN/projection.json"
~~~

The analysis without the optional tokenizer argument verifies recorded
observations against the frozen roster, scoring and branch checks, but
does not independently tokenize the prompts or decode the continuations.
