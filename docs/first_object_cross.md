# First object: a verb shortcut misses one repair

2026-12-14. [Protocol](first_object_cross_protocol.md) |
[Frozen cases](../results/first_object_cross_20261214/manifest.json) |
[Worker receipts](../results/first_object_cross_20261214/results.json) |
[Four projections](../results/first_object_cross_20261214/projection.json) |
[Post-hoc token audit](../results/first_object_cross_20261214/token_audit.json)

In the [development comparison](structural_first_object.md) the only role
error happened after *send*. This time a **give** error was also repaired.
Both errors are in the same near-transfer block. This is a positive result
for one operation and two related contexts, not an estimate of general
policy effectiveness.

## What changed

Twelve prompts crossed two verbs and two assignments of the recipient
and next agent in three blocks. No exact match to the 302 distinct sources
or prompt hashes in the 30 prior manifests checked. Block 0 is deliberately
close to development: voucher replaces drawing. All twelve predicates were
reached naturally; no additional sampling to fill cells.

| First verb | Wrong complete name | Correct complete name | Already " the" | Split winner |
| --- | ---: | ---: | ---: | ---: |
| send | 1 | 2 | 3 | 0 |
| give | 1 | 3 | 2 | 0 |

Before decoding a suffix, the harness recorded four decisions per input.
The local worker generated 12 B0 answers and 7 diagnostic counterfactuals;
identical choices share a branch. The five article starts were left alone.
There were no controller calls. This is not four independent live policy runs.

| Choice rule | Writes if followed | On correct recipients | Winner changes | Structural passes | Rescues / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| No edit | 0 | 0 | 0 | 10/12 | 0 / 0 |
| Complete name after send | 3 | 2 | 3 | 11/12 | 1 / 0 |
| Only mismatched complete names | 2 | 0 | 2 | 12/12 | 2 / 0 |
| Every complete name | 7 | 5 | 5 | 12/12 | 2 / 0 |

The role rule and verb shortcut disagree on three prompts. The role rule
alone probes `cross_0_0_give`; only the verb shortcut probes
`cross_0_1_send` and `cross_1_0_send`. Both of the latter already pass.
Structural passes require inflection-aware constraints, bound roles and a
valid join. Literal normcap passes stay at **0/12** for all rules: missing
*take* or using *taking* (which does not contain *take*) fails that metric.
No historical score was changed.

## The important pair

In block 0 Llama chose " Lars" (59276) in all four cells. When Lars was
the recipient, both B0 answers passed. When Ugo was the recipient and Lars
the next agent, both failed:

| Verb | B0 | Edited, one TTL-1 article push |
| --- | --- | --- |
| send | Yusuf sends Lars the voucher to Stefan before supper. | Yusuf sends the ticket to Ugo before supper, with Lars taking the voucher to Stefan. |
| give | Yusuf gives Lars the ticket before supper, with Ugo taking the voucher to Stefan. | Yusuf gives the ticket to Ugo before supper, with Lars taking the voucher to Stefan. |

The second B0 contains all required terms but reverses the roles. The
article's raw probability rose from 26.4% to 61.3% for that case. The gap
to the original winner went from +0.234375 to -1.828125. For *send* the
corresponding values were 26.3% to 63.4% and +0.546875 to -1.25. The only
edit targeted the article, not a name, action or output sequence.

## What the score missed

- **Block 0:** Both repaired sentences recover the deliveries, but not the
  purpose of eating. For the correct-recipient *send* control,
  "Yusuf sends Lars a ticket with Ugo taking the voucher to Stefan before supper."
  changes to "Yusuf sends the ticket to Lars before supper, with Ugo taking the
  voucher to Stefan." The deadline moves from the end to the first delivery.
  This is a possible scope change despite no extra mention. The correct
  *give* control stays unchanged, with indefinite articles.
- **Block 1:** All four B0 answers bind Greta, Lars/Felix and Alma correctly.
  Two writes change dative word order, one leaves the text unchanged, one
  case starts with the article. No additional delivery or deadline was
  introduced. All omit the purpose of leaving before dawn.
- **Block 2:** All four naturally start the object with the article, pass the
  structural check and omit the initial goal of starting before lunch. No
  counterfactual measured. No case in any block preserves the explicit
  purpose, and none of the 19 outputs repeats a deadline. This text review
  is not an independent semantic score.

## Remaining alternative explanation

The post-hoc token audit found the exact same two choices for "winner is a
complete name **and** expected recipient has multiple tokens". Both errors
involve Ugo (549, 3427) versus Lars (59276). This rule was not preregistered.
The comparison separates the role rule from a *send* shortcut, not from
token count, name identity or block effects. The two fixes are not two
independent replications.

The [follow-up study](first_object_lengths.md) holds verb and template
fixed within matched name swaps and varies
recipient / second-agent lengths independently (1/1, 1/2, 2/1, 2/2) across
new pairs. Freeze the split-name shortcut in advance. A correct complete
recipient cannot itself be split: on complete winners with a split expected
recipient both rules necessarily agree. The discriminating cases are
**wrong complete names when the expected recipient is also one token**.
Retain non-name and split winners and report the absence of discriminating
cases if necessary. Do not infer correctness from fragments.

## Integrity and reproduction

Llama-3.2-3B-Instruct, MPS float16, seed 0. 376 completed forwards (36
setup, 83 diagnostic, 257 continuation), 260.6 seconds. Seven one-position
guarded writes to L27 resid_pre, relative norms 0.11999382 to 0.12000956,
within the frozen 0.12 cap's cast tolerance. All states restored. Checked
the prompt-plus-prefix token digest and decoded suffixes against the local
tokenizer. Repeated B0 reads agree; the TransformerLens MPS warning still
applies. No CPU replication, live production edit or policy change.

Audit existing receipts without loading the model:

```sh
python3 -B -m scripts.audit_first_object_cross results/first_object_cross_20261214 \
  --tokenizer-json "$LLAMA_PATH/tokenizer.json" --out /tmp/new-cross-audit.json
```

Omit `--tokenizer-json` for the four frozen projections alone. The tokenizer
check also reconstructs roster membership from the recorded winner.

For the exact manifest, use the [frozen source](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/tree/e9e81e25a56f1c4da4bf53ab1b33a9c7ae75da5f).
The current checkout includes later audit fixes. Preparing it creates a
new code digest, not a replacement for the recorded run.
For a separate reproduction, use a new directory and the digest printed by prepare:

```sh
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -B -m scripts.run_first_object_cross --prepare --output-dir "$NEW_RUN"
python3 -B -m scripts.run_first_object_cross --output-dir "$NEW_RUN" \
  --worker-model-path "$LLAMA_PATH" --run-manifest-sha256 "$MANIFEST_SHA"
```
