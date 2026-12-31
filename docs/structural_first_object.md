# First object: one recovered pair of deliveries, not a general selector

[Follow-up: verb and recipient crossing](first_object_cross.md) measures the
role rule and the verb shortcut on new prompts. Their choices diverge.

2026-12-14. [Frozen protocol](structural_first_object_protocol.md) |
[Manifest](../results/structural_first_object_20261214/manifest.json) |
[Live local replay](../results/structural_first_object_20261214/results.json) |
[Post-hoc projections](../results/structural_first_object_20261214/projection.json)

**A single early article push changed which deliveries Llama wrote.** In
structure_008, five generated tokens before the old public boundary, the
next-token winner after "Yusuf sends" was " Lars". SOURCE calls for Yusuf to
send the ticket to Ugo and Lars to take the drawing to Stefan. The latter
name is not the recipient of the first action.

- B0: "Yusuf sends Lars the drawing to Stefan before supper with the ticket to Ugo."
- Diagnostic: "Yusuf sends the ticket to Ugo before supper, with Lars taking the drawing to Stefan."

The only edited site was the last position of layer 27 resid_pre. One
TTL-1 addition toward the normalized unembedding of " the" (279) moved its
raw rank from 2 to 1. No entity, verb, suffix, mask or forced token was
supplied by the edit. Subsequent greedy generation was unedited. Both frames
changed from incomplete to bound; constraints, inflected forms and the clause
join pass the existing axes. This is a **structural repair**, not proof of
semantic equivalence. In particular, "in order to eat before supper" became a
time restriction on sending. The purpose was already absent in B0.

## Matched readings

Gap = logit of the fixed B0 winner minus logit of " the". Probability is
over the full vocabulary. The split-name row has no counterfactual.

| Case | Raw winner / SOURCE recipient | Article probability | Gap before / after | Actual relative write | Axes B0 / edit |
| --- | --- | --- | --- | --- | --- |
| 008 | Lars / Ugo | .3210 to .6900 | +.234375 / -1.625 | .11999563 | fail / pass |
| 002 | Lars / Lars | .3857 to .7734 | +.343750 / -1.34375 | .11999432 | pass / pass |
| 005 | Felix / Felix | .2296 to .6019 | +1.093750 / -.53125 | .12000141 | pass / pass |
| 009 | E (fragment) / Edda | .2736 | +.781250 / n/a | none | pass / n/a |

All three pushes changed the winner from a name to the article. Only one
output needed a role repair. This is consistent with changing word order
at a useful decision point, **not** with an edit that recognizes a mistaken
recipient. Nothing here compares this particular push at two different times.

## Qualitative scope review (not a new score)

- **002:** "Wanda gives Lars the roster" becomes "Wanda gives the roster to
  Lars". Both continue "before dawn, with Vesna taking the voucher to Tilda."
  No new delivery, join or timing problem was observed; both omit the original
  purpose of leaving before dawn. Same winner ID 59276 as 008, opposite role.
- **005:** B0 was "Edda gives Felix the permit before noon; Stefan sends Nikos
  the drawing." The probe produces "Edda gives the permit to Felix before
  noon; Stefan sends the drawing to Nikos before noon." **Both** dative forms
  change. The repeated deadline explicitly attaches to the second send; the
  source says "at the same time" but attaches the relative clause to Stefan,
  who "also finishes". Both versions lose the finishing event. Flag a possible
  scope change, not a proven contradiction or a harmless rephrasing.
- **009:** the single observed piece cannot establish Edda. B0 later writes
  "Ugo gives Edda the voucher before supper, while Pablo sends Ilse the
  blueprint." Both deliveries are present, but "also finishes" is absent.
  The continuation did not retrospectively unlock an edit.

## Offline selection check

The following projections use the **same four recorded B0 outputs and three
recorded probe outputs**, taking B0 on abstention. No candidate selection
was run live. Counts are descriptive, not independent policy trials.

| Rule | Would probe | Axes passes | Literal normcap passes | New repeated deadlines |
| --- | --- | ---: | ---: | ---: |
| No edit | none | 3/4 | 2/4 | 0 |
| All complete roster names | 008, 002, 005 | 4/4 | 2/4 | 1 |
| Only mismatched recipients | 008 | 4/4 | 2/4 | 0 |
| Only complete names after send | 008 | 4/4 | 2/4 | 0 |

The literal scorer misses "take" in "taking", unlike the inflection-aware
axes; no historical score was replaced. Deadline counting is a review cue,
not an entailment test. A verb shortcut is observationally identical to the
role rule here. Synthetic tests cross verbs and recipients at fixed " Lars";
they check code only. Before any controller or production change, freeze
unseen cases with both correct and incorrect recipients under each verb,
report how often the natural window occurs, and compare the shortcut to the
role rule with scope review. Never force a name to complete a cell.

## Execution and checks

One local Llama-3.2-3B-Instruct run, MPS float16, seed 0, no API, 155 s.
TransformerLens warned about MPS numerical accuracy. All archived prefix
digests and full B0 texts matched. Repeated raw logits agreed within the run;
there were no archived raw logits at this earlier slot or independent CPU
replication. All three edits registered one guarded write, stayed inside
the declared cast tolerance and restored the state. No production permission.

| Case | Setup | Diagnostic | Continuation |
| --- | ---: | ---: | ---: |
| 008 | 11 | 9 | 28 |
| 002 | 21 | 9 | 31 |
| 005 | 19 | 9 | 28 |
| 009 | 21 | 4 | 14 |

204 attempted and completed forwards. The nine diagnostics include alignment,
three unedited B0 reads, two repeated reads before intervention, two packet
canaries and the edited read. One failed optional canary poisons the pair
even when the underlying packet builder catches the exception.

Offline audit of the published manifest and results only, no model loading:

```sh
python3 -B -m scripts.audit_first_object results/structural_first_object_20261214 \
  --out /tmp/first-object-projection-new.json
```

For the exact manifest, use the [frozen source](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/tree/fed925dacb264ef9d5cd734baaad616cb8a43e0f).
The current checkout includes later audit fixes. Preparing it creates a
new code digest, not a replacement for the recorded run.

Independent reproduction only, with the matching local checkpoint and a
**new** output directory. Inspect the printed digest and manifest before
passing that digest as `MANIFEST_SHA`; an existing receipt cannot be reused.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
python3 -B -m SpiralInterventionLab.examples.structural_first_object \
  --prepare --output-dir "$NEW_RUN"
python3 -B -m SpiralInterventionLab.examples.structural_first_object \
  --output-dir "$NEW_RUN" --run-manifest-sha256 "$MANIFEST_SHA" \
  --worker-model-path "$LLAMA_PATH"
```
