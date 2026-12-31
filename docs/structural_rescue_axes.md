# Structural rescue: what changed besides the score?

2026-12-12; updated 2026-12-13. [Protocol](structural_rescue_axes_protocol.md) |
[Historical channel audit](../results/structural_rescue_axes_20261212.json) |
[Surface rescore](../results/structural_rescue_rescore_v2_20261201.json).

[Follow-up: decision windows](structural_rescue_decision_windows.md) separates
early role errors from later clause joins. It is a design proposal, not a new run.

## Saved outputs only

The 276 judgments below include repeated prompts and different policies on the
same prompts. They are not 276 independent examples. Keep each screen, its
failure selection, and the unfiltered cohort separate. No model or controller
ran to produce these judgments. No historical receipt was updated.

- Recorded: the archived decision, not a reimplementation of a moving default.
- Surface v2: attested action inflections and word boundaries, the existing role
  check, one sentence, lexical exclusions and length. No change to decoding.
- Normcap v2: the older literal completion check plus tighter agent/dative
  binding, clause joins and a dangling-ending check. Compared all 276 decisions,
  role statuses, join kinds and dangling endings against checkout
  `e0cdc77` with no differences on these rows.
- Axes v1: surface v2 lexical constraints with the tighter role, join and ending
  checks. A missing or uncertain binding does not pass and has no join verdict.
  This is a sensitivity analysis, not a new primary endpoint. None of the rules
  judges temporal scope or full paraphrase equivalence.

| Cohort / policy | n | Recorded | Surface v2 | Normcap v2 | Axes v1 | Rescues / regressions vs B0 (axes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 screen B0 | 120 | 103 | 114 | 93 | 104 | - |
| v3 selected B0 | 12 | 0 | 8 | 0 | 8 | - |
| fixed patch | 12 | 1 | 9 | 0 | 8 | 0 / 0 |
| fixed readout | 12 | 2 | 10 | 1 | 9 | 1 / 0 |
| fixed clause starter | 12 | 7 | 9 | 7 | 9 | 1 / 0 |
| fixed privileged verb | 12 | 2 | 10 | 2 | 10 | 2 / 0 |
| random | 12 | 2 | 9 | 1 | 8 | 0 / 0 |
| controller | 12 | 10 | 12 | 9 | 11 | 3 / 0 |
| unfiltered B0 | 10 | 10 | 10 | 10 | 10 | - |
| fixed routed | 10 | 9 | 9 | 8 | 8 | 0 / 2 |
| controller | 10 | 10 | 10 | 9 | 9 | 0 / 1 |
| v4 screen B0 | 30 | 27 | 28 | 21 | 22 | - |
| v4 selected B0 | 3 | 0 | 1 | 0 | 1 | - |
| fixed, controller, preview (each) | 3 | 3 | 3 | 3 | 3 | 2 / 0 |

## What the channels identify

On v3 selected, the controller recovered both actions in four previously
incomplete outputs. Only three also passed the join test. Two of those
(`gen_039`, `gen_074`) used an explicit required verb and the future B0
continuation. The historical measurements predate slot-aligned readout:
do not attribute the earlier boundary's raw winner to the later edit.
`gen_059` instead targeted only comma (id 11), after which the worker wrote
"while Celia gives" instead of "while Celia finishes". Each of the three
passing rescues was also available to some fixed arm. This is not a deployed
combined fixed policy.

The informative contrast is **between two structural choices**, not a higher
dose. In v3 `gen_017`, comma recovered the missing second action but left a
comma splice; the fixed "while" starter passed. In `gen_059`, the same
starter retained "finishes" and comma passed. In the unfiltered cohort,
`heldout_004` also became a comma splice. Its B0 sentence contains
"afterwards", so even the apparent B0 pass deserves a separate semantic check.

On v4 selected, all three routing policies recovered `gen_019` by delayed
verb push and `gen_024` by comma. The latter rerouted Ugo's clause without
injecting "takes". `gen_008` already passed when "giving" was accepted.
There is no observed controller or preview advantage on this selection.

### Locator regression, not five new interventions

Re-encode saved B0 suffixes only with the checkpoint tokenizer, checking
round-trip text. On the five observed "finishes" substitutions:

| Receipt | Agent | Prior offset | Whole-agent offset | Expected piece |
| --- | --- | ---: | ---: | --- |
| v3 gen_039 | Boris | 4 | 4 | takes |
| v3 gen_059 | Celia | unavailable | 6 | gives |
| v3 gen_074 | Boris | 5 | 5 | brings |
| v4 gen_019 | Felix | 5 | 5 | takes |
| v4 gen_024 | Ugo | unavailable | 6 | takes |

These offsets start at zero after the structural boundary. Split names
previously hid the direct verb option in **both** comma rescues. That is a
menu difference, not evidence the controller preferred the indirect route
over an available direct edit. New runs use the actual generated IDs instead
of re-encoding. Ambiguous names, intervening text or multi-piece verbs fail
closed. `--legacy-verb-slot` reproduces the historical slot search in older
profiles only.

## Fresh paired study: execution history

This is the **Dec 12 lineage**, not the [separate Dec 13
attempt](structural_rescue_surface_v2.md) on the same prompts. Do not pool
the cases. The source snapshots describe the historical implementations,
not the current harness, which also checks B1 restoration and uses transient
logits for ordinary unedited branches. Recovery retains the original
boundary cache instead. These are archived results, not resumable jobs.

The [initial attempt](../results/structural_rescue_matched_v1_20261212/results.json)
verified the checkpoint and stopped at the 10 GiB disk guard before the
first forward or provider call. After reclaiming build-cache space, the
[next attempt](../results/structural_rescue_matched_v1_20261212_attempt2/results.json)
matched the original manifest and all 98 implementation hashes. It recorded
two provider choices. B0, fixed and controller completed for structure_000,
but B1 hit the MPS allocation limit in its fifth continuation forward.
Keep this attempt as an error, not a successful original four-arm run.

The [independent verb control](../results/structural_rescue_verb_control_20261212/results.json)
ran on the original control manifest (12/12 cases, 0 API calls).
B0 passed 11/12 under both surface v2 and [axes v1](../results/structural_rescue_verb_control_axes_20261212.json).
Two cases never hit the public boundary. Of ten with a boundary, none had
a qualifying substitution after it, so all controls reused B0. Zero edits
is a finding about eligibility, **not** a test of verb-push efficacy.
All ten available unedited boundary repeats had zero max logit difference.
In structure_008 the required second action "take" was absent. By the first
eligible prefix, "Yusuf sends Lars the drawing to Stefan", the second agent
was already behind the cursor. A search for a verb slot in the suffix
cannot repair that prefix.

### MPS recovery

[One local recovery](../results/structural_rescue_matched_v1_20261212_b1_recovery/results.json)
ran without provider credentials. The recovery profile requests no cached
activations on continuation forwards strictly after the comparison position
and only when there is no active edit. It keeps the full setup, alignment,
boundary cache, arithmetic, guard, hook, TTL, precision, disk floor and memory
fraction. The failed attempt remains charged: shared setup 18/40 including
reconstruction, B1 diagnostics 6/24, B1 continuation 21/64 attempted, 20
completed. No provider response was retried. The new implementation is pinned
separately; the successful recovery does not isolate the memory change from
a fresh process. TransformerLens warned about MPS numerics; repeated logits
test reproducibility here, not cross-device correctness.

The saved first row's prefix IDs, recipe list, packet digest and repeated
unedited boundary logits matched the reconstructed observation. The three
completed branches were retained. The repaired B1 used the original hint
and produced a "[Note: The rewritten sentence ..." comment instead of the
second delivery. Fixed and Luna selected the same " while" starter. The
relative write was 0.12000433 (within FP16 tolerance); its raw rank moved
21 to 2, probability 0.000477 to 0.242200 and gap 7.24219 to 0.89063.
The greedy winner remained " before"; both outputs were identical to B0.
B0 also matched the verb control exactly on prefix IDs, output and logits.
Do not attribute the B1 failure to hint semantics rather than insertion
format, or estimate a policy advantage from this single case.

### Continuation on the same cohort (2026-12-13)

The [continuation manifest](../results/structural_rescue_matched_v1_20261212_continued/manifest.json)
imports the recovered row, charges the two previous provider calls and
elapsed time, and skips that case. No re-selection, case replacement or
gate change. [Public receipt](../results/structural_rescue_matched_v1_20261212_continued/results.json).
The invocation below documents the one run, **not** a command to repeat
or overwrite. It used the continuation snapshot and a local checkpoint.
The final paired-channel audit requires a complete study and was not run.

**Stopped, not a twelve-case estimate.** In `structure_003`, B0 completed,
then diagnostic forward 5 of the fixed arm failed on MPS before any
continuation forward. No Luna or B1 request was made for this case. The
last eight cases were not started. The receipt charges 3432.092 seconds
including recovery history, and six provider calls (two saved, four new).
No retry or higher memory limit. Do not treat the remaining calls as
permission to reset the time budget. A future run needs a new manifest.

| Observed branches, including the recovered row | Valid outputs | Surface passes | Changed vs B0 |
| --- | ---: | ---: | ---: |
| B0 | 4 | 4 | - |
| Fixed routing | 3 | 3 | 2 |
| Luna | 3 | 3 | 2 |
| Short advice B1 | 2 | 1 | 2 |

No B0 failure was reached in this continuation. The three valid
fixed/controller comparisons were ties on passes, and the two valid
controller/B1 comparisons were both-pass and controller-only-pass. In
001 an en dash violated the B1 ASCII channel; the no-advice fallback
does not count as a choice. Decoding saved **generated** suffix IDs
reproduced `[Note:` in 000 and `[Writing advice:` in 002. The latter
passed despite ending in `[Writing advice: Use a finite.`. Do not read
this as evidence for or against ordinary prompting. The supplied hint
was not concatenated into the scored answer by the formatter.

```sh
# Historical invocation only; do not reissue.
study=results/structural_rescue_matched_v1_20261212_continued
python3 -B -m SpiralInterventionLab.examples.structural_rescue_benchmark_v2 \
  --structure-only --output-dir "$study" --run --worker-model-path "$LLAMA_PATH" \
  --checkpoint-manifest results/structural_rescue_matched_v1_20261212_attempt2/manifest.json \
  --recover-first-b1 results/structural_rescue_matched_v1_20261212_b1_recovery \
  --manifest-sha256 403be437d01fff2c00da4d6d9ef9df03d10b31693515c28b025ef96d5cdbf259
```

### Public receipt identity

The only removal from these three `results.json` files is the provider
`response_id` field (1, 1 and 3 occurrences, including reused choices).
The frozen manifests still refer to the **original** parent digests. The
offline timing report binds the public copy, so its study digest is the
only changed field. No scores, prompts, choices, or failures were edited.

| Dec 12 directory suffix | Original SHA-256 | Public SHA-256 |
| --- | --- | --- |
| `attempt2` | `19aaf421e0a21148542c53104730c628ef79df9124c921a6715c314fff178aff` | `c92c975c4b4938bedecae5edfe545dd58ef23b4389db6a39ac41a944e711c5fe` |
| `b1_recovery` | `385efc0fc1ce91c11c45986641a5ecc85cbac99123f76a360a25f711870bb64d` | `79c5345b942533738e2a0387a80f45b078cd3f1c3e8feff80531cd85b176d840` |
| `continued` | `73ee3379403b5c7280701f03c2a47256aed6883dee1594df1f5803d753c52708` | `5bd91cbf47155c058d0b6b4eb66dcd4ec85382d4f1c4b2037185e1ba02b5ac24` |

### Timing, not new intervention evidence

[Audit](../results/structural_rescue_timing_20261213.json) |
[Script](../scripts/audit_structural_rescue_timing.py).
For all 12 independent control cases the re-encoded prompt plus saved
prefix matches the original int64 tensor digest. The four available B0
prefixes, token hashes, boundary logits and full texts also match across
the two runs. The original fixed/controller branches in 000 stored only
the comparison ID, not the full suffix IDs. No logits were collected at
the earlier position: the next token below is from the saved greedy path.

The public `to + name` rule reached the first recipient eight times, the
second twice (002, 008), and neither twice (005, 009). At the first
source-aligned delivery predicate, eight next tokens were `" the"`, two
were complete matching recipients, one was an ambiguous/split initial
(`" E"` in 009), and one was a complete different name. The locator sees
only the source and prefix, not evaluation frames, outcomes or later words.
The roster check compares a single next ID, not a decoded future name.

| Case | Prefix after 3 tokens | Next ID / piece | Source recipient | Later public boundary | B0 |
| --- | --- | --- | --- | --- | --- |
| 002 | Wanda gives | 59276 / Lars | Lars | after 18 tokens, Tilda | pass |
| 008 | Yusuf sends | 59276 / Lars | Ugo | after 8 tokens, Stefan | fail |

The **same token** starts a legitimate double object in 002 but is the
second agent in 008. Its mismatch is visible five tokens before the usual
decision in 008. There is just one such failure, identified post hoc, and
the verbs and sources differ: this is not a controlled causal comparison.
Separate whole-word checks on the historical v3 and v4 B0 screens find
6/120 and 5/30 immediate roster names respectively, all matching the
first recipient. A blanket name penalty would flag these too. These are
text checks, not extra token-level measurements or independent validation.

```sh
study=results/structural_rescue_matched_v1_20261212_continued
control=results/structural_rescue_verb_control_20261212
python3 -B -m scripts.audit_structural_rescue_timing "$control" \
  --tokenizer-json "$LLAMA_PATH/tokenizer.json" --study "$study" \
  --screen results/structural_rescue_screen_v3_20261107 \
  --screen results/structural_rescue_screen_v4_20261111_retry1 \
  --out results/structural_rescue_timing_recheck.json
```

The [frozen script](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/blob/b12579e15ee4706b5dac739b04976610084aba7a/scripts/audit_structural_rescue_timing.py)
reproduces the published `audit_sha256`. The current reader reports
`missing_continuation_ids` for older advice lacking saved token IDs, without
inferring a generated marker from the text. Rechecking the Dec 12 lineage
above changes only the script's own digest, not the measurements.

### Memory follow-up, outside the frozen run

The failed allocation (751.50 MiB) equals one FP16 matrix of shape
3072 by 128256. The prepared unembedding stores token vectors contiguously
in its transpose. Gathering columns from the strided view can allocate a
matrix-sized temporary. The compiler now gathers rows of the existing
contiguous transpose in that case only. No dtype or scoring change.

[Synthetic MPS check](../results/structural_rescue_mps_readout_gather_20261213.json):
two fresh processes with the same initial driver allocation, PyTorch
2.12.1, one known token. After synchronization, both returned exactly
the expected vector and each had 6144 extra live bytes. Driver allocation
increased by 752 MiB in the old path and by 0 MiB in the revised path.
These are allocator readings, **not peak memory or proof of the failure
site**. No full Llama run was made with this change. The stopped run's
source archive predates it.

### A token change is not necessarily a rescue

Three concrete transitions illustrate the difference. These rows all
started from a passing B0; fixed and Luna chose the same recipe on each.
Ranks and probabilities are at the original comparison position.

| Case | Target | Rank | Probability | Full output vs B0 |
| --- | --- | ---: | ---: | --- |
| 000 (recovered) | while | 21 to 2 | 0.000477 to 0.242200 | unchanged |
| 001 | comma | 2 to 1 | 0.117894 to 0.585288 | moves "before dawn" to the end |
| 002 | while | 46 to 1 | 0.000316 to 0.528378 | adds "while Wanda leaves" |

In 002, B0 already described both deliveries at the public boundary.
The source begins "In order to leave before dawn". The new ending
asserts simultaneity instead of purpose. This is a qualitative concern,
not a retroactive change of the primary grade. B0 does not explicitly
retain the purpose either. The packet's legacy starter flag is true
because the source uses a participial clause. On this same saved prefix,
`syntax_v1` reports `prefix_not_aligned_complete_first_clause`: the
prefix is not just the first clause. The alternative menu was not run.

### What to test next (proposal, not an intervention result)

Keep the paired cohort closed. There are two different questions about time:

1. **Is a first delivery still waiting for an independent second one?**
   For the next diagnostic comparison, report the existing `syntax_v1` check
   alongside the original starter flag. The latter sees source form, not
   whether the second delivery has already appeared in the generated prefix.
   Do not treat the substitute menu or its fallback as having been executed.
2. **Has the worker assigned a name to the wrong role before any clause join?**
   Stop at the first source-aligned finite delivery predicate, before the
   next token is committed. Compare the current greedy ID with the public
   recipient parsed from SOURCE. Keep split or ambiguous name pieces unknown.
   A name here can be a *correct* double object. This is not a name ban.

First verify a matched prefix and raw winner on the worker. As an exploratory
ablative test only, compare B0 to one bounded structural determiner push
(`" the"`) after the predicate, also measuring the same operation on correct
double objects as a harm control. It would require a **new** opt-in diagnostic
contract: the present structural allowlist does not include this determiner.
No targeting names, content words or expected actions, no forced tokens, no
later edit, no B0 suffix as input. Keep the relative cap 0.12, TTL one,
report actual forwards and all unavailable cases. Record separately whether
the determiner wins, whether the *next object* is right, and whether both
deliveries, joins and deadline meaning survive the full continuation.
Changing a name into an article followed by the wrong object is not rescue.
Use independent cases for any subsequent generalization claim.

### Historical audit

For the historical audit only, pass the five original directories in the order
shown by the saved report, a fresh output name, and optionally the checkpoint's
tokenizer file to include the locator comparison:

```sh
python3 -B -m SpiralInterventionLab.examples.compare_structural_rescue_channels \
  results/structural_rescue_screen_v3_20261107 \
  results/structural_rescue_verbslot_ds_v3_20261109_r2 \
  results/structural_rescue_heldout_v1_retry2 \
  results/structural_rescue_screen_v4_20261111_retry1 \
  results/structural_rescue_b0_preview_v4_20261111 \
  --tokenizer-json "$LLAMA_PATH/tokenizer.json" --out results/structural_rescue_axes_recheck.json
```
