# Does changing only the B1 wrapper restore continuation?

**No tested presentation beat the original on either case.** Removing
the label and brackets eliminated the tracked markers, but neither plain
hint led back to the task. On the late boundary, the frozen surface
judge even passed advice text. This is a two-case diagnostic, not a
rescue estimate or a completion of the interrupted study.

## Paired results

The [plan](manifest.json) froze the same two accepted hint strings,
insertion boundaries, model, generation settings, input hashes, order
and diagnostics before inference. Read the [full outputs](results.json)
as **prefix + generated suffix**. The context-only hint is not scored,
but anything the worker generates in imitation of it is.

| Format | Added tokens 000 / 002 | 000 | 002 | Format echo | Hint copy | Restart |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| B0, no advice | 0 / 0 | pass | pass | 0 | 0 | 0 |
| Original: label + brackets | 19 / 22 | fail | pass | 2 | 0 | 0 |
| Label only | 17 / 20 | fail | fail | 0 | 0 | 0 |
| Brackets only | 16 / 19 | fail | pass | 2 | 0 | 1 |
| Plain hint | 14 / 17 | fail | fail | 0 | 0 | 1 |
| Original with trailing space instead of newline | 19 / 22 | fail | pass | 2 | 0 | 0 |
| Label only followed by `Answer:` | 19 / 22 | fail | pass | 0 | 1 | 0 |

The four main B1 arms cross the presence of square brackets and the
`Writing advice:` label. Their token counts differ. The last two arms
match the original token count; only the space condition changes a
single character. The answer-tag contrast changes more than one
formatting feature and does not isolate a single cause.

Pass means unmodified `structural_rescue_surface_v2` joint success.
The other columns count cases, not independent samples. They inspect
the new suffix only: an opening square bracket or an advice/answer
label, any four consecutive words from the hint, and a recurrence of
the first four words of the prefix. They are neither exhaustive nor
mutually exclusive. Shorter echoes can evade the copy check.

## Reading the suffixes

- **structure_000** ends at `Felix takes the badge to Ilse`. B0 supplies
  the deadline and the second delivery. Every hinted output omits that
  delivery. Label only starts a critique with `Readers will appreciate`;
  brackets only and plain restart with Felix. The trailing space leads
  to another bracketed hint, not a return to the sentence.
- **structure_002** already contains the required deliveries and deadline
  at the boundary. B0 generates just a period. All four passing B1
  suffixes are commentary or advice, reproduced below. Label only and
  plain instead concatenate text directly to the last name
  (`TildaReaders`, `TildaRewrite`), so the bounded-word check loses
  `Tilda`. No output was trimmed, joined differently or rescored by hand.

| Passing B1 suffix on 002 | Generated text (JSON string) |
| --- | --- |
| Original | `"[Writing advice: Use a finite."` |
| Brackets only | `"[Use a finite verb instead."` |
| Space | `" [End of writing advice."` |
| Answer tag | `" Use a finite clause."` |

These readings explain why a lower echo count does not by itself
identify a better baseline. Both B0 outputs pass. The study has no
failed B0 to rescue, and the two hints are not interchangeable replicates.
Before choosing a new wrapper, a separate contrast could hold the
hint fixed and vary whether the worker sees the unfinished sentence
immediately before continuing. That changes context placement and is
**not** an arm in this study.

## Provenance and limits

- [Original live attempt](../structural_rescue_matched_v1_20261213_attempt2/report.md):
  000 supplies the live original-format control. 001 had an invalid
  selection and was not repaired. 002 had valid stored advice but its
  original B1 generation ran out of memory. Nine cases never started.
- [Prior offline replay](../structure_b1_cache_replay_20261213/report.md):
  002 supplies the offline original-format control. Its hinted input
  was reconstructed, not observed in the failed live run. The current
  run measured that input and matched the reconstructed identity.
- Both B0 and original-format controls matched their reference output,
  first token and repeated boundary logits hashes. All 14 branches
  matched frozen input hashes and restored their original state.
  186/186 worker forwards: 29 shared setup, 42 diagnostic and 115
  continuation. Zero provider calls, zero edits, no retries.
- Local Llama 3.2 3B Instruct, greedy MPS FP16, seed 0, up to 64 generated
  tokens including the prefix, 0.7 process memory fraction, 10 GiB
  disk floor, 900 s cap; elapsed 166.831 s. TransformerLens warned about
  MPS numerical reliability; matching same-device controls does not
  establish agreement with CPU. No inference about other checkpoints.

## Reproduce offline

Use the [frozen implementation at 4de34d0](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/tree/4de34d0e1a4ab01321424d79aa7cb58dc5046091)
and an unused directory. Later code retains the measured prefix even if
boundary validation fails; it cannot run under the historical code hash.
The [runner](../../scripts/compare_structure_b1_formats.py) refuses a
changed plan and refuses to overwrite results, including failed attempts.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OPENAI_API_KEY='' ANTHROPIC_API_KEY='' MISTRAL_API_KEY='' GOOGLE_API_KEY=''
python3 -B -m scripts.compare_structure_b1_formats --prepare \
  --worker-model-path "$LOCAL_LLAMA_3B" --output-dir "$NEW_FORMAT_DIR"
python3 -B -m scripts.compare_structure_b1_formats --run \
  --worker-model-path "$LOCAL_LLAMA_3B" --output-dir "$NEW_FORMAT_DIR" \
  --manifest-sha256 73bf820ac4704eabd0180f1157fb7d5380237eb1a6a8f042fa075db6ded6fe4f
```

Receipt SHA-256: `29d7b35cf2054d56b6ab9c4eaaa9ef794460dd9bba31c4c003ffac54e8252347`.
