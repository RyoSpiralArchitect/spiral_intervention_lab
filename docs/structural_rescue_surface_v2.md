# What survives rescoring?

The old evaluator could list no missing terms for "giving" yet require
`done()` (literal substring coverage) for success. V2 matches bounded words,
accepts attested action inflections, and still requires the deadline, word cap,
one completed sentence, no banned terms, and passing surface role bindings.
It changes the outcome measure, not the historical prompt or stopping rule.
Unknown bindings are not passes. Neither evaluator establishes semantic
equivalence: e.g. "afterwards" in v4 gen_019 leaves temporal scope questionable.

The [offline audit](../results/structural_rescue_rescore_v2_20261201.json)
retains original case membership, both pass flags, output text, missing terms,
intervention type and hashes of the source manifest, prompt and results.
These are the same outputs, **not** new generations.
The audit rejects an entire input cohort on a failed branch, failed
restoration or selection error, even if its fallback output would pass.
An explicit no-op or a documented no-boundary fallback is not an error.

| Frozen cohort | B0 recorded -> v2 | Controller recorded -> v2 | Interpretation |
| --- | ---: | ---: | --- |
| v3 unscreened pool | 103 -> 114 / 120 | not run | Six surface failures remain in the full pool. |
| v3 selected cases | 0 -> 8 / 12 | 10 -> 12 / 12 | Four retained rescues, six recorded-only rescues. |
| Prior unfiltered holdout | 10 -> 10 / 10 | 10 -> 10 / 10 | Fixed routing caused one regression. No B0 failure to rescue. |
| v4 unscreened pool | 27 -> 28 / 30 | not run | No reselection. |
| v4 selected cases | 0 -> 1 / 3 | 3 -> 3 / 3 | Fixed and both controller arms tie. |

In v3, gen_017 and gen_059 recovered with structural readout pushes; gen_039
and gen_074 used the expected verb. In v4, gen_008 is no longer a rescue,
gen_019 is an expected-verb positive control, and gen_024 is a comma push
followed later by the correct action. This supports testing the structural
channel, not a claim that the controller outperforms the fixed router.
Case IDs are local to a manifest. Do not pool selected cases with their screen.

## Fresh paired comparison

The [frozen manifest](../results/structural_rescue_matched_v1_20261201/manifest.json)
specifies 12 unscreened instances, six each from two preselected difficult
families of the same generator. This is not a new task distribution.
At the first generated `to <roster-name>` boundary, fixed routing, the
controller, and the B1 adviser get the same packet and catalog. No expected
verb, future B0 continuation, or evaluation frames enter recipe construction or
timing. B0 continues without intervention. Edits have TTL one and cap 0.12.
B1 may send a short writing hint at the boundary (context only, not scored);
content-word and size limits are checked without consulting case annotations.
This is a bounded text channel, not an unrestricted prompt baseline.

Count controller-only vs comparator-only passes **separately** on B0 fails
(rescues) and B0 passes (avoided or caused regressions). Report both
comparators, missing boundaries, failed selections, and unstarted cases.
If neither policy rescues a B0 failure, the study cannot support a rescue
advantage. The outcome is descriptive; do not expand N after seeing it.
Provider calls are capped at 24 total (one each for controller/B1 per eligible
case), with no retries. Per-arm usage and worker forwards remain separate.

The [first attempt receipt](../results/structural_rescue_matched_v1_20261201/results.json)
is not a performance result. The [second attempt](../results/structural_rescue_matched_v1_20261213_attempt2/report.md)
cleared the disk gate but stopped during the third B1 continuation on MPS.
B0, fixed and controller each passed the three observed cases. Only one
B1 comparison was valid. Nine cases were never started; no rescue advantage
can be estimated. The six provider calls are spent, not a fresh budget.

The [offline memory replay](../results/structure_b1_cache_replay_20261213/report.md)
subsequently completed the interrupted hinted continuation. This does
not change the original study. For unedited, unscored diagnostic branches
without pre-roll, the v2 runner now requests logits without activation
caching. Normal decoding, active edits, scored branches and trace reads
retain the original cache path.

The [offline B1 presentation comparison](../results/structure_b1_formats_20261213/report.md)
reused the two validated hints at their recorded boundaries. None of
six formats beat the original. In the late-boundary case, generated
advice passed the surface judge even though B0 needed only a period.
These are separate diagnostics, not additional valid live pairs.

The invocation below documents the frozen protocol, not a resume command.
Do not rerun into either attempt directory or silently repeat paid calls.
The hash belongs to the archived source, not the current checkout. The
current runner also supports an independent syntax gate from #51, which
is deliberately disallowed in the matched profile. Any implementation
change requires a new manifest, even with the same cases.

```sh
runner=SpiralInterventionLab.examples.structural_rescue_benchmark_v2
ckpt=results/structural_rescue_heldout_v1_retry2/manifest.json
out=results/structural_rescue_matched_v1_20261213_attempt2
python3 -m "$runner" --structure-only --prepare --output-dir "$out" --checkpoint-manifest "$ckpt"
# Require the original manifest hash, including the scorer and runner implementation.
python3 -m "$runner" --structure-only --run --output-dir "$out" --checkpoint-manifest "$ckpt" \
  --worker-model-path "$LOCAL_LLAMA_3B" \
  --manifest-sha256 7e88641b1d0e97010787fc3a3038dc416c84a44519f3b481e60faf2cca864cf7
```
