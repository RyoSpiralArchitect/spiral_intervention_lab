# After taking: can the second delivery still be recovered?

2026-12-16. [Frozen design](taking_window_protocol.md) |
[Inputs](../results/taking_window_20261216/manifest.json) |
[Raw branches](../results/taking_window_20261216/results.json) |
[Verified comparisons](../results/taking_window_20261216/projection.json)

**Yes, at two of the three exact prefixes left unresolved by the
[first-object comparison](first_object_nouns.md).** For both send
assignments the worker changed the next token from Stefan to the article
and completed the correct delivery. For give to Lars, Stefan still won.
The first clause was supplied from the archive and was identical across
each pair. No first-clause edit or post-taking token was supplied.

> Unedited: Yusuf sends the ticket to Jonas before supper, with Lars taking Stefan's badge.
>
> One write: Yusuf sends the ticket to Jonas before supper, with Lars taking the badge to Stefan.

## What differed

The margin below is the raw **logit of " the" minus the logit of
" Stefan"** at the position immediately after taking. A positive value
favors the article over Stefan, not necessarily every other token. The
study separately checked the full-vocabulary greedy winner and the
resulting sentence.

| First clause (abbreviated) | Unedited margin | Edited margin | Change | Delivery repaired |
| --- | ---: | ---: | ---: | --- |
| sends the ticket to Jonas | -0.703 | +0.984 | +1.688 | yes |
| sends the ticket to Lars | -0.563 | +1.125 | +1.688 | yes |
| gives Lars a ticket | -2.656 | -0.531 | +2.125 | no |

The unsuccessful write moved the contrast **more**, not less. Across
the four badge inputs with a name followed by "a ticket", the initial
deficit was 2.266 to 3.016 logits; the push recovered 2.047 to 2.281
logits but none crossed zero. With "the ticket to [name]", two badge
cases already passed and both others were rescued. For give to Lars the
alternative "the ticket to Lars" already passed without a local write,
but that prefix came from a different noun. This does not establish
that a first intervention could get there.

## Matched controls

The same 12 Yusuf prompts were evaluated twice, with two forms of the
first clause. The second agent and the word taking were fixed through
the comparison point. **Each cell is joint structural passes out of four,
before and after one write.** These are 24 conditional comparisons on
12 prompts, not another 24 independently generated answers.

| Second item | the ticket to [name] | [name] a ticket |
| --- | ---: | ---: |
| badge | 2 to 4 | 0 to 0 |
| voucher | 4 to 4 | 0 to 4 |
| permit | 4 to 4 | 0 to 3 |
| All | 10/12 to 12/12 | 0/12 to 7/12 |

Changing the fixed first clause changed the unedited next-token winner
in 10 of 12 prompt pairs. Across both forms, nine of 14 possessives
became explicit destinations with both roles bound. Every switch to
the article yielded a structural rescue here; all 15 unchanged winners
had unchanged output text. There were no structural losses. The two
first-clause forms also vary in length and determiner, so this does not
isolate a causal effect of word order.

| Fixed prefix provenance | Matched suffix checks | Passes before | Passes after |
| --- | ---: | ---: | ---: |
| Previously observed at B0 | 11/11 | 2/11 | 7/11 |
| Previously observed only after first-object write | 9/9 | 7/9 | 9/9 |
| Transferred from a sibling noun | not applicable | 1/4 | 3/4 |

The 20 matched controls all reproduced their archived suffix token IDs
and text before the local write. The four transfers were not scored
against another noun's suffix. The primary three are a subset, not
additional trials. The 10/24 to 19/24 totals **must not** be compared as
a score trend against the prior 14/24 to 21/24: the inputs, selection
and prefix conditioning differ. Literal passes stayed at zero. The
fixed text already contains the deadline; none of the 48 answers kept
the purpose of eating. Neither meaning preservation nor deadline scope
is established.

## Boundaries and next test

One offline Llama-3.2-3B-Instruct MPS float16 run, seed 0, 267.147 s,
389 forwards (216 diagnostic, 173 continuation). All 24 single-position
L27 resid_pre writes used the normalized article direction, TTL 1,
observed relative norms 0.11999567 to 0.12001617 at cap 0.12 with
0.002 cast tolerance. Both branches restored state. All 48 outputs
decoded identically in the tokenizer audit. TransformerLens warned of
possible MPS numerical errors; no CPU replication. No API, controller
or production permission. This tests a local operation, not a live
two-stage policy.

Exploratory: the largest initial deficit among the nine rescues was
1.8125; the smallest among the five remaining failures was 1.984375.
This separation is post hoc. Do not fit an eligibility threshold to it.
Next, freeze an unseen set and compare a single write spent at the
first object versus saved for a naturally reached taking boundary.
Count missing windows, writes, forwards, structural gains and semantic
losses separately. A measured gap here is not a forecast made earlier.

## Reproduction

The reader checks that the saved article probability and its change
agree across branches. The article and recipient logits give an upper
bound on that probability, not an independent reconstruction of the
full-vocabulary softmax.

Audit without generating new continuations (choose a new output file):

~~~sh
PYTHONNOUSERSITE=1 python3 -B -m scripts.audit_taking_window \
  results/taking_window_20261216 --tokenizer-json "$LLAMA_PATH/tokenizer.json" \
  --out "$NEW_AUDIT"
cmp "$NEW_AUDIT" results/taking_window_20261216/projection.json
~~~

For the exact manifest, use the [frozen source](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/tree/1bf9ae41e94734f654fea2ae29f064f56c3bf29d).
The current checkout can audit the saved branches, but it cannot prepare
this historical run. It recomputes the parent length study from source;
the later audit changes trigger `length study changed` before any new
manifest is written. Use the linked revision for both commands below.

For a separately authorized replication on the same frozen checkout:

~~~sh
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -B -m scripts.run_taking_window --prepare \
  --output-dir "$NEW_RUN" --worker-model-path "$LLAMA_PATH"
python3 -B -m scripts.run_taking_window \
  --output-dir "$NEW_RUN" --worker-model-path "$LLAMA_PATH" \
  --run-manifest-sha256 65d3620ba0915dc85c18ec4aea04f1a0c0677cc8b40b7e8c0220d608c8e3f475
~~~
