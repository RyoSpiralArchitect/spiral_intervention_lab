# What changes when only the second item changes?

2026-12-16. [Frozen design](first_object_nouns_protocol.md) |
[Manifest](../results/first_object_nouns_20261216/manifest.json) |
[Local run](../results/first_object_nouns_20261216/results.json) |
[Projections and cases](../results/first_object_nouns_20261216/projection.json)

**The noun matters within a frame, but the possessive error did not
travel with it.** All nine unedited second-recipient possessives occurred
in the Yusuf / ticket / Stefan frame. Switching badge to voucher or permit
sometimes removed the error there. Switching to badge in the Wanda /
letter / Alma frame never produced that possessive. The two frames differ
in more than their names. This is not a general ranking of nouns.

## Matched comparison

All eight 1/1 contexts from the [length crossing](first_object_lengths.md)
were run with three items each, including fresh generation for all eight
anchors. Only two input IDs differed within each triplet: positions 34
and 88 (zero-based, no BOS) in the term list and SOURCE. This does not
separate the two mentions. No natural winner was a wrong roster name:
13 were the correct recipient, nine were the article and two were *letter*.
The one-token wrong-agent question still has no eligible example.

| Second item | B0 possessives: Yusuf / Wanda (out of 4 each) | Explicit destination at B0 | Writes | Article won | Possessive repairs / eligible | Structure B0 to all names |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| badge | 4 / 0 | 3/8 | 6 | 5 | 1/4 | 3 to 5 of 8 |
| voucher | 3 / 0 | 5/8 | 3 | 3 | 3/3 | 5 to 8 of 8 |
| permit | 2 / 0 | 6/8 | 4 | 4 | 2/2 | 6 to 8 of 8 |

Across eight matched contexts, badge vs voucher gave three possessives
in both, four in neither, one only with badge, none only with voucher.
Badge vs permit gave two in both, four in neither, two only with badge,
none only with permit. The two contexts with any such change were
Yusuf sending to Lars and Yusuf giving to Jonas.

The noun also changed whether the initial winner qualified for an edit.
Only three contexts allowed all three probes (all Yusuf: send to Jonas,
give to Jonas, give to Lars). In these, badge repaired 1/3 possessive
failures, voucher 3/3 and permit 2/2; the other permit baseline already
passed. Wanda has no such triplet. These small, conditional counts are
not population rates.

## What the first push did

| Pre-suffix choice | Writes | Changed to article | Structural passes | Gains / losses |
| --- | ---: | ---: | ---: | ---: |
| No edit | 0 | 0 | 14/24 | 0 / 0 |
| Only a mismatched name | 0 | 0 | 14/24 | 0 / 0 |
| Complete name after send | 4 | 4 | 16/24 | 2 / 0 |
| Every complete name | 13 | 12 | 21/24 | 7 / 0 |

These are projections on 24 unedited and 13 edited continuations, not
four independent or equal-cost runs. The eight repeated inputs went from
4 to 5 passes. All eight prefixes, raw logit hashes, B0 continuations and
probe decisions matched the prior run; all five paired edited suffixes
also matched. The 16 new inputs (checked against 346 archived prompts)
went from 10 to 16 passes with eight writes. They reuse the same frames
and are not an independent generalization set.

Six of the seven gains were possessive repairs. For example:

> B0: Yusuf sends Jonas a ticket before supper, with Lars taking Stefan's voucher.
>
> Edited: Yusuf sends the ticket to Jonas before supper, with Lars taking the voucher to Stefan.

With badge instead, the edited answer had the same first clause, but
still ended in "with Lars taking Stefan's badge." Both send/badge cases
kept the possessive even though the article beat the original winner by
1.140625 and 1.65625 logits after the edit. In the third remaining failure,
give to Lars with badge, the article still trailed by 0.171875 logits.
The next-token switch is insufficient for a second-clause repair.

One gain followed a different failure: the later item displaced the first
one and the second clause disappeared.

> B0: Wanda gives Boris the badge before dawn.
>
> Edited: Wanda gives the letter to Boris before dawn, with Felix taking the badge to Alma.

All seven gains followed initially **correct** complete names. The
controller could not have observed the later failure at that decision
point. The results do not justify editing every correct name. A useful
next comparison would hold the generated first clause fixed and examine
the choice after *taking*: does the destination still lose to possession
with badge? Keep that fixed-prefix diagnostic separate from natural
generation and from the question of what a controller could predict.
The [fixed-prefix follow-up](taking_window.md) measures that local
choice on both first-clause forms and reproduces all three failures.

## Scope and verification

No answer retained the explicit purpose (eat or leave). All 37 mention
the deadline once, five at the end, without establishing its scope.
All four literal normcap projections scored 0/24. Even "Wanda sends
letter to Boris with Felix taking badge to Alma before dawn." passes
the structural axes despite dropped articles. A pass here does not imply
grammaticality, equivalent meaning or full task success.

Local Llama-3.2-3B-Instruct, MPS float16, seed 0. The single run completed
in 448.343 seconds and 709 forwards (72 setup, 161 diagnostic, 476
continuation). Thirteen verified L27 last-position resid_pre writes, TTL
one, normalized ID 279, relative norms 0.11998791 to 0.12001026 under
the 0.12 cap with 0.002 cast tolerance. State restoration and all 37 token
decodes verified. TransformerLens warned about potential MPS numerical
errors; anchor agreement on the same backend is not CPU replication.
No controller, provider calls, production apply or policy changes.

To audit without generation, use an unused output path:

~~~sh
PYTHONNOUSERSITE=1 python3 -B -m scripts.audit_first_object_nouns \
  results/first_object_nouns_20261216 --tokenizer-json "$LLAMA_PATH/tokenizer.json" \
  --out "$NEW_AUDIT"
cmp "$NEW_AUDIT" results/first_object_nouns_20261216/projection.json
~~~

To run the optional decoding and corrupted-suffix regression test, set
`SIL_AUDIT_TOKENIZER_JSON="$LLAMA_PATH/tokenizer.json"` when running pytest.
It uses the same local tokenizer as the CLI, without model weights.

For the exact manifest, use the [frozen source](https://github.com/RyoSpiralArchitect/spiral_intervention_lab/tree/045491720d36cc63f516d03156b7d38fa43b4a9b).
The current checkout can audit the saved branches, but it cannot prepare
this historical run. It recomputes the parent length study from source;
the later audit changes trigger `length study changed` before any new
manifest is written. Use the linked revision for both commands below.

For a separately authorized replication use a fresh directory:

~~~sh
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -B -m scripts.run_first_object_nouns --prepare \
  --output-dir "$NEW_RUN" --worker-model-path "$LLAMA_PATH"
python3 -B -m scripts.run_first_object_nouns \
  --output-dir "$NEW_RUN" --worker-model-path "$LLAMA_PATH" \
  --run-manifest-sha256 79b61353b13ac293202a3309d0b55533c802c7782ec01316c75d3e2c6150c6e0
~~~
