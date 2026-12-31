# Decision windows for structural rescue

2026-12-14. Proposal after [the channel and timing audit](structural_rescue_axes.md).
No new generation, provider request, permission, or change to a frozen score.
The original proposal below predates the experiments. [First-object results](structural_first_object.md)
now cover steps 1-2 only; the after-comma and selector comparisons are still proposals.

## Same decision, not new independent cases

The [Dec 12 continuation](../results/structural_rescue_matched_v1_20261212_continued/results.json)
and [Dec 13 attempt](../results/structural_rescue_matched_v1_20261213_attempt2/results.json)
share three completed fixed/controller comparisons. Manifest differences are
implementation hashes and recovery metadata. On 000-002 the observation files
are byte-identical. The prefix IDs, B0 outputs and baseline logit hashes,
controller model, prompt and packet hashes, and chosen commands match.
Fixed and Luna yield identical readouts and texts within and across these
runs. The [receipt test](../SpiralInterventionLab/tests/test_structural_decision_windows.py)
checks these facts, not equality of the B1 hints or outcomes.

| Case | B0 winner | Edited winner | Why a token change is insufficient |
| --- | --- | --- |
| 000 | before | before | A large probability shift did not change the text. |
| 001 | before | comma | Both outputs pass; deadline placement changes. |
| 002 | period | while | Both deliveries were already present. The edit adds "while Wanda leaves". |

Three common contexts, **zero B0 failures**. These comparisons tell us
nothing about which selector is better at repair. In 002 the Dec 12 B1
continuation even passed with a generated advice marker. Evaluate new
suffixes separately from constraints already satisfied by the prefix.

## Two different problems

**A. A role can go wrong before the current boundary.** In the [unfiltered
control](../results/structural_rescue_timing_20261213.json) the only B0
failure, 008, starts "Yusuf sends Lars the drawing to Stefan" rather than
sending the ticket to Ugo. Token 59276 (" Lars") follows the first predicate
at prefix length 3; the public boundary occurs at 8. In 002 the same token
at length 3 is correct: Wanda gives Lars the roster. The verbs differ.
In the older v3/v4 screens, all 6/120 and 5/30 immediate roster names were
correct first recipients after *give*. All eleven missed those screens'
`to <first recipient>` boundary, distinct from the newer `to <any name>`
rule. Neither a name ban nor a *send* rule follows from this one mismatch.

**B. A clause can go wrong even when both deliveries are correct.**
[Post-hoc saved-text audit](../results/structural_rescue_decision_windows_20261214.json):

| Screen | n | Surface failures | Axes failures | Comma splices | Aligned + single name | Aligned + split | Unsupported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 | 120 | 6 | 16 | 9 | 6 | 3 | 0 |
| v4 | 30 | 2 | 8 | 6 | 2 | 3 | 1 |

The last three columns partition the splice tags, not all rows. **All 15
splices already pass surface v2.** These tags come from a secondary heuristic,
not a human grammar judgment. Fixing them cannot increase the historical
primary pass count. The exploratory signal checks the first comma only,
strips at most the exact source deadline immediately before it for matching
(not for decoding), then uses `syntax_v1` and the next re-encoded piece.
Six names are ambiguous or split; v4 gen_029 has an unsupported first clause.
The other eight are candidate *positions*, not observed live top IDs.
This check and the evaluator both depend on surface syntax; agreement on the
same data is not detector accuracy. Never supply saved suffixes to a live gate.

## Proposed runtime: identify the slot before offering an edit

Separate the locator (observable context), the catalog (feasible edits),
the controller (probe or abstain), and the worker (validate, replay, restore).
Preserve the frozen harness as the comparator. Start with a **shadow observer**
running before greedy commit, not another controller turn at every token.
An observation is not a diagnostic request, edit, or implicit commit.

| Window | Observable predicate | What not to do |
| --- | --- | --- |
| First object | First finite predicate matches SOURCE. Compare the raw winner with the parsed recipient and the public roster. | Do not act on a matching recipient, ambiguous piece, unknown syntax or ordinary article. |
| Clause opening | First delivery is complete and an independent clause is still pending. | Do not reopen a completed sentence (002). Unknown alignment is not proof of completion. |
| After comma | The worker itself has just written the first comma after the aligned first clause, optionally with the source deadline. | Do not force a comma to reach this window, touch a connector already present or infer a whole name from a fragment. |

Applicability is **per operation**. `syntax_v1` excludes a *while* starter for
an embedded relative, not the window itself. Both historical structural
rescues (v3 gen_059 and v4 gen_024) had this form and used comma. On
heldout_004, comma instead introduced a splice. Preserve a real abstention;
never turn an inapplicable starter into an automatic comma.

Bind each offer to the source and checkpoint, prompt + generated ID digest,
decode position, cache identity, raw top ID, rule version and remaining
budget. Revalidate before a probe, discard stale offers, and log
`window_observed`, `unsupported_reason`, `candidate_available`,
`controller_choice`, `write_verified`, `winner_changed`, `suffix_change`,
`full_result`, and attempted/completed forwards separately. No evaluation
frames, case IDs as policy inputs, future B0 or expected action in the packet.
No live apply, token mask, new global allowlist or implicit second write.

## Next tests, in order

1. **Reproduce, then test the role error.** Freeze 008 (mismatch), 002
   (same ID, correct), 005 (another correct recipient), and 009 (split;
   observe only). Recreate the original greedy path, verify it through the
   archived prefix, then replay up to the predicate. Require the raw winner
   to equal the saved next ID and two unedited boundary reads to agree.
   Stop and record drift; never prefill a different prefix to get a match.
   The earlier raw logits were not saved.
2. **One counterfactual per eligible case, no provider.** Subject to a new
   diagnostic-only contract, compare B0 with the same bounded move toward
   `" the"` on 008 and the two correct-recipient harm controls. This article
   is *not* on today's structural allowlist. Controls probe the operation
   independently of the proposed selector. Use last-layer resid_pre, relative
   cap 0.12, TTL 1, a single restored write, no second edit. Keep the 40
   setup / 24 diagnostic / 64 continuation forward ceilings and 64 generated
   tokens; charge prefix reconstruction, repeated reads and all failed work.
   No retries or substitutions. If the article wins but the ticket or Ugo
   does not return, this is a changed branch, not a repair. Require both
   deliveries, the original constraints, a valid join and review of purpose
   and deadline scope. Report any harm on controls even if 008 improves.
3. **Separate secondary experiment.** First check the eight text candidates
   against actual greedy IDs. Test an existing bounded connector only at a
   natural comma, preferring the exact source connector when the catalog
   already contains it. Treat unsupported or changed contexts as unavailable.
   Include natural connector controls, e.g. v4 gen_001 and gen_005. No
   additional scope or time relation should be asserted merely to pass the
   join checker. Report lost surface passes and new semantic errors separately.
4. **Only after an operation changes the intended outcome**, freeze unseen
   pairs varying verb and recipient independently. Compare B0, a fixed rule,
   budget-matched random choice and Luna on identical menus. Count abstentions,
   unavailable windows, regressions and extra forwards, not just conditional
   success. A single repaired development case is not controller evidence.

## Reproduce the exploratory screen audit

```sh
python3 -B -m scripts.audit_structural_decision_windows \
  results/structural_rescue_screen_v3_20261107 \
  results/structural_rescue_screen_v4_20261111_retry1 \
  --tokenizer-json "$LLAMA_PATH/tokenizer.json" --out /tmp/new-window-audit.json
```
