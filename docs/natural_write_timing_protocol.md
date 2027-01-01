# One write, two natural opportunities

Prospective mechanism diagnostic, 2027-01-01 (JST). Not a controller
evaluation, new production permission, a test of statistical significance,
or a replication of the [conditional prefix experiment](taking_window.md).

## Contrast fixed before generation

Does saving the one available article-direction write until **taking**
produce more joint structural passes than spending it just after the
first predicate? A later write could fix a possessive without changing a
correct first clause. An earlier write could instead prevent the error
upstream or keep the second clause reachable. No threshold on the gap,
name, predicted winner, role, or baseline outcome chooses a write.

Use the two contexts in the [noun study](first_object_nouns.md), but
exchange their pairs of one-token middle names. Cross Yusuf/ticket/eat/
before supper/Stefan with Boris and Felix, and Wanda/letter/leave/before
dawn/Alma with Jonas and Lars. Both assignments of recipient and second
agent, send/give, and badge/voucher/permit give **24 prompts in eight
triplets**. Rotate noun order, counterbalance which timing runs first.
Check both middle names in SOURCE, and mask the two noun occurrences
(header and SOURCE) to verify each triplet. Reject exact source or prompt
hash reuse against the archived structural manifests listed in the plan.
These are new combinations, not new vocabulary or independent task draws.

## Execution

For each timing, reset a fresh worker to the same original prompt. No
prefill of generated tokens, advice, controller, API, teacher forcing,
or cascading edits. Generate greedily and inspect only generated output
after each step, up to 40 setup tokens inclusive, stopping earlier if done.

* **early**: first nonterminal prefix matching FirstObjectWindow.matches
  for the source agent and predicate, before any first object.
* **late**: first nonterminal prefix ending in the emitted token 4737
  (" taking"). No requirement that the right agent or form preceded it.

If reached, commit the recipe before either suffix. Write even when the
unedited winner is already the article. This deliberately does not inherit
the name screen of the previous early experiment. Align the cache; verify
raw reads, context and restoration; compare an unedited greedy suffix
and a greedy suffix with the same normalized SOURCE article (" the", ID
279) readout direction at L27 resid_pre, last position only. One
reversible resid_add, requested relative norm 0.12, cast tolerance 0.002,
TTL one decode step. Never supply the next token.

If the worker stops or exhausts the search without the window, finish
unedited and count the timing as B0, zero writes. No replacement case.
The entire unedited token sequence and text must match across the two
independently generated paths. Score that common B0 once. No successful
projection of a partial run, differing baselines, failed guards or a
missing required branch. With greedy decoding, no persistent KV edits
and TTL one, an unchanged boundary winner must leave every subsequent
token unchanged. Require the exact tokenizer for the projection: check
the first available window, prompt, source position, output and first
stop independently from token IDs. Freeze the manifest before loading the model;
preserve the first attempt, including errors, without overwriting it.

One offline Llama-3.2-3B-Instruct checkpoint, MPS float16 conservative
mode, seed 0, four CPU threads, MPS memory fraction 0.7. Original task
stop rule and 64-token horizon. One hour total. At least 20 GiB free
before load, 10 GiB floor during execution. Per input **per timing**,
the B0 and edited branches share 40 setup, 24 diagnostic and 64
continuation forwards. Report actual physical calls including both B0
paths; these are not estimates of online policy cost.
The continuation cap is a hard resource guard, not a second stop rule.
Earlier branching can cost more. The 68 paths in the cross, lengths
and nouns studies used at most 29 continuation calls per pair; this is
not a guarantee. A breach invalidates the entire comparison rather than
truncating, selectively dropping, or replacing any path.

## Readout

Primary: late minus early paired difference in structural_rescue_axes_v1
joint_success over **all 24** (report counts, denominator and the paired
win/tie/loss table). Also give each policy's gains and losses vs B0,
and report both-windows-reached separately. Show the two blocks, verbs,
items, missed windows and their reasons, observed writes, changes of
winner and output, article wins, and relative norms. Among baseline
possessive failures count repairs with a switch to the article, a bound
second destination, no possessive and joint structural success. A zero
eligible denominator means untested.

Separately count literal normcap_v2 passes, both-role binding, joins,
explicit purpose markers ("to eat"/"to leave"), and missing, single or
repeated exact deadlines. Report losses as well as recoveries versus B0.
Inspect changed sentences for meaning and scope; lexical presence is
neither necessary nor sufficient for preservation. No inference of
semantic success, learned timing, or generalization from a structural
win. Do not select or refit a policy on these outcomes.
