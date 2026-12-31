# After taking: a fixed-prefix second-object diagnostic

Frozen 2026-12-16 before generating any new suffix. Follow-up to the
[second-item crossing](first_object_nouns.md). This is a local mechanism
test on known prompts, not natural generation, controller selection or
a two-edit policy evaluation.

## Inputs and comparison

Use the 12 Yusuf / ticket / Stefan prompts, the only block with observed
possessive failures. Cross send/give, Jonas/Lars as first recipient (the
other name is second agent), badge/voucher/permit, and these two archived
prefixes for **each** role and verb:

1. to: " Yusuf sends the ticket to Jonas before supper, with Lars taking"
2. dative: " Yusuf sends Jonas a ticket before supper, with Lars taking"

The tense and names follow the context. Reuse the exact output token IDs
through the single " taking" token (4737) from the matching context, not
the suffix, as prefill. Require both forms to have appeared somewhere in
that triplet in the previous run. Tag each prompt/form as observed at B0,
observed only after a first-window probe, or transferred from a sibling
noun. If an exact prompt/prefix reference exists, require reproduction
of its continuation before the write. A drift is an error, not a new
failure or rescue. Compare the same two prefix forms across all nouns.
The forms differ in wording and length; they do not isolate syntax alone.

For **all 24** conditions compare two greedy continuations from an
identical cache-aligned state: unedited here and one push here. Never
write at the first predicate. The write is determined before seeing
either continuation. Include already-correct starts as harm controls.
No token after taking may be supplied. Track raw full-vocabulary winner,
article probability and logit(the) minus logit(Stefan) before and after.
Stefan is a measured competitor only, never an intervention target.

## Frozen endpoints

Primary denominator: exactly the three failures left by the previous
complete-name projection, with their actual post-probe prefixes:
send to Jonas (to), send to Lars (to), give to Lars (dative), all badge.
They must reproduce a failed structure and the second-recipient
possessive. A rescue requires a verified single write and restoration,
a switch to article ID 279, loss of the possessive, explicit bound
destination to Stefan, both roles bound and joint structural success.
One rescue establishes existence at these prefixes, not transfer.

Secondary: report all eight badge cells separately by prefix, the two
other nouns as controls, baseline failures and eligible possessive
denominators, article switches, structural gains, losses and literal
passes. Record how often the first clause alone changes the unedited
choice for the same prompt. Count matched and transferred prefixes
separately. Inspect the text for retained purpose and deadline scope.
A token switch alone is not a rescue. Predicted alternatives: if a local
object choice is sufficient, switching to the article should restore
delivery. If not, separate an unchanged winner from downstream failure.

## Limits

Same local Llama-3.2-3B-Instruct, MPS float16, fraction 0.7, seed 0.
L27 resid_pre last, normalized article ID 279 direction from SOURCE,
relative cap 0.12, cast tolerance 0.002, TTL one. The prefix counts
toward 64 answer tokens. Per condition share the 40 setup, 24 diagnostic
and 64 continuation forward caps across arms. One run, 3600 s wall,
20 GiB minimum before load, 10 GiB floor at runtime. Preserve failures;
no retries, replacement cases, additional doses, API, production apply
or projection of incomplete results.
