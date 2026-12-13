"""Secondary outcome axes. Adapted from the normcap clause audit (e0cdc77).

Keep the two v2 rules distinct: the surface rule changes lexical coverage,
the normcap rule changes argument binding and join checks. Neither is a gold
judgment of paraphrase meaning or of the scope of a deadline.
"""
from __future__ import annotations

import re
from typing import Any

from .role_binding import _words, action_forms, check_role_frames, word_spans
from .structural_rescue import StructuralRescueEnv
from .structural_rescue_eval import FORMS, contains, evaluate_v2

VERSION = "structural_rescue_axes_v1"
# Words that join two clauses without changing what the source says: its clauses
# are simultaneous, independent tasks (while, whereas, and, meanwhile).
JOINING_WORDS = frozenset({"and", "while", "whilst", "whereas", "but", "yet", "although", "though", "when", "as"})
# Joining words that add a condition, a cause, an order or an alternative.
MEANING_CHANGING_WORDS = frozenset({"or", "nor", "so", "because", "since", "after", "before", "until", "once",
                                    "unless", "if"})
FAULTY_JOINS = frozenset({"comma_splice", "run_on", "dangling_internal", "meaning_changing_join",
                          "double_connective", "interleaved", "nonfinite_conjunct", "no_finite_clause"})
# Adverbs that restate the source's simultaneity; like the deadline they are
# set off by commas and join nothing on their own (", and meanwhile, X ...").
SIMULTANEITY_ADVERBS = ("in the meantime", "at the same time", "meanwhile", "also")
# A preposition or article still needs its complement, so it cannot sit right before
# punctuation ("... to Olga before, Boris ..."). A sentence cannot end on "before",
# "after", "to", an article or a connective; particles such as "later on" may end it.
DANGLING_INTERNAL_WORDS = frozenset({"before", "after", "to", "the", "a", "an", "of", "for", "with", "by",
                                     "from", "at", "in", "on"})
DANGLING_FINAL_WORDS = frozenset({"before", "after", "to", "the", "a", "an", "and", "or", "but", "while", "whereas"})
DASHES = ("-", "\u2013", "\u2014")
_PUNCTUATION = (",", ";", ":", *DASHES)
_DEADLINE = "<deadline>"
_ADVERB = "<adverb>"
_MARKERS = (_DEADLINE, _ADVERB)


def classify_gap(gap: str, deadline: str) -> tuple[str, list[str]]:
    """Join between two clauses, from the text between them.

    The deadline phrase and the simultaneity adverbs are markers, not joining
    words, and commas next to them belong to them. A joining word counts only
    after the last remaining comma, so "after lunch, Tilda mails" is still a
    splice; a meaning-changing word there fails even behind a coordinator
    (", but only after Ugo mails"). A semicolon, colon or dash cannot
    override a meaning-changing connective in the gap.
    """
    marked = re.sub(re.escape(deadline), f" {_DEADLINE} ", gap.replace("--", " \u2014 "), flags=re.I)
    for adverb in SIMULTANEITY_ADVERBS:
        marked = re.sub(rf"\b{adverb}\b", f" {_ADVERB} ", marked, flags=re.I)
    tokens = re.findall(rf"{re.escape(_DEADLINE)}|{re.escape(_ADVERB)}|[A-Za-z]+(?:-[A-Za-z]+)*"
                        rf"|[,;:\u2013\u2014]|(?<!\S)-(?!\S)", marked)
    for word, mark in zip(tokens, tokens[1:]):
        if word.casefold() in DANGLING_INTERNAL_WORDS and mark in _PUNCTUATION:
            return "dangling_internal", []
    kept = [t for i, t in enumerate(tokens) if t not in _MARKERS and not (
        t == "," and ((i > 0 and tokens[i - 1] in _MARKERS) or (i + 1 < len(tokens) and tokens[i + 1] in _MARKERS)))]
    punctuation = next((t for t in kept if t in (";", ":", *DASHES)), None)
    last_comma = max((i for i, t in enumerate(kept) if t == ","), default=-1)
    relevant = kept if punctuation else kept[last_comma + 1:]
    after = {t.casefold() for t in relevant if t[0].isalpha()}
    if after & MEANING_CHANGING_WORDS:
        return "meaning_changing_join", sorted(after & MEANING_CHANGING_WORDS)
    if punctuation:
        return {";": "semicolon", ":": "colon"}.get(punctuation, "dash"), []
    if after & JOINING_WORDS:
        return "conjunction", sorted(after & JOINING_WORDS)
    return ("comma_splice" if "," in tokens else "run_on"), []


def clause_joins(output: str, frame_reports: list[dict[str, Any]], deadline: str) -> list[dict[str, Any]]:
    """How each clause, in output order, is joined to the one before it.

    The gap runs from the previous clause's last role word to this clause's
    agent. A subordinator before the first clause ("While Kira sends ..., Tilda
    mails ...") makes a bare comma correct and a second connective wrong, and a
    non-finite clause ("with Tilda mailing ...") is an adjunct, not a splice. Only
    fully bound frames from the v2 role check carry the indices this needs; other
    outputs fail the role check anyway.
    """
    bound = sorted((f for f in frame_reports if f.get("status") == "bound" and f.get("agent_index") is not None),
                   key=lambda f: f["agent_index"])
    spans = word_spans(output)
    joins = []
    lead_word = None
    if bound:
        # Only a subordinator right before the first agent opens a subordinate
        # clause ("While Kira ...", "Before dawn, while Kira ..."); "As agreed," does not.
        lead = re.sub(re.escape(deadline), " ", output[:spans[bound[0]["agent_index"]][0]], flags=re.I)
        lead_words = re.findall(r"[A-Za-z]+", lead)
        lead_word = lead_words[-1].casefold() if lead_words else None
    subordinators = (JOINING_WORDS | MEANING_CHANGING_WORDS) - {"and", "but", "yet", "or", "nor"}
    for index, (previous, current) in enumerate(zip(bound, bound[1:])):
        start = spans[max(previous["theme_index"], previous["recipient_index"])][1]
        end = spans[current["agent_index"]][0]
        row = {"previous_agent": previous["agent"], "agent": current["agent"], "gap": output[start:end]}
        if end <= start:
            # The later agent opens inside the earlier clause.
            joins.append({**row, "gap": "", "kind": "interleaved", "joining_words": []})
            continue
        kind, words = classify_gap(row["gap"], deadline)
        if index == 0 and lead_word in subordinators:
            if lead_word in MEANING_CHANGING_WORDS:
                kind, words = "meaning_changing_join", [lead_word]
            elif kind in ("comma_splice", "run_on"):
                kind, words = "subordinate_first", [lead_word]
            elif kind not in FAULTY_JOINS:
                kind = "double_connective"
        if previous.get("nonfinite") and current.get("nonfinite"):
            kind = "no_finite_clause"
        elif kind in ("comma_splice", "run_on") and (previous.get("nonfinite") or current.get("nonfinite")):
            kind = "nonfinite_adjunct"
        elif kind == "conjunction" and current.get("nonfinite"):
            # "and Tilda bringing the ticket" is a fragment, not a clause.
            kind = "nonfinite_conjunct"
        joins.append({**row, "kind": kind, "joining_words": words})
    return joins


def evaluate_axes(task: StructuralRescueEnv, output: str) -> dict:
    """Return all judgments without changing task feedback or the stopping rule."""
    surface = evaluate_v2(task, output)
    text = output.replace("\u2019", "'")
    frames = task.case.frames
    roles = check_role_frames(text, frames, v2=True)
    words = _words(text)
    unknown = []
    for frame, row in zip(frames, roles["frames"], strict=True):
        forms = action_forms(frame[1])
        if sum(word in forms and not poss for word, poss in words) > 1:
            unknown.append("repeated_action:" + frame[1])
        if row["status"] in {"action_missing", "partially_bound"}:
            unknown.append("incomplete_frame:" + frame[1])
    if re.search(r"\b(who|whom|whose|which|by)\b", text, re.I):
        unknown.append("unsupported_clause_or_voice")
    status = "fail" if roles["role_violations"] else "unknown" if unknown else "pass"
    joins = clause_joins(text, roles["frames"], task.case.deadline) if status == "pass" else None
    join_ok = None if joins is None else not any(j["kind"] in FAULTY_JOINS for j in joins)
    dangling = words[-1][0] if words and not words[-1][1] and words[-1][0] in DANGLING_FINAL_WORDS else None
    structural_pass = status == "pass" and join_ok is True and dangling is None
    actions = {verb: [form for form in FORMS[verb] if contains(text, form)]
               for _, verb, _, _ in frames}
    return {"evaluator": VERSION, "action_forms": actions, "actions_covered": all(actions.values()),
            "constraints_ok": surface["constraints_ok"], "missing": surface["missing"],
            "constraint_violations": surface["constraint_violations"],
            "surface_v2_pass": surface["joint_success"], "surface_role_status": surface["role_status"],
            "role_status": status, "role_unknown_reasons": unknown, "role_violations": roles["role_violations"],
            "clause_joins": joins, "clause_join_ok": join_ok, "dangling_final_word": dangling,
            "normcap_v2_pass": task.done(output) and "not_one_sentence" not in surface["constraint_violations"]
                               and structural_pass,
            "joint_success": surface["constraints_ok"] and structural_pass}
