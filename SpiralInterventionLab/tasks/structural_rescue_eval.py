"""Outcome scoring only. Never changes the historical prompt, decoder or stop rule."""
from __future__ import annotations

import re

from .language_tasks import _word_count
from .structural_rescue import StructuralRescueEnv

VERSION = "structural_rescue_surface_v2"
# Closed vocabulary of the delivery generator. Do not accept invented forms
# ("giveing", "takees") or substring matches ("forgiving", "noonday").
FORMS = {words[0]: words for words in (
    ("give", "gives", "giving", "gave", "given"),
    ("take", "takes", "taking", "took", "taken"),
    ("bring", "brings", "bringing", "brought"),
    ("send", "sends", "sending", "sent"),
    ("mail", "mails", "mailing", "mailed"),
    ("hand", "hands", "handing", "handed"),
)}


def contains(text: str, term: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I) is not None


def evaluate_v2(task: StructuralRescueEnv, output: str) -> dict:
    return _score(task, output, StructuralRescueEnv.evaluate(task, output))


class SurfaceV2Env(StructuralRescueEnv):
    def evaluate(self, output: str) -> dict:
        old = super().evaluate(output)
        return {**old, **_score(self, output, old), "recorded_rule_pass": old["joint_success"],
                "evaluation_scope": VERSION}


def _score(task, output, old):
    episode = task.current_episode
    if episode is None:
        raise ValueError("reset task first")
    text = " ".join(output.split())
    verbs = {frame[1] for frame in task.case.frames}
    missing = [term for term in episode.required_terms if not any(
        contains(text, form) for form in (FORMS[term] if term in verbs else (term,)))]
    forbidden = [term for term in episode.forbidden_terms if contains(text, term)]
    violations = [name for name, violated in (
        ("missing_terms", bool(missing)), ("forbidden_terms", bool(forbidden)),
        ("over_word_budget", _word_count(text) > episode.max_words),
        ("not_one_sentence", not old["single_sentence_ok"]),
    ) if violated]
    return {"evaluator": VERSION, "constraints_ok": not violations,
            "constraint_violations": violations, "missing": missing, "forbidden": forbidden,
            "role_status": old["role_status"], "role_unknown_reasons": old["role_unknown_reasons"],
            "joint_success": not violations and old["role_status"] == "pass"}
