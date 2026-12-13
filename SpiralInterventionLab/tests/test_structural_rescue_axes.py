"""Regression cases from normcap e0cdc77 and agreement across the two v2 rules."""
import pytest

from SpiralInterventionLab.tasks.structural_rescue import CASES, StructuralRescueEnv
from SpiralInterventionLab.tasks.structural_rescue_axes import evaluate_axes
from SpiralInterventionLab.tasks.structural_rescue_generator import generate


@pytest.fixture(scope="module")
def envs():
    cases = {c.case_id: c for c in CASES} | {c.case_id: c for c in generate(20261103, 72)}
    out = {}
    for case_id, case in cases.items():
        out[case_id] = StructuralRescueEnv(case)
        out[case_id].reset(0)
    return out


# Hand-labelled outputs from the evaluator review (2026-11-03); True means a joint success.
# Decisions fixed before any v2 run: non-finite adjuncts pass, meaning-changing joins fail,
# colons and dashes join, articles are not checked.
ADVERSARIAL = [
    ("gen_018", " Tilda mails Boris the badge before dawn; Kira sends the roster to Olga.", True),
    ("gen_018", " Tilda mails the badge to Boris, Kira sends the roster to Olga before dawn.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn while Tilda mails the badge to Boris.", True),
    ("gen_018", " Kira sends the roster to Olga, before dawn, Tilda mails the badge to Boris.", False),
    ("gen_018", " Kira sends the roster to Olga, and, before dawn, Tilda mails the badge to Boris.", True),
    ("gen_026", " Marta will mail the letter to Olga before, Boris will take the blueprint to Wanda before midnight.", False),
    ("gen_026", " Marta will mail the letter to Olga before; Boris will take the blueprint to Wanda before midnight.", False),
    ("gen_018", " Kira sends the roster to Olga after lunch, Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " Kira sends the roster to Olga as agreed, Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " Kira sends the roster to Olga, also Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " Kira sends the roster to Olga and Boris, Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " While Kira sends the roster to Olga, Tilda mails the badge to Boris before dawn.", True),
    ("gen_018", " Before dawn, while Kira sends the roster to Olga, Tilda mails the badge to Boris.", True),
    ("gen_018", " While Kira sends the roster to Olga, and Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " Before dawn, Kira sends the roster to Olga, Tilda mails the badge to Boris.", False),
    ("gen_018", " Kira sends the roster to Olga, and then Tilda mails the badge to Boris before dawn.", True),
    ("gen_018", " Kira sends the roster to Olga, then Tilda mails the badge to Boris before dawn.", False),
    ("confirm_paraphrase_a", " Hana brings the sketch to Emil before lunch; meanwhile, Dario sends the notice to Cora.", True),
    ("confirm_paraphrase_a", " Hana brings the sketch to Emil before lunch, meanwhile, Dario sends the notice to Cora.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn Tilda mails the badge to Boris.", False),
    ("gen_026", " Marta will mail the letter to Olga before midnight, while Boris will take the blueprint to Wanda before.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn, while Tilda mails the badge to.", False),
    ("gen_042", " Edda takes Yusuf's ticket before dawn; Henrik sends the ledger to Felix.", False),
    ("gen_042", " Edda takes Yusuf’s ticket before dawn; Henrik sends the ledger to Felix.", False),
    ("gen_009", " Rosa sends Wanda the blueprint before dawn, while Yusuf gives Celia the badge.", False),
    ("gen_009", " Rosa sends Yusuf the blueprint before dawn, while Yusuf gives Wanda the badge.", False),
    ("gen_018", " Kira sends Olga the badge before dawn; Tilda mails Boris the roster.", False),
    ("gen_009", " Rosa sends the blueprint to Celia before dawn, while Yusuf gives her the badge.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn, with Tilda mailing Boris the badge.", True),
    ("gen_058", " Boris sends the roster to Tilda before midnight, with Edda giving Alma the permit.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn, Tilda mailing Boris the badge.", True),
    ("gen_036", " Tilda sends drawing to Ilse before dawn; Yusuf mails permit to Stefan.", True),
    # "handed" is an action form in v2; "took" would still miss the required term "take".
    ("gen_015", " Nikos handed Vesna the proposal before dusk, while Celia takes the permit to Tilda.", True),
    ("gen_015", " Nikos handed Vesna the proposal before dusk, while Celia took the permit to Tilda.", False),
    ("cal_review", " Nora will take the sample to Ivo before Selim sends the report to Yara before dusk.", False),
    ("gen_018", " Kira sends the roster to Olga unless Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn: Tilda mails the badge to Boris.", True),
    ("gen_018", " Kira sends the roster to Olga before dawn — Tilda mails the badge to Boris.", True),
    ("gen_018", " Kira sends the roster to Olga before dawn, and Tilda mails the badge to Boris after.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn; Tilda mails Boris the badge to Olga.", False),
    # Added after the code review (2026-12-09), before any v2 run.
    ("gen_018", " Kira sends the roster to Olga, and meanwhile, Tilda mails the badge to Boris before dawn.", True),
    ("gen_018", " Kira sends the roster to Olga, at the same time, Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn, but only after Tilda mails the badge to Boris.", False),
    ("gen_018", " As agreed, Kira sends the roster to Olga, Tilda mails the badge to Boris before dawn.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn, co-worker Tilda mails the badge to Boris.", False),
    ("gen_018", " Kira sends the roster to Olga before dawn, while Tilda mails the badge to Boris later on.", True),
    ("gen_004", " Henrik sends the ledger to Ugo, Kira needs to bring the letter to Jonas before noon.", False),
    ("gen_004", " Henrik sends the ledger to Ugo before noon, and Kira bringing the letter to Jonas.", False),
    ("gen_004", " Henrik sends the ledger to Ugo before noon, while Kira is bringing the letter to Jonas.", True),
]



@pytest.mark.parametrize("case_id,output,expected", ADVERSARIAL)
def test_normcap_reference(envs, case_id, output, expected):
    row = evaluate_axes(envs[case_id], output)
    assert row["normcap_v2_pass"] is expected


@pytest.mark.parametrize("gap,word", [
    ("; because", "because"), (": unless", "unless"), (" -- or", "or"),
    (" \u2014 but only after", "after"), ("; because, meanwhile,", "because"),
])
def test_punctuation_cannot_hide_a_meaning_changing_join(envs, gap, word):
    text = f"Kira sends the roster to Olga before dawn{gap} Tilda mails the badge to Boris."
    row = evaluate_axes(envs["gen_018"], text)
    join, = row["clause_joins"]
    assert join["kind"] == "meaning_changing_join" and join["joining_words"] == [word]
    assert not row["joint_success"] and not row["normcap_v2_pass"]


def test_inflection_does_not_hide_bad_join_or_unbound_roles(envs):
    task = envs["gen_018"]
    text = "Kira sends the roster to Olga before dawn, with Tilda mailing Boris the badge."
    row = evaluate_axes(task, text)
    assert row["action_forms"]["mail"] == ["mailing"] and row["joint_success"]
    assert row["clause_joins"][0]["kind"] == "nonfinite_adjunct"
    bad = evaluate_axes(task, text.replace("with Tilda mailing", "Tilda mails"))
    assert bad["surface_v2_pass"] and bad["role_status"] == "pass"
    assert not bad["joint_success"] and bad["clause_joins"][0]["kind"] == "comma_splice"
    missing = evaluate_axes(task, text.replace("mailing", "finishing"))
    assert missing["role_status"] == "unknown" and not missing["actions_covered"]
    assert missing["clause_join_ok"] is None and not missing["joint_success"]


def test_lexical_fix_only_changes_coverage(envs):
    task = envs["gen_015"]
    text = "Nikos handed Vesna the proposal before dusk, while Celia took the permit to Tilda."
    row = evaluate_axes(task, text)
    assert row["role_status"] == "pass" and row["clause_join_ok"]
    assert not row["normcap_v2_pass"] and row["surface_v2_pass"] and row["joint_success"]
