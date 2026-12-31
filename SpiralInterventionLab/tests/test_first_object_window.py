import json
import time

import pytest
import torch

from SpiralInterventionLab.examples import structural_first_object as trial
from SpiralInterventionLab.runtime import clause_structure
from SpiralInterventionLab.tasks.structural_rescue_generator import NAMES, OBJECTS, VERBS_V3
from scripts import audit_first_object


class RosterCodec:
    def __init__(self):
        self.pieces = {i: " " + name for i, name in enumerate(NAMES, 10)}
        del self.pieces[13]  # Edda splits.
        self.pieces.update({1: " E", 2: "dda", 3: " Y", 4: "usuf", 5: " sends", 6: ".",
                            279: " the"})
        self.ids = {v: [k] for k, v in self.pieces.items()}
        self.ids[" Edda"] = [1, 2]

    def encode(self, text):
        return torch.tensor(self.ids[text], dtype=torch.long)

    def decode(self, ids):
        return "".join(self.pieces.get(int(i), " other") for i in ids)


def observe(source, prefix, winner, codec=None):
    slot = trial.FirstObjectWindow.parse(source, codec or RosterCodec(), names=NAMES,
                                         objects=OBJECTS, verbs=VERBS_V3)
    return slot and slot.observe(prefix, winner)


def test_one_token_can_be_correct_or_incorrect_and_a_fragment_is_not_a_name():
    _, _, data = trial.inputs()
    def source(i):
        return data[f"structure_{i:03d}"][0]["source"]
    lars = RosterCodec().ids[" Lars"][0]
    assert observe(source(8), " Yusuf sends", lars)["role_mismatch"] is True
    assert observe(source(2), " Wanda gives", lars)["role_mismatch"] is False
    assert observe(source(5), " Edda will give", 14)["signal"] == "source_recipient"
    fragment = observe(source(9), " Ugo gives", 1)
    assert fragment["signal"] == "ambiguous_or_split" and fragment["role_mismatch"] is None
    assert observe(source(8), " Yusuf sends", 279)["signal"] == "not_roster_initial"
    assert observe(source(8), " Yusuf gives", lars) is None
    assert observe(source(8), " Yusuf sends Lars", lars) is None
    assert observe(source(8) + " Extra.", " Yusuf sends", lars) is None
    assert observe(source(8).replace("ticket", "xyz"), " Yusuf sends", lars) is None
    assert "the" not in clause_structure.SOURCE_LEXEMES


def test_ambiguous_single_piece_does_not_trigger_a_role_decision():
    codec = RosterCodec()
    codec.ids[" Edda"] = [14, 2]
    codec.pieces[2] = "a"
    original = codec.decode
    codec.decode = lambda ids: " Edda" if list(ids) == [14, 2] else original(ids)
    source = trial.inputs()[2]["structure_005"][0]["source"]
    assert observe(source, " Edda gives", 14, codec)["role_mismatch"] is None


@pytest.mark.parametrize("verb", ["send", "give"])
@pytest.mark.parametrize("recipient", ["Lars", "Ugo"])
def test_cross_verb_and_recipient_at_a_fixed_winner(verb, recipient):
    # Synthetic inputs check the observer, not whether a worker generates these continuations.
    other = "Ugo" if recipient == "Lars" else "Lars"
    source = (f"Before supper, Yusuf should {verb} the ticket to {recipient}, "
              f"with {other} taking the drawing to Stefan.")
    obs = observe(source, f" Yusuf {verb}s", RosterCodec().ids[" Lars"][0])
    projection = audit_first_object.project(obs, source)
    assert projection["mismatch_only"] == (recipient != "Lars")
    assert projection["send_only_shortcut"] == (verb == "send")


@pytest.mark.parametrize("fault", [None, "prefix", "raw", "repeat", "split", "body"])
@torch.no_grad()
def test_shadow_replay_is_metered_and_fails_closed(tmp_path, monkeypatch, fault):
    """Script only the unedited greedy path of a tiny CPU model; use the real edit."""
    tl = pytest.importorskip("transformer_lens")
    bench = trial.bench
    case, _ = trial.inputs()[2]["structure_008"]
    task = bench.SurfaceV2Env(trial.task_from(case).case)
    prompt = task.reset(0)
    codec = RosterCodec()
    left, right = prompt.split("send the ticket", 1)
    codec.pieces.update({7: left + "send", 8: " ticket" + right})
    codec.ids[prompt] = [7, 279, 8]
    split = fault == "split"
    winner = 1 if split else codec.ids[" Lars"][0]
    path = [3, 4, 5, winner, 6]
    cfg = tl.HookedTransformerConfig(n_layers=2, d_model=12, n_heads=2, d_head=6,
        d_mlp=24, d_vocab=320, act_fn="relu", n_ctx=96, seed=11, device="cpu")
    model = tl.HookedTransformer(cfg).eval()
    surfaces = bench.build_default_activation_surface_catalog(model, layers=[1])[:1]
    worker = bench.build_hooked_transformer_worker_runtime(
        model, task, seed=0, codec=codec, surface_catalog=surfaces)
    worker.reset(prompt)
    worker.stop_checker = lambda text: text.endswith(".") or len(worker._output_token_ids()) >= 5
    meter = bench.Meter(worker, deadline=time.monotonic()+30, disk_path=tmp_path, disk_floor_gib=0)
    archived = {"prefix": codec.decode(path), "boundary_found": False,
                "tokens_identity": trial.tensor_identity(torch.tensor([[7, 279, 8] + path])),
                "policies": {"b0": {"output": codec.decode(path)}}}
    frozen = {"saved_next_id": winner, "expected_signal": "ambiguous_or_split" if split else "other_roster_name",
              "arm": "observe_only" if split else "diagnostic"}
    original = model.run_with_cache
    row = {}
    attempts = []

    def scripted(tokens, **kw):
        logits, cache = original(tokens, **kw)
        i = tokens.shape[-1] - 3
        if worker._collect_active_edits():
            attempts.append(i)
        else:
            logits[0, -1, path[i]] = 50.
            if (fault == "repeat" and row["read_checks"].get("armed")
                    and not row["read_checks"]["pre_edit_reads"]):
                logits[0, -1, 0] += 1.
        return logits, cache

    monkeypatch.setattr(model, "run_with_cache", scripted)
    if fault == "prefix":
        archived["prefix"] += "!"
    if fault == "raw":
        frozen["saved_next_id"] = 0
    if fault == "body":
        worker._token_position_records = lambda: [
            {"position": 1, "piece": " the", "token_id": 279, "provenance_class": "constraint_header"}]

    def run():
        trial.run_case(worker, task, frozen, archived, "checkpoint", 1, meter, row, lambda: None)

    if fault in ("prefix", "raw", "repeat", "body"):
        with pytest.raises((RuntimeError, ValueError), match="prefix changed|winner or signal|read changed|SOURCE"):
            run()
        assert not attempts and not row["write_verified"]
        if fault == "repeat":
            assert meter.counts["diagnostic"] == {"attempted": 5, "completed": 5}
            assert row["read_checks"]["drift_sha256"] != row["read_checks"]["raw_sha256"]
    else:
        run()
        assert row["b0"]["output"] == archived["prefix"] and row["b0"]["state_restored"]
        assert row["controller_choice"] is None and row["production_apply_allowed"] is False
        assert meter.counts["setup"]["attempted"] == 8
        assert worker.final_text() == " Yusuf sends"
        if split:
            assert not attempts and "counterfactual" not in row and not row["candidate_available"]
        else:
            assert attempts == [3] and row["write_verified"] and row["counterfactual"]["state_restored"]
            assert row["recipe"]["sources"][0]["position"] == 1
            # Alignment, three B0 reads, two pre-edit reads, two packet canaries, one write.
            assert meter.counts["diagnostic"]["attempted"] == 9
            assert row["read_checks"]["pre_edit_reads"] == 4
            assert meter.counts["continuation"]["attempted"] == 2
    assert not worker._collect_active_edits()
    assert "run_with_cache" not in vars(worker.runtime_state)


def test_branch_projection_preserves_missing_action_and_flags_deadline_repetition():
    path = trial.ROOT / "results/structural_first_object_20261214"
    audit = audit_first_object.audit(path)
    assert audit == json.loads((path / "projection.json").read_bytes())
    diagnostic, control, other, split = audit["cases"]
    assert diagnostic["b0"]["deliveries"][1] == {"status": "action_missing", "form": None}
    assert [d["status"] for d in diagnostic["counterfactual"]["deliveries"]] == ["bound", "bound"]
    assert control["b0"]["axes_pass"] and control["counterfactual"]["axes_pass"]
    assert other["counterfactual"]["deadline_mentions"] == 2
    assert split["counterfactual"] is None
    p = audit["projections"]
    assert p["mismatch_only"]["axes_rescues"] == ["structure_008"]
    assert p["mismatch_only"]["literal_normcap_pass"] == p["b0"]["literal_normcap_pass"]
    assert p["all_complete_names"]["new_deadline_repetitions"] == ["structure_005"]
    assert p["mismatch_only"]["new_deadline_repetitions"] == []
    assert p["mismatch_only"] == p["send_only_shortcut"]


@pytest.mark.parametrize("failure,reason", [
    ("wrong_prefix", "unverified first-object arm"),
    ("missing_control", "incomplete or mismatched pair"),
    ("unverified", "incomplete or mismatched pair"),
    ("over_budget", "invalid forward counts"),
    ("wrong_delivery", "unverified first-object arm"),
    ("swapped_readout", "unverified first-object arm"),
])
def test_projection_does_not_count_incomplete_or_unmatched_pairs(tmp_path, failure, reason):
    path = trial.ROOT / "results/structural_first_object_20261214"
    (tmp_path / "manifest.json").write_bytes((path / "manifest.json").read_bytes())
    run = json.loads((path / "results.json").read_bytes())
    row = run["cases"][1]
    if failure == "wrong_prefix":
        row["counterfactual"]["readout"]["prefix_identity"]["sha256"] = "different"
    elif failure == "missing_control":
        del row["counterfactual"]
    elif failure == "unverified":
        row["write_verified"] = False
    elif failure == "wrong_delivery":
        row["counterfactual"]["role_report"]["frames"][0]["status"] = "action_missing"
    elif failure == "swapped_readout":
        row["counterfactual"]["readout"]["rows"][0]["token_id"] = 999
    else:
        row["forwards"]["setup"] = {"attempted": 41, "completed": 41}
    (tmp_path / "results.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match=reason):
        audit_first_object.audit(tmp_path)


@pytest.mark.parametrize("change", ["deadline", "b0_write", "choice", "production"])
def test_frozen_projection_requires_original_suffix_and_no_controller(tmp_path, change):
    path = trial.ROOT / "results/structural_first_object_20261214"
    (tmp_path / "manifest.json").write_bytes((path / "manifest.json").read_bytes())
    run = json.loads((path / "results.json").read_bytes())
    row = run["cases"][2]
    edited = row["counterfactual"]
    error = "unexpected controller or baseline write"
    if change == "deadline":
        assert edited["output"].count("before noon") == 2
        edited["output"] = edited["output"].removesuffix(" before noon.") + "."
        assert edited["output"].count("before noon") == 1
        error = "not the frozen first-object results"
    elif change == "b0_write":
        row["b0"]["runtime_telemetry"] = edited["runtime_telemetry"]
    elif change == "choice":
        row["controller_choice"] = "selected"
    else:
        row["production_apply_allowed"] = True
    (tmp_path / "results.json").write_text(json.dumps(run, indent=2) + "\n")
    with pytest.raises(ValueError, match=error):
        audit_first_object.audit(tmp_path)
