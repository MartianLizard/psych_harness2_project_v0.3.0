import hashlib
import io
import json
import sys
import tarfile
import zipfile

import pytest
import yaml

from psychbench import cli, reference_datasets
from psychbench.decision_pipeline import ROOT, load_question_set
from psychbench.decision_cascade import Cascade
from psychbench.reference_datasets import (
    compare_reports,
    evaluate_reference,
    load_goemotions,
    load_reference,
    suggest_thresholds,
)
from test_decision_pipeline import ScriptedAdapter
from test_ollama_decisions import FakeOllama

# Invented sentences only; no dataset text is stored in this repository.
DEV = "I feel low.\t25\tid1\nThis bothers me.\t3,2\tid2\nSame words.\t20\tid3\nThe box is red.\t27\tid4\n"
TEST = "Down again.\t16\tid5\nsame  WORDS.\t20\tid6\n"
SAD, FRUSTRATED = "expressed_affect.sad", "expressed_affect.frustrated"


def _dataset(tmp_path, dev=DEV, test=TEST, **changes):
    config = yaml.safe_load((ROOT / "data" / "goemotions_mapping.yaml").read_text())
    for name, content in (("dev", dev), ("test", test)):
        (tmp_path / f"{name}.tsv").write_bytes(content.encode())
        config["files"][name]["sha256"] = hashlib.sha256(content.encode()).hexdigest()
    config.update(changes)
    path = tmp_path / "mapping.yaml"
    path.write_text(yaml.safe_dump(config))
    return tmp_path, path


def _load(tmp_path, split="dev", **changes):
    directory, mapping = _dataset(tmp_path, **changes)
    return load_goemotions(directory, split, mapping)


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def _by_text(rules):
    """Simulated model whose yes score depends on (word in text, label)."""
    def respond(body):
        text = body["state"]["texts"][0]
        answers = {}
        for key, question in body["questions"].items():
            if question["type"] == "noul":
                answers[key] = {"type": "noul", "noul": rules.get((text.split()[0], key.split("__")[1]), 0.0)}
            else:
                pick = "stated" if "stated" in question["criteria"] else "s001"
                answers[key] = {"type": "choice", "choice": pick, "confidence": 1.0,
                                "probabilities": {option: float(option == pick) for option in question["criteria"]}}
        return {"model": body["model"], "answers": answers}
    return respond


def test_mapping_and_overlap_removal(tmp_path):
    dev = _load(tmp_path)
    assert [example.labels for example in dev.examples] == [{SAD}, {FRUSTRATED}, set()]
    assert dev.excluded_overlap == 1
    test = _load(tmp_path, "test")
    assert len(test.examples) == 2 and test.excluded_overlap == 0
    assert not {e.task["task_id"] for e in dev.examples} & {e.task["task_id"] for e in test.examples}


@pytest.mark.parametrize("changes,match", [
    ({"dev": "text\t28\tid\n"}, "unknown label"), ({"dev": "text\t-1\tid\n"}, "unknown label"),
    ({"dev": "text\t\tid\n"}, "unknown label"), ({"dev": "only text\n"}, "malformed"),
    ({"mapping": {SAD: ["invented"]}}, "unknown dataset labels"),
])
def test_unexpected_data_is_refused(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        _load(tmp_path, **changes)


def test_changed_file_is_refused_even_for_the_other_split(tmp_path):
    directory, mapping = _dataset(tmp_path)
    (directory / "test.tsv").write_text("changed\t1\tid\n")
    with pytest.raises(ValueError, match="Checksum"):
        load_goemotions(directory, "dev", mapping)


def test_metrics_match_a_hand_worked_example(tmp_path, ollama):
    # sad: true text 0.9 (hit), "The box" 0.95 (false alarm) -> P 1/2, R 1, F1 2/3, PR-AUC 1/2.
    # frustrated: its only true text gets 0.5 -> review, so R 0 and no precision.
    ollama.respond = _by_text({("I", "sad"): 0.9, ("The", "sad"): 0.95, ("This", "frustrated"): 0.5})
    report = evaluate_reference(_load(tmp_path), ollama.adapter(), load_question_set())
    sad, frustrated = report["per_label"][SAD], report["per_label"][FRUSTRATED]
    assert (sad["precision"], sad["recall"], sad["pr_auc"]) == (0.5, 1.0, 0.5) and sad["f1"] == pytest.approx(2 / 3)
    assert (frustrated["precision"], frustrated["recall"], frustrated["f1"]) == (None, 0.0, 0.0)
    assert frustrated["review_share"] == pytest.approx(1 / 3) and frustrated["positives_in_review"] == 1
    assert report["per_label"]["expressed_affect.hopeful"]["f1"] is None
    assert report["thresholds"]["source"] == "unfitted_placeholder"
    text = json.dumps(report)
    assert "feel low" not in text and "id1" not in text and "task_" not in text


def test_thresholds_are_only_suggested_on_dev(tmp_path, ollama):
    ollama.respond = _by_text({("I", "sad"): 0.4, ("This", "frustrated"): 0.6, ("The", "sad"): 0.3})
    dev = evaluate_reference(_load(tmp_path), ollama.adapter(), load_question_set(), mode="screen_only")
    assert dev["suggested_thresholds"] == {"low": 0.31, "high": 0.31}
    test = evaluate_reference(_load(tmp_path, "test"), ollama.adapter(), load_question_set(), mode="screen_only")
    assert test["suggested_thresholds"] is None


def test_suggestion_handles_missing_scores_and_no_positives():
    assert suggest_thresholds({"a": [0.5]}, {"a": [False]}) is None
    assert suggest_thresholds({"a": [None, 0.2]}, {"a": [True, False]})["low"] == 0.0


def test_failures_stay_in_the_denominator(tmp_path, ollama):
    good = _by_text({("I", "sad"): 0.9})
    ollama.respond = lambda body: (500, {}) if body["state"]["texts"][0].startswith("I ") else good(body)
    report = evaluate_reference(_load(tmp_path), ollama.adapter(), load_question_set())
    assert report["failures"] == 1 and report["evaluated_examples"] == 3
    assert report["per_label"][SAD]["recall"] == 0.0


def test_dead_server_stops_the_run(tmp_path, ollama):
    ollama.respond = lambda body: (500, {})
    dev = "".join(f"Text {i}.\t27\tid{i}\n" for i in range(20))
    with pytest.raises(ConnectionError, match="in a row"):
        evaluate_reference(_load(tmp_path, dev=dev), ollama.adapter(), load_question_set())
    assert len(ollama.posts) == reference_datasets.MAX_CONSECUTIVE_FAILURES


def test_sampling_is_reproducible_and_bounded(tmp_path, ollama):
    reference = _load(tmp_path)
    for _ in range(2):
        evaluate_reference(reference, ollama.adapter(), load_question_set(), mode="screen_only", sample=2, seed=3)
    sent = [body["state"] for _, body in ollama.posts]
    assert len(sent) == 4 and sent[:2] == sent[2:]
    with pytest.raises(ValueError, match="sample"):
        evaluate_reference(reference, ollama.adapter(), load_question_set(), sample=4)


def test_real_texts_only_go_to_a_local_model(tmp_path):
    adapter = ScriptedAdapter()
    with pytest.raises(PermissionError, match="local"):
        evaluate_reference(_load(tmp_path), adapter, load_question_set())
    assert adapter.bodies == []


def test_command_writes_a_report(tmp_path, ollama, monkeypatch):
    directory, mapping = _dataset(tmp_path)
    original = load_goemotions
    monkeypatch.setattr(reference_datasets, "load_goemotions", lambda path, split, _=None: original(path, split, mapping))
    monkeypatch.setattr(sys, "argv", ["psychbench", "decision-evaluate", "--data-dir", str(directory), "--split", "test",
                                      "--model", "tiny", "--endpoint", ollama.url, "--out", str(tmp_path / "r.json")])
    cli.main()
    assert json.loads((tmp_path / "r.json").read_text())["evaluated_examples"] == 2


def _cascade(ollama, first, second=None, verifier=None):
    """Three simulated models on one server, told apart by name."""
    scripts = {"one:latest": first, "two:latest": second, "three:latest": verifier}
    ollama.models = [{"name": name, "model": name, "digest": name, "capabilities": ["decision"]} for name in scripts]

    def respond(body):
        if "disposition" not in body["questions"]:
            return _by_text(scripts[body["model"]])(body)
        checks = {"supported": 0.1, "speaker": 0.9, "context": 0.9, "beyond_evidence": 0.1, "context_missing": 0.1, "competing": 0.1}
        options = body["questions"]["disposition"]["criteria"]
        answers = {key: {"type": "noul", "noul": value} for key, value in checks.items()}
        answers["disposition"] = {"type": "choice", "choice": "reject", "confidence": 1.0, "probabilities": {o: float(o == "reject") for o in options}}
        return {"model": body["model"], "answers": answers}

    ollama.respond = respond
    roles = [ollama.adapter(model=name) for name, script in zip(("one", "two", "three"), scripts.values()) if script is not None]
    return Cascade(*roles)


def test_effect_of_the_verifier_is_measured(tmp_path, ollama):
    # The first model proposes sad for a true and a false text, both just above the limit; the second says no, the verifier rejects.
    cascade = _cascade(ollama, {("I", "sad"): 0.82, ("The", "sad"): 0.82}, {}, {})
    report = evaluate_reference(_load(tmp_path), cascade, load_question_set())
    assert report["effect_of_later_stages"] == {
        "primary_proposals": 2, "wrong_proposals": 1, "error_detection_rate": 1.0, "false_rejection_rate": 1.0, "correct_sent_to_human_rate": 0.0}
    assert report["model_agreement_rate"] == 0.0 and report["second_opinions"] == 2
    assert list(report["models"]) == ["primary", "secondary", "verifier"] and report["models_independent"] is False
    assert report["per_label"][SAD]["recall"] == 0.0


def test_reports_are_compared_only_for_the_same_texts(tmp_path, ollama):
    reference = _load(tmp_path)
    single = evaluate_reference(reference, _cascade(ollama, {("I", "sad"): 0.9}), load_question_set())
    other = evaluate_reference(reference, _cascade(ollama, {("The", "sad"): 0.9}), load_question_set())
    first, second = compare_reports([single, other])
    assert first["f1_by_label"][SAD]["f1"] == 1.0 and second["f1_by_label"][SAD]["f1"] == 0.0
    part = evaluate_reference(reference, ollama.adapter(model="one"), load_question_set(), sample=2, seed=1)
    with pytest.raises(ValueError, match="sample_sha256"):
        compare_reports([single, part])
    with pytest.raises(ValueError, match="two"):
        compare_reports([single])


def test_quality_values_are_kept_apart(tmp_path, ollama):
    ollama.respond = _by_text({("I", "sad"): 0.9, ("This", "sad"): 0.5})
    row = evaluate_reference(_load(tmp_path), ollama.adapter(), load_question_set())["per_label"][SAD]
    assert row["auroc"] == 1.0 and row["raw_score_quality"]["brier"] == pytest.approx((0.01 + 0.25) / 3)
    assert row["calibrated_score_quality"] is None
    assert row["decided_share"] == pytest.approx(2 / 3) and row["accuracy_when_decided"] == 1.0
    assert row["f1_95_percent_interval"][0] <= row["f1"] <= row["f1_95_percent_interval"][1]


def test_calibration_command_uses_dev_and_is_applied_to_test(tmp_path, ollama, monkeypatch):
    # 60 true texts score 0.9, 60 of 120 others too: a raw 0.9 is right half of the time.
    lines = [f"I number{i}\t25\tid{i}\n" for i in range(60)] + [f"I other{i}\t27\tx{i}\n" for i in range(60)] + [f"No{i}\t27\ty{i}\n" for i in range(60)]
    directory, mapping = _dataset(tmp_path, dev="".join(lines))
    original = load_goemotions
    monkeypatch.setattr(reference_datasets, "load_goemotions", lambda path, split, _=None: original(path, split, mapping))
    ollama.respond = _by_text({("I", "sad"): 0.9, ("Down", "sad"): 0.9})

    def command(split, *extra):
        monkeypatch.setattr(sys, "argv", ["psychbench", "decision-evaluate", "--data-dir", str(directory), "--split", split, "--model", "tiny",
                                          "--mode", "screen_only", "--endpoint", ollama.url, "--out", str(tmp_path / "r.json"), *map(str, extra)])
        cli.main()
        return json.loads((tmp_path / "r.json").read_text())

    fit = tmp_path / "calibration.json"
    dev = command("dev", "--calibration-out", fit)
    assert SAD not in dev["calibration_skipped"] and FRUSTRATED in dev["calibration_skipped"]
    test = command("test", "--calibration", fit)
    assert test["calibration_fit"] is None
    # "Down again." is sad: calibrated 0.5; "same WORDS." is mapped to optimism and scores 0.
    assert test["per_label"][SAD]["calibrated_score_quality"]["brier"] == pytest.approx(0.125)
    with pytest.raises((SystemExit, ValueError)):
        command("test", "--calibration-out", fit)


# --- other datasets, with invented texts in the original file formats

def _archive_ed():
    head = "conv_id,utterance_idx,context,prompt,speaker_idx,utterance,selfeval,tags\n"
    parts = {
        "valid": head + "c1,1,lonely,Nobody called_comma_ again.,0,x_comma_ y,5|5,\nc1,2,lonely,Nobody called_comma_ again.,1,z,5|5,\nc2,1,proud,I won.,0,x,5|5,\n",
        "test": head + "c3,1,content,Tea and rain.,0,x,5|5,\n",
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in parts.items():
            info = tarfile.TarInfo(f"empatheticdialogues/{name}.csv")
            info.size = len(text.encode())
            archive.addfile(info, io.BytesIO(text.encode()))
    return buffer.getvalue()


def _archive_appraisal():
    buffer = io.BytesIO()
    rows = ["Sentence_id\tPrior_Emotion\tSentence\tAttention\tCertainty\tEffort\tPleasant\tResponsibility\tControl\tCircumstance",
            '1\tFear\tI felt ... "lost".\t3\t1\t3\t0\t0\t0\t2', "2\tJoy\tI felt ... at home.\t3\t2\t3\t0\t0\t0\t1"]
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("emotion_appraisal_corpus.tsv", "\r\n".join(rows) + "\r\n")
    return buffer.getvalue()


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, lines in files.items():
            archive.writestr(name, "\n".join(lines) + "\n")
    return buffer.getvalue()


def _archive_envent():
    rating = "t{}\t{}\t{}\t{}\t{}"
    return _zip({
        "corpus/crowd-enVent_generation.tsv": ["text_id\tprolific_id\tgenerated_text\thidden_emo_text\tage", "t1\tWORKER1\tI felt fear at sea\tI felt ... at sea\t44",
                                               "t2\tWORKER2\tI felt joy\tI felt ...\t45", "t3\tWORKER1\tnobody judged this\tnobody judged this\t44"],
        "corpus/crowd-enVent_validation.tsv": ["text_id\temotion\tunpleasantness\tgoal_relevance\tself_control",
                                               *[rating.format(1, e, 5, 4, 1) for e in ("fear", "fear", "fear", "sadness", "sadness")],
                                               *[rating.format(2, e, 1, 4, 1) for e in ("joy", "joy", "relief", "relief", "trust")]],
    })


def _archive_story():
    motive = "storyid,linenum,char,motiveworkerid,context,sentence,action,motivation,maslow,reiss"
    emotion = "storyid,linenum,char,emotionworkerid,context,sentence,affected,emotion,plutchik"
    need, felt = 's1,2,Al,ann{},,He ran.,yes,x,x,"[""{}""]"', 's1,2,Al,ann{},,He ran.,yes,x,"[""{}""]"'
    return _zip({
        "csv_version/dev/motiv/allcharlinepairs.csv": [motive, "s1,1,Al,none,,A bear came.,no,none,none,none", need.format(0, "tranquility"), need.format(1, "health"),
                                                       's2,1,Bo,ann0,,Bo saw a cat.,yes,x,x,"[""health""]"', 's2,1,Bo,ann1,,Bo saw a cat.,yes,x,x,"[""health""]"'],
        # s1: fear 3 and not chosen (1) gives 2. s2: 2 and 1 gives 1.5, too weak.
        "csv_version/dev/emotion/allcharlinepairs.csv": [emotion, felt.format(0, "fear:3"), felt.format(1, "joy:2"),
                                                         's2,1,Bo,ann0,,Bo saw a cat.,yes,x,"[""fear:2""]"', 's2,1,Bo,ann1,,Bo saw a cat.,yes,x,"[""joy:2""]"'],
        "csv_version/test/motiv/allcharlinepairs.csv": [motive, "s3,1,Cy,none,,Cy slept.,no,none,none,none"],
        "csv_version/test/emotion/allcharlinepairs.csv": [emotion, "s3,1,Cy,none,,Cy slept.,no,none,none"],
    })


LONELY = "example_id,title,text,t1_label\n"
SMALL = {
    "empathetic_dialogues": {"empatheticdialogues.tar.gz": _archive_ed()},
    "mfrc": {"final_mfrc_data.csv": (
        "text,subreddit,bucket,annotator,annotation,confidence\n"
        'Equal pay now.,a,b,r1,"Equality,Care",Confident\nEqual pay now.,a,b,r2,Equality,Confident\nEqual pay now.,a,b,r3,Non-Moral,Confident\n'
        "One vote only.,a,b,r1,Equality,Confident\nOne vote only.,a,b,r2,Non-Moral,Confident\n").encode()},
    "loneliness": {
        "train_data.csv": (LONELY + "1,Alone,No friends here.,\"['Lack of friends','Other']\"\n").encode(),
        "validation_data.csv": (LONELY + "2,Fine,All good.,['Not lonely']\n").encode(),
        "test_data.csv": (LONELY + "3,Alone,No  friends HERE.,['Lack of friends']\n4,Touch,A hug.,['Lack of physical touch']\n").encode()},
    "appraisal_enisear": {"appraisalEnISEAR.zip": _archive_appraisal()},
    "crowd_envent": {"crowd-enVent2023.zip": _archive_envent()},
    "story_commonsense": {"storycommonsense_data.zip": _archive_story()},
}
BELONGING = "concern_themes.belonging"


def _small(tmp_path, dataset, change=lambda config: None):
    config = yaml.safe_load((ROOT / "data" / "reference_mappings.yaml").read_text())
    entry = config["datasets"][dataset]
    assert set(entry["files"]) == set(SMALL[dataset])
    for name, raw in SMALL[dataset].items():
        (tmp_path / name).write_bytes(raw)
        entry["files"][name] = hashlib.sha256(raw).hexdigest()
    change(entry)
    path = tmp_path / "mapping.yaml"
    path.write_text(yaml.safe_dump(config))
    return lambda split: load_reference(dataset, split, tmp_path, path)


def _labels(split):
    return {example.task["texts"][0]["text"]: set(example.labels) for example in split.examples}


def test_empathetic_dialogues_reads_each_situation_once(tmp_path):
    load = _small(tmp_path, "empathetic_dialogues")
    assert _labels(load("dev")) == {"Nobody called, again.": {BELONGING}, "I won.": set()}
    assert _labels(load("test")) == {"Tea and rain.": {"expressed_affect.calm"}}


def test_mfrc_needs_two_raters_and_splits_by_text(tmp_path):
    load = _small(tmp_path, "mfrc")
    dev, test = _labels(load("dev")), _labels(load("test"))
    assert not set(dev) & set(test)
    assert dev | test == {"Equal pay now.": {"concern_themes.fairness"}, "One vote only.": set()}


def test_loneliness_removes_dev_texts_that_are_in_test(tmp_path):
    load = _small(tmp_path, "loneliness")
    assert _labels(load("dev")) == {"Fine\nAll good.": set()} and load("dev").excluded_overlap == 1
    assert _labels(load("test")) == {"Alone\nNo  friends HERE.": {BELONGING}, "Touch\nA hug.": set()}


def test_appraisal_labels_follow_the_majority(tmp_path):
    load = _small(tmp_path, "appraisal_enisear")
    assert _labels(load("dev")) | _labels(load("test")) == {
        'I felt ... "lost".': {"concern_themes.uncertainty", "concern_themes.loss_of_control"}, "I felt ... at home.": set()}


def test_crowd_envent_uses_judged_texts_and_no_personal_data(tmp_path):
    load = _small(tmp_path, "crowd_envent")
    parts = [load("dev"), load("test")]
    assert _labels(parts[0]) | _labels(parts[1]) == {
        "I felt ... at sea": {"expressed_affect.anxious", "concern_themes.loss_of_control"}, "I felt ...": set()}
    assert "WORKER" not in repr(parts) and "44" not in {str(value) for part in parts for e in part.examples for value in e.task.values()}


def test_story_commonsense_needs_fear_and_a_safety_need(tmp_path):
    load = _small(tmp_path, "story_commonsense")
    assert _labels(load("dev")) == {"A bear came. He ran.": {"concern_themes.safety"}, "Bo saw a cat.": set()}
    assert _labels(load("test")) == {"Cy slept.": set()}


@pytest.mark.parametrize("dataset", list(SMALL))
def test_changed_files_and_unknown_labels_are_refused(tmp_path, dataset):
    with pytest.raises(ValueError, match="unknown"):
        _small(tmp_path, dataset, lambda entry: entry["mapping"].update({SAD: ["invented"]}))("dev")
    with pytest.raises(ValueError, match="Checksum"):
        _small(tmp_path, dataset, lambda entry: entry["files"].update(dict.fromkeys(entry["files"], "0")))("dev")


def test_every_mapping_has_a_question_and_a_command_option():
    config = yaml.safe_load((ROOT / "data" / "reference_mappings.yaml").read_text())
    assert ("goemotions", *config["datasets"]) == reference_datasets.DATASETS
    known = {label.label_id for label in load_question_set().labels}
    assert all(set(entry["mapping"]) <= known for entry in config["datasets"].values())
    for dataset in reference_datasets.DATASETS:
        assert cli.build_parser().parse_args(["decision-evaluate", "--dataset", dataset, "--split", "dev", "--out", "x"]).dataset == dataset


def test_report_names_the_limits_of_its_dataset(tmp_path, ollama):
    ollama.respond = _by_text({})
    report = evaluate_reference(_small(tmp_path, "loneliness")("test"), ollama.adapter(), load_question_set(), mode="screen_only")
    assert report["dataset"] == "loneliness" and any("Sensitive" in text for text in report["limitations"])
    assert "hug" not in json.dumps(report).lower()
