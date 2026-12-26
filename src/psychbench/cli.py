"""Command-line interface for the offline PsychBench scaffold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generator import generate
from .generation_backends import GENERATION_STAGES, declared_profile_effects
from .evaluator import score_a_offline
from .annotation_database import AnnotationDatabase
from .pipeline import freeze_predictions, leakage_audit, make_person_split, validate_ontologies
from .splits import build_grouped_split, validate_split_manifest
from .validation import validate_cases, validate_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="psychbench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    generate_parser = sub.add_parser("generate", help="Create a new immutable synthetic run")
    generate_parser.add_argument("--seed", type=int, required=True)
    generate_parser.add_argument("--people", type=int, default=10)
    generate_parser.add_argument("--texts-per-person", type=int, default=3)
    generate_parser.add_argument("--out", required=True, help="New run directory; must not already exist")
    generate_parser.add_argument("--two-conditions", action="store_true", help="Generate text_only and contextual only")

    validate_parser = sub.add_parser("validate", help="Validate a complete run directory or candidate tasks directory")
    validate_parser.add_argument("path")

    smoke_parser = sub.add_parser("smoke-test", help="Validate a local run without scoring model performance")
    smoke_parser.add_argument("path")
    smoke_parser.add_argument("--out", required=True)

    ontology_parser = sub.add_parser("validate-ontologies", help="Validate profile, text and crosswalk ontology references")

    split_parser = sub.add_parser("make-person-split", help="Create an offline person-held-out split manifest")
    split_parser.add_argument("path")
    split_parser.add_argument("--out", required=True)

    grouped_parser = sub.add_parser("make-grouped-split", help="Create a grouped split manifest")
    grouped_parser.add_argument("path")
    grouped_parser.add_argument("--strategy", choices=["person_held_out", "scenario_held_out", "template_held_out", "generator_held_out", "custom_grouped"], default="person_held_out")
    grouped_parser.add_argument("--seed-reference", default="private-split-seed")
    grouped_parser.add_argument("--out", required=True)

    audit_parser = sub.add_parser("leakage-audit", help="Audit candidate export for private-field leakage")
    audit_parser.add_argument("path")
    audit_parser.add_argument("--out", required=True)

    freeze_parser = sub.add_parser("freeze-predictions", help="Validate and freeze prediction files against candidate tasks")
    freeze_parser.add_argument("path")
    freeze_parser.add_argument("prediction", nargs="+")
    freeze_parser.add_argument("--out", required=True)

    stages_parser = sub.add_parser("generation-spec", help="Print versioned generation stages and profile effects")

    score_parser = sub.add_parser("score-a", help="Score frozen predictions against text-grounded human annotations only")
    score_parser.add_argument("path")
    score_parser.add_argument("--predictions", required=True)
    score_parser.add_argument("--annotations", required=True)
    score_parser.add_argument("--experiment-id", required=True)
    score_parser.add_argument("--out", required=True)

    annotate_parser = sub.add_parser("annotate", help="Operational JSON annotation workflow")
    annotate_sub = annotate_parser.add_subparsers(dest="annotate_cmd", required=True)

    assign_parser = annotate_sub.add_parser("assign", help="Create assignments from candidate-visible tasks")
    assign_parser.add_argument("run_path")
    assign_parser.add_argument("--database", required=True)
    assign_parser.add_argument("--annotators", nargs="+", required=True)

    export_parser = annotate_sub.add_parser("export", help="Export only one annotator's pending candidate-visible assignments")
    export_parser.add_argument("run_path")
    export_parser.add_argument("--database", required=True)
    export_parser.add_argument("--annotator-id", required=True)
    export_parser.add_argument("--task-id")
    export_parser.add_argument("--out", required=True)

    submit_parser = annotate_sub.add_parser("submit", help="Validate and persist a JSON annotation submission")
    submit_parser.add_argument("submission")
    submit_parser.add_argument("--database", required=True)

    submit_assignment_parser = annotate_sub.add_parser("submit-assignment", help="Validate, persist and complete one assigned human task")
    submit_assignment_parser.add_argument("assignment_id")
    submit_assignment_parser.add_argument("submission")
    submit_assignment_parser.add_argument("--database", required=True)

    validate_parser = annotate_sub.add_parser("validate", help="Validate a JSON annotation submission against a task")
    validate_parser.add_argument("submission")
    validate_parser.add_argument("--task")

    status_parser = annotate_sub.add_parser("status", help="Retrieve annotation task status")
    status_parser.add_argument("task_id")
    status_parser.add_argument("--database", required=True)

    annotations_export_parser = annotate_sub.add_parser("export-results", help="Export persisted annotations")
    annotations_export_parser.add_argument("--database", required=True)
    annotations_export_parser.add_argument("--task-id")
    annotations_export_parser.add_argument("--out", required=True)

    assignments_parser = annotate_sub.add_parser("assignments", help="List persisted annotation assignments")
    assignments_parser.add_argument("--database", required=True)
    assignments_parser.add_argument("--task-id")

    assign_complete_parser = annotate_sub.add_parser("complete-assignment", help="Mark an assignment complete")
    assign_complete_parser.add_argument("assignment_id")
    assign_complete_parser.add_argument("--database", required=True)

    adjudicate_parser = annotate_sub.add_parser("adjudicate", help="Create a persisted adjudication task")
    adjudicate_parser.add_argument("task_id")
    adjudicate_parser.add_argument("--source-annotations", nargs="+", required=True)
    adjudicate_parser.add_argument("--adjudicator")
    adjudicate_parser.add_argument("--database", required=True)

    adjudication_status_parser = annotate_sub.add_parser("adjudication-status", help="List adjudication task status")
    adjudication_status_parser.add_argument("--database", required=True)
    adjudication_status_parser.add_argument("--task-id")

    adjudication_export_parser = annotate_sub.add_parser("adjudication-export", help="Export a candidate-visible adjudication task")
    adjudication_export_parser.add_argument("adjudication_task_id")
    adjudication_export_parser.add_argument("--database", required=True)
    adjudication_export_parser.add_argument("--adjudicator-id")
    adjudication_export_parser.add_argument("--out", required=True)

    adjudication_submit_parser = annotate_sub.add_parser("adjudication-submit", help="Validate and persist an adjudication decision")
    adjudication_submit_parser.add_argument("adjudication_task_id")
    adjudication_submit_parser.add_argument("record")
    adjudication_submit_parser.add_argument("--database", required=True)

    machine_run_parser = annotate_sub.add_parser("machine-run", help="Run a local primary-annotation batch over candidate tasks")
    machine_run_parser.add_argument("run_path")
    machine_run_parser.add_argument("--database", required=True)
    machine_run_parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    machine_run_parser.add_argument("--model-id", required=True)
    machine_run_parser.add_argument("--model-version", default="local")
    machine_run_parser.add_argument("--timeout", type=float, default=60.0)
    machine_run_parser.add_argument("--retries", type=int, default=1)
    machine_run_parser.add_argument("--out", required=True)

    decision_run_parser = annotate_sub.add_parser("decision-run", help="Propose labels with quotes using a typed decision model")
    decision_run_parser.add_argument("run_path")
    decision_run_parser.add_argument("--database", required=True)
    decision_run_parser.add_argument("--provider", choices=["ollama", "gemini"], default="ollama")
    decision_run_parser.add_argument("--model", help="Exact installed Ollama model name")
    decision_run_parser.add_argument("--cascade", action="store_true", help="Use all roles of the decision configuration, local models only")
    decision_run_parser.add_argument("--config", help="Decision configuration; default configs/decision_pipeline.yaml")
    decision_run_parser.add_argument("--endpoint", help="Loopback Ollama address (default http://127.0.0.1:11434)")
    decision_run_parser.add_argument("--expected-digest", help="Refuse any other installed model version")
    decision_run_parser.add_argument("--allow-cloud", action="store_true", help="Gemini only: consent to send this synthetic run's texts to Google")
    decision_run_parser.add_argument("--max-tasks", type=int, help="Gemini only: refuse runs with more single-text tasks")
    decision_run_parser.add_argument("--timeout", type=float, default=60.0)
    decision_run_parser.add_argument("--out", required=True)

    machine_status_parser = annotate_sub.add_parser("machine-batch-status", help="Inspect a persisted local model batch")
    machine_status_parser.add_argument("batch_run_id")
    machine_status_parser.add_argument("--database", required=True)

    reliability_parser = sub.add_parser("reliability-report", help="Generate inter-annotator reliability metrics")
    reliability_parser.add_argument("ratings")
    reliability_parser.add_argument("--out", required=True)

    calibration_parser = sub.add_parser("calibration-report", help="Generate held-out calibration and abstention metrics")
    calibration_parser.add_argument("records")
    calibration_parser.add_argument("--out", required=True)

    calibration_fit_parser = sub.add_parser("calibration-fit", help="Fit and persist a held-out confidence calibration run")
    calibration_fit_parser.add_argument("calibration_records")
    calibration_fit_parser.add_argument("evaluation_records")
    calibration_fit_parser.add_argument("--database", required=True)
    calibration_fit_parser.add_argument("--model-id", required=True)
    calibration_fit_parser.add_argument("--model-version", required=True)
    calibration_fit_parser.add_argument("--method", choices=["temperature_scaling", "isotonic_regression"], required=True)
    calibration_fit_parser.add_argument("--calibration-split-id", required=True)
    calibration_fit_parser.add_argument("--evaluation-split-id", required=True)
    calibration_fit_parser.add_argument("--out", required=True)

    calibration_status_parser = sub.add_parser("calibration-status", help="Inspect a persisted calibration run and split provenance")
    calibration_status_parser.add_argument("calibration_run_id")
    calibration_status_parser.add_argument("--database", required=True)

    pipeline_parser = sub.add_parser("pipeline-evaluate", help="Evaluate machine claims against human/adjudicated references")
    pipeline_parser.add_argument("predicted")
    pipeline_parser.add_argument("--human", required=True)
    pipeline_parser.add_argument("--adjudicated")
    pipeline_parser.add_argument("--out", required=True)

    local_parser = sub.add_parser("local-model-test", help="Test a real loopback llama.cpp server or skip explicitly")
    local_parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    local_parser.add_argument("--model-id", required=True)
    local_parser.add_argument("--model-version", default="local")
    local_parser.add_argument("--model-file")
    local_parser.add_argument("--timeout", type=float, default=30.0)
    local_parser.add_argument("--out", required=True)

    reference_names = ["goemotions", "empathetic_dialogues", "mfrc", "loneliness", "appraisal_enisear", "crowd_envent", "story_commonsense",
                       *(f"concern_{name}" for name in ("rejection", "failure", "competence", "fairness", "uncertainty", "loss_of_control", "safety"))]
    decision_eval_parser = sub.add_parser("decision-evaluate", help="Compare a local decision model with public human labels")
    decision_eval_parser.add_argument("--dataset", choices=reference_names, default="goemotions")
    decision_eval_parser.add_argument("--data-dir", help="Folder with the reviewed local files, default data/external/<dataset>; nothing is downloaded")
    decision_eval_parser.add_argument("--split", choices=["dev", "test"], required=True, help="Tune on dev, report on test")
    decision_eval_parser.add_argument("--architecture", choices=["single", "primary", "two_models", "cascade"], default="single",
                                      help="single uses --model; the others use the decision configuration, with retrieval if it is active")
    decision_eval_parser.add_argument("--config", help="Decision configuration; default configs/decision_pipeline.yaml")
    decision_eval_parser.add_argument("--calibration", help="Calibration file to measure on this split (single only)")
    decision_eval_parser.add_argument("--calibration-out", help="Write the calibration fitted on dev to this file")
    decision_eval_parser.add_argument("--model", help="Exact installed Ollama model name (single only)")
    decision_eval_parser.add_argument("--endpoint")
    decision_eval_parser.add_argument("--expected-digest")
    decision_eval_parser.add_argument("--mode", choices=["full", "screen_only"], default="full")
    decision_eval_parser.add_argument("--sample", type=int, help="Random number of texts; default all")
    decision_eval_parser.add_argument("--seed", type=int, default=0)
    decision_eval_parser.add_argument("--timeout", type=float, default=60.0)
    decision_eval_parser.add_argument("--out", required=True)

    concerns_parser = sub.add_parser("concerns", help="Build and read the local concern databases; people are stored as hashes")
    concerns_sub = concerns_parser.add_subparsers(dest="concerns_cmd", required=True)
    concerns_build = concerns_sub.add_parser("build", help="Write one SQLite database per concern label")
    concerns_build.add_argument("--identity-key", required=True, help="Existing private key file (mode 0600, at least 32 bytes)")
    concerns_build.add_argument("--identity-vault", required=True, help="Private vault file in an owner-only folder")
    concerns_build.add_argument("--out", default="data/external/concerns")
    concerns_person = concerns_sub.add_parser("person", help="Show everything one hashed person sent or received")
    concerns_person.add_argument("person_id")
    concerns_person.add_argument("--dir", default="data/external/concerns")

    decision_parser = sub.add_parser("decision", help="Inspect models, disagreements and open human reviews")
    decision_sub = decision_parser.add_subparsers(dest="decision_cmd", required=True)
    decision_models = decision_sub.add_parser("models", help="Check which configured local models are installed; downloads nothing")
    decision_models.add_argument("--config")
    retrieval_parser = decision_sub.add_parser("retrieval-benchmark", help="Measure label retrieval on public human labels")
    retrieval_parser.add_argument("--config")
    retrieval_parser.add_argument("--embedding-model", required=True, help="Name of an entry in embedding_models")
    retrieval_parser.add_argument("--dataset", choices=reference_names, default="goemotions")
    retrieval_parser.add_argument("--data-dir", help="Default data/external/<dataset>")
    retrieval_parser.add_argument("--split", choices=["dev", "test"], required=True)
    retrieval_parser.add_argument("--sample", type=int, help="Random number of texts; default all")
    retrieval_parser.add_argument("--seed", type=int, default=0)
    retrieval_parser.add_argument("--out", required=True)
    compare_parser = decision_sub.add_parser("compare", help="Put decision-evaluate reports about the same texts side by side")
    compare_parser.add_argument("reports", nargs="+")
    for name, text in (("disagreements", "List decisions where two models differ"), ("reviews", "List decisions that wait for a human")):
        decision_sub.add_parser(name, help=text).add_argument("--database", required=True)
    adjudicate_decision = decision_sub.add_parser("adjudicate", help="Add a human decision; the machine decision stays unchanged")
    adjudicate_decision.add_argument("event_id")
    adjudicate_decision.add_argument("--database", required=True)
    adjudicate_decision.add_argument("--adjudicator", required=True, help="Pseudonymous ID")
    adjudicate_decision.add_argument("--decision", choices=["accept", "reject", "replace", "insufficient_evidence"], required=True)
    adjudicate_decision.add_argument("--replacement", help="Label ID, only for replace")
    adjudicate_decision.add_argument("--rationale", required=True)
    adjudicate_decision.add_argument("--supersede", action="store_true", help="Add a newer decision to one already reviewed")

    verify_parser = sub.add_parser("verify", help="Run or inspect separate-model verification batches")
    verify_sub = verify_parser.add_subparsers(dest="verify_cmd", required=True)
    verify_run = verify_sub.add_parser("run", help="Verify persisted primary annotations")
    verify_run.add_argument("run_path")
    verify_run.add_argument("--database", required=True)
    verify_run.add_argument("--endpoint", default="http://127.0.0.1:8080")
    verify_run.add_argument("--model-id", required=True)
    verify_run.add_argument("--model-version", default="local")
    verify_run.add_argument("--timeout", type=float, default=30.0)
    verify_run.add_argument("--retries", type=int, default=1)
    verify_run.add_argument("--out", required=True)
    verify_status = verify_sub.add_parser("status", help="Inspect a verifier batch")
    verify_status.add_argument("run_id")
    verify_status.add_argument("--database", required=True)
    verify_export = verify_sub.add_parser("export", help="Export verifier batch results")
    verify_export.add_argument("run_id")
    verify_export.add_argument("--database", required=True)
    verify_export.add_argument("--out", required=True)

    claim_parser = sub.add_parser("claim-evaluate", help="Run strict, semantic and hybrid claim matching")
    claim_parser.add_argument("predicted")
    claim_parser.add_argument("--reference", required=True)
    claim_parser.add_argument("--threshold", type=float, default=0.75)
    claim_parser.add_argument("--embedding-endpoint", help="Optional loopback OpenAI-compatible embedding endpoint")
    claim_parser.add_argument("--embedding-model-id")
    claim_parser.add_argument("--embedding-model-revision")
    claim_parser.add_argument("--embedding-cache", help="Optional local SQLite embedding cache path")
    claim_parser.add_argument("--out", required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd == "generate":
        run_path = generate(
            args.seed,
            args.people,
            args.out,
            args.texts_per_person,
            include_all_conditions=not args.two_conditions,
        )
        print(f"Published immutable run: {run_path}")
        print("Candidate input: candidate/tasks/*.json (mount one task file per isolated session)")
        print("Private stores: private/ and oracle/ (never mount either into a candidate runtime)")
    elif args.cmd == "validate":
        path = Path(args.path)
        if (path / "generation_manifest.json").is_file():
            result = validate_run(path)
            print(json.dumps({"status": "valid", **result}, indent=2))
        else:
            print(f"Validated {validate_cases(path)} candidate tasks.")
    elif args.cmd == "smoke-test":
        result = validate_run(args.path)
        report = {
            "status": "pipeline_smoke_test_only",
            "validated_candidate_tasks": result["candidate_task_count"],
            "scored": False,
            "dataset_content_sha256": result["dataset_content_sha256"],
            "note": "No candidate model, independent human gold labels, or research-performance evaluation was run.",
        }
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "validate-ontologies":
        print(json.dumps(validate_ontologies(), indent=2))
    elif args.cmd == "make-person-split":
        report = make_person_split(args.path)
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "make-grouped-split":
        report = build_grouped_split(args.path, args.strategy, args.seed_reference)
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "leakage-audit":
        report = leakage_audit(args.path)
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if report["status"] == "failure":
            raise SystemExit(1)
    elif args.cmd == "generation-spec":
        print(json.dumps({
            "stages": [stage.__dict__ for stage in GENERATION_STAGES],
            "profile_effects": declared_profile_effects(),
        }, indent=2))
    elif args.cmd == "score-a":
        run = Path(args.path)
        tasks_dir = run / "candidate" / "tasks"
        tasks = {
            json.loads(path.read_text(encoding="utf-8"))["task_id"]: json.loads(path.read_text(encoding="utf-8"))
            for path in tasks_dir.glob("*.json")
        }

        def load_records(path_value: str) -> list[dict]:
            path = Path(path_value)
            if path.suffix.lower() == ".jsonl":
                return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, list) else [payload]

        predictions: dict[str, dict] = {}
        for record in load_records(args.predictions):
            task_id = record.get("task_id")
            if task_id in predictions:
                raise ValueError(f"Duplicate prediction task ID: {task_id}")
            predictions[task_id] = record

        annotations: dict[str, list[dict]] = {}
        for record in load_records(args.annotations):
            task_id = record.get("task_id")
            annotations.setdefault(task_id, []).append(record)

        report = score_a_offline(tasks, predictions, annotations, experiment_id=args.experiment_id)
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "annotate":
        if args.annotate_cmd == "assign":
            run = Path(args.run_path)
            tasks_dir = run / "candidate" / "tasks"
            if not tasks_dir.is_dir():
                raise ValueError("Annotation assignment requires candidate/tasks")
            with AnnotationDatabase(args.database) as db:
                assignments = []
                for task_path in sorted(tasks_dir.glob("*.json")):
                    task = json.loads(task_path.read_text(encoding="utf-8"))
                    db.add_task(task)
                    for annotator_id in args.annotators:
                        assignment_id = db.create_assignment(task["task_id"], annotator_id)
                        assignments.append({
                            "assignment_id": assignment_id,
                            "task_id": task["task_id"],
                            "annotator_id": annotator_id,
                            "annotation_instructions": task["instruction"],
                            "schema_version": "1.0",
                            "allowed_categories": [
                                "expressed_affect", "concern_themes", "appraisal_styles", "interpersonal_stances",
                                "confidence_in_claim", "social_content", "temporal_scope"
                            ],
                            "abstention_allowed": True,
                            "candidate_visible_task": task,
                        })
            print(json.dumps({"assignment_count": len(assignments), "assignments": assignments}, indent=2))
        elif args.annotate_cmd == "export":
            tasks_dir = Path(args.run_path) / "candidate" / "tasks"
            if not tasks_dir.is_dir():
                raise ValueError("Assignment export requires candidate/tasks")
            run_task_ids = {
                json.loads(path.read_text(encoding="utf-8"))["task_id"]
                for path in tasks_dir.glob("*.json")
            }
            if args.task_id:
                run_task_ids &= {args.task_id}
            assignments = []
            with AnnotationDatabase(args.database) as db:
                pending = [
                    assignment for assignment in db.assignment_status()
                    if assignment["annotator_id"] == args.annotator_id
                    and assignment["status"] == "assigned"
                    and assignment["task_id"] in run_task_ids
                ]
                for assignment in pending:
                    record = db.get_assignment(assignment["assignment_id"])
                    task = record["task"]
                    assignments.append({
                        "assignment_id": assignment["assignment_id"],
                        "annotator_id": assignment["annotator_id"],
                        "task_id": assignment["task_id"],
                        "schema_version": "1.0",
                        "submission_schema": "human_annotation_submission.schema.json",
                        "allowed_categories": [
                            "expressed_affect", "concern_themes", "appraisal_styles", "interpersonal_stances",
                            "confidence_in_claim", "social_content", "temporal_scope"
                        ],
                        "abstention_allowed": True,
                        "candidate_visible_task": task,
                    })
            if not assignments:
                raise ValueError("No pending assignments match this annotator and run")
            export = {"schema_version": "1.0", "assignments": assignments}
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(export, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"exported_assignment_count": len(assignments), "out": str(output)}, indent=2))
        elif args.annotate_cmd == "submit":
            submission = json.loads(Path(args.submission).read_text(encoding="utf-8"))
            required = {"task_id", "annotator_id", "annotator_type", "annotation_source", "target", "raw_submission"}
            if not required.issubset(submission):
                raise ValueError("Submission missing required workflow fields")
            with AnnotationDatabase(args.database) as db:
                annotation_id = db.submit_annotation(
                    submission["task_id"], submission["annotator_id"], submission["annotator_type"],
                    submission["annotation_source"], submission["target"], submission["raw_submission"],
                    confidence=submission.get("confidence"), uncertainty=submission.get("uncertainty"),
                    model_id=submission.get("model_id"), model_version=submission.get("model_version"),
                    prompt_or_rule_hash=submission.get("prompt_or_rule_hash"),
                )
            print(json.dumps({"status": "submitted", "annotation_id": annotation_id}, indent=2))
        elif args.annotate_cmd == "submit-assignment":
            from jsonschema import Draft202012Validator, ValidationError
            submission = json.loads(Path(args.submission).read_text(encoding="utf-8"))
            schema_path = Path(__file__).resolve().parents[2] / "schemas" / "human_annotation_submission.schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            with AnnotationDatabase(args.database) as db:
                record = db.get_assignment(args.assignment_id)
                assignment = record["assignment"]
                if assignment["status"] != "assigned":
                    raise ValueError(f"Assignment is not open for submission: {args.assignment_id}")
                try:
                    Draft202012Validator(schema).validate(submission)
                except ValidationError as exc:
                    db.reject_submission(
                        assignment["task_id"], assignment["annotator_id"], submission,
                        f"schema_validation_failed: {exc.message}",
                    )
                    raise ValueError(f"Invalid human annotation submission: {exc.message}") from exc
                try:
                    annotation_id = db.submit_assignment(args.assignment_id, submission)
                except ValueError as exc:
                    db.reject_submission(
                        assignment["task_id"], assignment["annotator_id"], submission,
                        f"assignment_validation_failed: {exc}",
                    )
                    raise
            print(json.dumps({"status": "submitted", "assignment_id": args.assignment_id, "annotation_id": annotation_id}, indent=2))
        elif args.annotate_cmd == "validate":
            submission = json.loads(Path(args.submission).read_text(encoding="utf-8"))
            raw = submission.get("raw_submission", submission) if isinstance(submission, dict) else None
            if not isinstance(raw, dict) or not isinstance(raw.get("claims"), list):
                raise ValueError("Submission must contain a claims array")
            if raw is submission:
                from jsonschema import Draft202012Validator
                schema_path = Path(__file__).resolve().parents[2] / "schemas" / "human_annotation_submission.schema.json"
                Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8"))).validate(submission)
            if args.task:
                from .pipeline import validate_annotation_for_task
                task = json.loads(Path(args.task).read_text(encoding="utf-8"))
                validate_annotation_for_task({
                    "task_id": submission.get("task_id"),
                    "track": raw.get("track") or submission.get("target") or "text_grounded",
                    "claims": raw["claims"],
                }, task)
            print(json.dumps({
                "status": "valid",
                "evidence_checked": bool(args.task),
                "schema_version": submission.get("schema_version", "1.0"),
            }, indent=2))
        elif args.annotate_cmd == "status":
            with AnnotationDatabase(args.database) as db:
                report = db.status(args.task_id)
            print(json.dumps(report, indent=2))
        elif args.annotate_cmd == "assignments":
            with AnnotationDatabase(args.database) as db:
                report = db.assignment_status(args.task_id)
            print(json.dumps({"assignments": report}, indent=2))
        elif args.annotate_cmd == "complete-assignment":
            with AnnotationDatabase(args.database) as db:
                db.complete_assignment(args.assignment_id)
            print(json.dumps({"status": "completed", "assignment_id": args.assignment_id}, indent=2))
        elif args.annotate_cmd == "adjudicate":
            with AnnotationDatabase(args.database) as db:
                adjudication_id = db.create_adjudication_task(
                    args.task_id,
                    args.source_annotations,
                    {"kind": "human_disagreement", "source_annotation_ids": args.source_annotations},
                    args.adjudicator,
                )
            print(json.dumps({"status": "pending", "adjudication_task_id": adjudication_id}, indent=2))
        elif args.annotate_cmd == "adjudication-status":
            with AnnotationDatabase(args.database) as db:
                report = db.adjudication_status(args.task_id)
            print(json.dumps({"adjudication_tasks": report}, indent=2))
        elif args.annotate_cmd == "adjudication-export":
            import uuid
            from .annotation_database import utc_now
            with AnnotationDatabase(args.database) as db:
                context = db.get_adjudication_task(args.adjudication_task_id)
                adjudication = context["adjudication_task"]
                if adjudication["status"] != "pending":
                    raise ValueError("Adjudication task is not pending")
                adjudicator_id = args.adjudicator_id or adjudication["adjudicator_id"]
                if not adjudicator_id:
                    raise ValueError("Supply --adjudicator-id or assign an adjudicator when creating the task")
                db.assign_adjudicator(args.adjudication_task_id, adjudicator_id)
                source_annotation_ids = json.loads(adjudication["source_annotation_ids_json"])
                record_template = {
                    "adjudication_id": f"adjudication-{uuid.uuid4().hex}",
                    "task_id": adjudication["task_id"],
                    "source_annotation_ids": source_annotation_ids,
                    "adjudicator_id": adjudicator_id,
                    "decision": "no_consensus",
                    "adjudicated_annotation": None,
                    "rationale": "Replace with an evidence-grounded rationale.",
                    "consensus": False,
                    "created_at": utc_now(),
                }
            export = {
                "schema_version": "1.0",
                "adjudication_task_id": args.adjudication_task_id,
                "candidate_visible_task": context["task"],
                "source_annotations": context["source_annotations"],
                "record_template": record_template,
                "submission_schema": "adjudication.schema.json",
            }
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(export, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"adjudication_task_id": args.adjudication_task_id, "out": str(output)}, indent=2))
        elif args.annotate_cmd == "adjudication-submit":
            record = json.loads(Path(args.record).read_text(encoding="utf-8"))
            with AnnotationDatabase(args.database) as db:
                review_id = db.submit_adjudication_task(args.adjudication_task_id, record)
            print(json.dumps({"status": "completed", "adjudication_task_id": args.adjudication_task_id, "review_id": review_id}, indent=2))
        elif args.annotate_cmd == "machine-run":
            from .annotation_runs import run_local_batch
            from .local_model import LocalModelConfig
            tasks_dir = Path(args.run_path) / "candidate" / "tasks"
            if not tasks_dir.is_dir():
                raise ValueError("Primary model annotation requires candidate/tasks")
            tasks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(tasks_dir.glob("*.json"))]
            if not tasks:
                raise ValueError("No candidate-visible tasks found")
            config = LocalModelConfig(
                provider="llamacpp",
                model_id=args.model_id,
                model_version=args.model_version,
                endpoint=args.endpoint,
                timeout_seconds=args.timeout,
            )
            report = run_local_batch(args.database, tasks, stage="primary", primary_config=config, retries=args.retries)
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
            if report["failed"]:
                raise SystemExit(1)
        elif args.annotate_cmd == "decision-run":
            from .decision_pipeline import load_question_set
            from .decision_runs import load_candidate_tasks, run_cascade_batch, run_decision_batch
            if args.config and not args.cascade:
                raise ValueError("--config needs --cascade")
            if args.cascade:
                from .decision_config import build_cascade, load_decision_config
                if args.provider != "ollama" or args.model or args.endpoint or args.expected_digest or args.allow_cloud or args.max_tasks is not None:
                    raise ValueError("--cascade takes its local models and endpoint from the decision configuration only")
                config = load_decision_config(args.config)
                adapter = None
                tasks = load_candidate_tasks(args.run_path)
            elif args.provider == "gemini":
                from .gemini_decisions import GeminiDecisionAdapter
                if args.model or args.endpoint or args.expected_digest:
                    raise ValueError("--model, --endpoint and --expected-digest apply only to --provider ollama")
                adapter = GeminiDecisionAdapter(
                    args.run_path, allow_cloud=args.allow_cloud, max_tasks=args.max_tasks, timeout_seconds=args.timeout,
                )
                tasks = adapter.tasks
            else:
                from .ollama_decisions import OllamaDecisionAdapter, OllamaDecisionConfig
                if not args.model:
                    raise ValueError("--model is required for --provider ollama")
                if args.allow_cloud or args.max_tasks is not None:
                    raise ValueError("--allow-cloud and --max-tasks apply only to --provider gemini")
                adapter = OllamaDecisionAdapter(OllamaDecisionConfig(
                    model=args.model, endpoint=args.endpoint or "http://127.0.0.1:11434",
                    expected_digest=args.expected_digest, timeout_seconds=args.timeout,
                ))
                tasks = load_candidate_tasks(args.run_path)
            if adapter is None:
                report = run_cascade_batch(args.database, tasks, build_cascade(config), load_question_set(), config_sha256=config.content_sha256)
            else:
                report = run_decision_batch(args.database, tasks, adapter, load_question_set())
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
            if report["failed"]:
                raise SystemExit(1)
        elif args.annotate_cmd == "machine-batch-status":
            with AnnotationDatabase(args.database) as db:
                report = db.batch_status(args.batch_run_id)
            print(json.dumps(report, indent=2))
        elif args.annotate_cmd == "export-results":
            with AnnotationDatabase(args.database) as db:
                records = db.export_annotations(args.task_id)
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"schema_version": "1.0", "annotations": records}, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"exported_annotation_count": len(records), "out": str(output)}, indent=2))
    elif args.cmd == "reliability-report":
        from .reliability import (
            bootstrap_confidence_interval,
            cluster_bootstrap_confidence_interval,
            cohen_kappa,
            fleiss_kappa,
            krippendorff_alpha,
            multilabel_agreement,
            percent_agreement,
            span_agreement,
            weighted_cohen_kappa,
        )
        payload = json.loads(Path(args.ratings).read_text(encoding="utf-8"))
        matrix = payload["ratings"]
        report = {
            "percent_agreement": percent_agreement(matrix),
            "fleiss_kappa": fleiss_kappa(matrix),
        }
        if len(matrix) and len(matrix[0]) == 2:
            report["cohen_kappa"] = cohen_kappa([row[0] for row in matrix], [row[1] for row in matrix])
        # Krippendorff alpha (nominal and ordinal)
        categories = payload.get("categories")
        report["krippendorff_alpha_nominal"] = krippendorff_alpha(matrix, level="nominal")
        # Ordinal alpha needs a declared category order; an alphabetical guess would mislead.
        report["krippendorff_alpha_ordinal"] = (
            krippendorff_alpha(matrix, level="ordinal", categories=categories)
            if categories and len(categories) >= 2 else None
        )
        # Weighted Cohen kappa (requires categories)
        if categories and len(matrix) and len(matrix[0]) == 2:
            report["weighted_cohen_kappa"] = weighted_cohen_kappa(
                [row[0] for row in matrix], [row[1] for row in matrix], categories
            )
        # Span agreement (requires spans_a / spans_b)
        spans_a = payload.get("spans_a")
        spans_b = payload.get("spans_b")
        if spans_a and spans_b:
            report["span_agreement"] = span_agreement(spans_a, spans_b)
        # Multi-label agreement (requires labels_a / labels_b)
        labels_a = payload.get("labels_a")
        labels_b = payload.get("labels_b")
        if labels_a and labels_b:
            report["multilabel_agreement"] = multilabel_agreement(labels_a, labels_b)
        # Bootstrap CIs
        bootstrap = payload.get("bootstrap")
        if bootstrap:
            values = bootstrap.get("values")
            if values:
                report["bootstrap_item"] = bootstrap_confidence_interval(
                    values,
                    iterations=bootstrap.get("iterations", 1000),
                    confidence=bootstrap.get("confidence", 0.95),
                    seed=bootstrap.get("seed", 0),
                )
            clusters = bootstrap.get("clusters")
            if clusters:
                report["bootstrap_cluster"] = cluster_bootstrap_confidence_interval(
                    clusters,
                    iterations=bootstrap.get("iterations", 1000),
                    confidence=bootstrap.get("confidence", 0.95),
                    seed=bootstrap.get("seed", 0),
                )
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "calibration-report":
        from .calibration import brier_score, reliability_bins, risk_coverage
        payload = json.loads(Path(args.records).read_text(encoding="utf-8"))
        calibration_rows = [row for row in payload if row["confidence"] is not None]
        labels = [1 if row["correct"] is True else 0 for row in calibration_rows]
        probabilities = [row["confidence"] for row in calibration_rows]
        report = {
            "brier_score": brier_score(labels, probabilities) if probabilities else None,
            "reliability": reliability_bins(labels, probabilities) if probabilities else {"expected_calibration_error": None, "bins": []},
            "abstention": risk_coverage(payload),
            "calibration_note": "Use held-out calibration data only; model confidence remains uncalibrated unless this report uses a separately evaluated calibration method.",
        }
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "calibration-fit":
        from jsonschema import Draft202012Validator
        from .calibration_workflow import fit_and_evaluate_calibration
        calibration_records = json.loads(Path(args.calibration_records).read_text(encoding="utf-8"))
        evaluation_records = json.loads(Path(args.evaluation_records).read_text(encoding="utf-8"))
        schema_path = Path(__file__).resolve().parents[2] / "schemas" / "calibration_records.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
        validator.validate(calibration_records)
        validator.validate(evaluation_records)
        report = fit_and_evaluate_calibration(
            calibration_records,
            evaluation_records,
            method=args.method,
            calibration_split_id=args.calibration_split_id,
            evaluation_split_id=args.evaluation_split_id,
        )
        with AnnotationDatabase(args.database) as db:
            report["calibration_run_id"] = db.persist_calibration_run(
                model_id=args.model_id,
                model_version=args.model_version,
                method=args.method,
                calibration_split_id=args.calibration_split_id,
                evaluation_split_id=args.evaluation_split_id,
                calibration_records=calibration_records,
                evaluation_records=evaluation_records,
                fitted_parameters=report["fitted_parameters"],
                calibration_metrics=report["calibration_metrics_in_sample"],
                evaluation_metrics={
                    "uncalibrated": report["evaluation_metrics_uncalibrated"],
                    "calibrated": report["evaluation_metrics_calibrated"],
                },
            )
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "calibration-status":
        with AnnotationDatabase(args.database) as db:
            report = db.calibration_status(args.calibration_run_id)
        print(json.dumps(report, indent=2))
    elif args.cmd == "pipeline-evaluate":
        from .pipeline_evaluation import full_pipeline_report
        predicted = json.loads(Path(args.predicted).read_text(encoding="utf-8"))
        human = json.loads(Path(args.human).read_text(encoding="utf-8"))
        adjudicated = json.loads(Path(args.adjudicated).read_text(encoding="utf-8")) if args.adjudicated else None
        if isinstance(predicted, dict): predicted = predicted.get("claims", [])
        if isinstance(human, dict): human = human.get("claims", [])
        if isinstance(adjudicated, dict): adjudicated = adjudicated.get("claims", [])
        report = full_pipeline_report(predicted, human, adjudicated)
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "local-model-test":
        from .local_model import LlamaCppAdapter, LocalModelConfig, LocalModelError
        task = {
            "task_id": "task_" + "a" * 32,
            "task_type": "single_text",
            "texts": [{"text_id": "text_" + "b" * 32, "text": "I am worried today."}],
            "visible_metadata": {},
            "language": "en",
        }
        prompt = (
            "Analyze only the supplied visible text. Return a JSON object with claims and abstained. "
            "Each claim must contain category, claim, claim_type, evidence_spans, temporal_scope and modality."
        )
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["claims", "abstained"],
            "properties": {"claims": {"type": "array"}, "abstained": {"type": "boolean"}},
            "additionalProperties": False,
        }
        report = {"status": "skipped", "reason": "local_server_or_model_unavailable", "executed": False}
        try:
            config = LocalModelConfig(
                provider="llamacpp",
                model_id=args.model_id,
                model_version=args.model_version,
                endpoint=args.endpoint,
                model_file=args.model_file,
                timeout_seconds=args.timeout,
                structured_output=True,
            )
            adapter = LlamaCppAdapter(config)
            result = adapter.annotate(task, prompt, schema)
            report = {
                "status": "passed",
                "executed": True,
                "output": result["output"],
                "raw_output_sha256": __import__("hashlib").sha256(result["raw_output"].encode("utf-8")).hexdigest(),
                "inference": result["inference"],
            }
        except LocalModelError as exc:
            report = {"status": "skipped", "reason": type(exc).__name__, "detail": str(exc), "executed": False}
        except (PermissionError, ValueError) as exc:
            report = {"status": "failed", "reason": type(exc).__name__, "detail": str(exc), "executed": False}
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "concerns":
        from .concern_sets import build_concern_sets, texts_for_person
        if args.concerns_cmd == "build":
            from .identity_vault import IdentityVault, load_identity_key
            with IdentityVault(args.identity_vault, load_identity_key(args.identity_key)) as vault:
                print(json.dumps(build_concern_sets(args.out, vault), indent=2))
        else:
            print(json.dumps(texts_for_person(args.person_id, args.dir), indent=2, ensure_ascii=False))
    elif args.cmd == "decision-evaluate":
        from .decision_pipeline import load_question_set
        from .ollama_decisions import OllamaDecisionAdapter, OllamaDecisionConfig
        from .reference_datasets import evaluate_reference, load_reference
        from .decision_calibration import load_calibration
        if args.calibration_out and args.split != "dev":
            raise ValueError("Calibration may only be fitted on the dev split")
        if args.architecture == "single":
            if not args.model or args.config:
                raise ValueError("--architecture single needs --model and takes no --config")
            adapter = OllamaDecisionAdapter(OllamaDecisionConfig(
                model=args.model, endpoint=args.endpoint or "http://127.0.0.1:11434", expected_digest=args.expected_digest, timeout_seconds=args.timeout,
            ))
        else:
            from .decision_config import build_cascade, load_decision_config
            if args.model or args.endpoint or args.expected_digest or args.calibration or args.mode != "full":
                raise ValueError(f"--architecture {args.architecture} takes its settings from the decision configuration only")
            adapter = build_cascade(load_decision_config(args.config), args.architecture)
        reference = load_reference(args.dataset, args.split, args.data_dir)
        report = evaluate_reference(reference, adapter, load_question_set(), mode=args.mode, sample=args.sample, seed=args.seed,
                                    calibration=load_calibration(args.calibration) if args.calibration else None)
        if args.calibration_out:
            Path(args.calibration_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.calibration_out).write_text(json.dumps(report["calibration_fit"], indent=2) + "\n", encoding="utf-8")
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if report["failures"]:
            raise SystemExit(1)
    elif args.cmd == "decision":
        _decision_command(args)
    elif args.cmd == "verify":
        from .annotation_runs import run_local_batch
        from .local_model import LocalModelConfig
        if args.verify_cmd == "run":
            tasks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((Path(args.run_path) / "candidate" / "tasks").glob("*.json"))]
            verifier = LocalModelConfig(provider="llamacpp", model_id=args.model_id, model_version=args.model_version, endpoint=args.endpoint, timeout_seconds=args.timeout)
            report = run_local_batch(args.database, tasks, stage="verify", primary_config=None, verifier_config=verifier, retries=args.retries)
        elif args.verify_cmd == "status":
            with AnnotationDatabase(args.database) as db:
                report = db.batch_status(args.run_id)
        else:
            with AnnotationDatabase(args.database) as db:
                report = db.batch_status(args.run_id)
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"batch_run_id": args.run_id, "exported": True, "out": str(output)}, indent=2))
        if args.verify_cmd == "run":
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
        elif args.verify_cmd == "status":
            print(json.dumps(report, indent=2))
    elif args.cmd == "claim-evaluate":
        from .semantic_matching import DeterministicHashEmbeddingAdapter, hybrid_evaluation
        predicted_payload = json.loads(Path(args.predicted).read_text(encoding="utf-8"))
        reference_payload = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        predicted = predicted_payload.get("claims", []) if isinstance(predicted_payload, dict) else predicted_payload
        reference = reference_payload.get("claims", []) if isinstance(reference_payload, dict) else reference_payload
        embedding_options = (args.embedding_endpoint, args.embedding_model_id, args.embedding_model_revision)
        if any(embedding_options):
            if not all(embedding_options):
                raise ValueError("Local embeddings require endpoint, model ID, and exact model revision")
            from .local_embeddings import LocalEmbeddingConfig, LocalOpenAIEmbeddingAdapter
            embedding_model_id = args.embedding_model_id
            embedding_model_revision = args.embedding_model_revision
            embedding_adapter = LocalOpenAIEmbeddingAdapter(LocalEmbeddingConfig(
                endpoint=args.embedding_endpoint,
                model_id=embedding_model_id,
                model_revision=embedding_model_revision,
                cache_path=args.embedding_cache,
            ))
            embedding_backend = "loopback_openai_compatible"
        else:
            if args.embedding_cache:
                raise ValueError("--embedding-cache requires a configured local embedding endpoint and model identity")
            embedding_model_id = "deterministic-local-fixture"
            embedding_model_revision = "1"
            embedding_adapter = DeterministicHashEmbeddingAdapter()
            embedding_backend = "deterministic_fixture"
        report = hybrid_evaluation(
            predicted,
            reference,
            threshold=args.threshold,
            embedding_adapter=embedding_adapter,
            embedding_model_id=embedding_model_id,
            embedding_model_revision=embedding_model_revision,
        )
        report["provenance"] = {
            "embedding_backend": embedding_backend,
            "embedding_model": embedding_model_id,
            "embedding_revision": embedding_model_revision,
            "embedding_endpoint": args.embedding_endpoint,
            "embedding_cache": str(args.embedding_cache) if args.embedding_cache else None,
            "threshold": args.threshold,
            "algorithm": "strict_then_embedding_candidate_retrieval_augmenting_path_matching_v1",
            "semantic_verifier": "not_implemented",
        }
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "freeze-predictions":
        report = freeze_predictions(args.path, args.prediction)
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


def _decision_command(args: argparse.Namespace) -> None:
    from .decision_config import check_models, load_decision_config
    from .decision_history import adjudicate, disagreements, pending_reviews
    from .decision_pipeline import load_question_set
    if args.decision_cmd == "models":
        report = check_models(load_decision_config(args.config))
    elif args.decision_cmd == "compare":
        from .reference_datasets import compare_reports
        report = compare_reports([json.loads(Path(path).read_text(encoding="utf-8")) for path in args.reports])
    elif args.decision_cmd == "retrieval-benchmark":
        import random
        from .label_retrieval import benchmark_retrieval
        from .reference_datasets import load_reference
        config = load_decision_config(args.config)
        if args.embedding_model not in config.data["embedding_models"]:
            raise ValueError(f"Unknown embedding model; configured: {sorted(config.data['embedding_models'])}")
        reference = load_reference(args.dataset, args.split, args.data_dir)
        examples = [example for example in reference.examples if example.labels]
        if args.sample is not None:
            examples = random.Random(args.seed).sample(examples, args.sample)
        report = {
            "dataset": reference.dataset, "split": reference.split, "seed": args.seed,
            **benchmark_retrieval(examples, load_question_set(), config.embedding_adapter(args.embedding_model)),
            "limitations": ["English only.", *reference.limitations],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        if not Path(args.database).is_file():
            raise ValueError(f"Database not found: {args.database}")
        with AnnotationDatabase(args.database) as db:
            if args.decision_cmd == "disagreements":
                report = [{key: event[key] for key in ("event_id", "task_id", "label_id", "status", "reason")} for event in disagreements(db)]
            elif args.decision_cmd == "reviews":
                report = pending_reviews(db)
            else:
                report = {"event_id": adjudicate(
                    db, args.event_id, load_question_set(), adjudicator=args.adjudicator, decision=args.decision,
                    rationale=args.rationale, replacement=args.replacement, supersede=args.supersede,
                )}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
