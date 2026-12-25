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

    export_parser = annotate_sub.add_parser("export", help="Export candidate-visible assignment JSON")
    export_parser.add_argument("run_path")
    export_parser.add_argument("--database", required=True)
    export_parser.add_argument("--task-id")
    export_parser.add_argument("--out", required=True)

    submit_parser = annotate_sub.add_parser("submit", help="Validate and persist a JSON annotation submission")
    submit_parser.add_argument("submission")
    submit_parser.add_argument("--database", required=True)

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

    reliability_parser = sub.add_parser("reliability-report", help="Generate inter-annotator reliability metrics")
    reliability_parser.add_argument("ratings")
    reliability_parser.add_argument("--out", required=True)

    calibration_parser = sub.add_parser("calibration-report", help="Generate held-out calibration and abstention metrics")
    calibration_parser.add_argument("records")
    calibration_parser.add_argument("--out", required=True)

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
            run = Path(args.run_path)
            tasks_dir = run / "candidate" / "tasks"
            tasks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(tasks_dir.glob("*.json"))]
            if args.task_id:
                tasks = [task for task in tasks if task["task_id"] == args.task_id]
            if not tasks:
                raise ValueError("No matching candidate-visible task")
            export = {"schema_version": "1.0", "tasks": tasks}
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(export, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"exported_task_count": len(tasks), "out": str(output)}, indent=2))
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
        elif args.annotate_cmd == "validate":
            submission = json.loads(Path(args.submission).read_text(encoding="utf-8"))
            if args.task:
                task = json.loads(Path(args.task).read_text(encoding="utf-8"))
                raw = submission.get("raw_submission", submission)
                from .pipeline import validate_annotation_for_task
                validate_annotation_for_task({"task_id": task["task_id"], "texts": task["texts"]} if "track" not in raw else raw, task)
            print(json.dumps({"status": "valid", "schema_version": submission.get("schema_version", "1.0")}, indent=2))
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
        elif args.annotate_cmd == "export-results":
            with AnnotationDatabase(args.database) as db:
                records = db.export_annotations(args.task_id)
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"schema_version": "1.0", "annotations": records}, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"exported_annotation_count": len(records), "out": str(output)}, indent=2))
    elif args.cmd == "reliability-report":
        from .reliability import cohen_kappa, fleiss_kappa, percent_agreement
        payload = json.loads(Path(args.ratings).read_text(encoding="utf-8"))
        matrix = payload["ratings"]
        report = {
            "percent_agreement": percent_agreement(matrix),
            "fleiss_kappa": fleiss_kappa(matrix),
        }
        if len(matrix) and len(matrix[0]) == 2:
            report["cohen_kappa"] = cohen_kappa([row[0] for row in matrix], [row[1] for row in matrix])
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "calibration-report":
        from .calibration import brier_score, reliability_bins, risk_coverage
        payload = json.loads(Path(args.records).read_text(encoding="utf-8"))
        labels = [1 if row["correct"] else 0 for row in payload]
        probabilities = [row["confidence"] for row in payload if row["confidence"] is not None]
        report = {
            "brier_score": brier_score(labels[:len(probabilities)], probabilities) if probabilities else None,
            "reliability": reliability_bins(labels[:len(probabilities)], probabilities) if probabilities else {"expected_calibration_error": None, "bins": []},
            "abstention": risk_coverage(payload),
            "calibration_note": "Use held-out calibration data only; model confidence remains uncalibrated unless this report uses a separately evaluated calibration method.",
        }
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
    elif args.cmd == "verify":
        from .annotation_runs import run_local_batch
        from .local_model import LocalModelConfig
        if args.verify_cmd == "run":
            tasks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((Path(args.run_path) / "candidate" / "tasks").glob("*.json"))]
            primary = LocalModelConfig(provider="llamacpp", model_id="primary-config-placeholder", model_version="unconfigured", endpoint=args.endpoint)
            verifier = LocalModelConfig(provider="llamacpp", model_id=args.model_id, model_version=args.model_version, endpoint=args.endpoint, timeout_seconds=args.timeout)
            report = run_local_batch(args.database, tasks, stage="verify", primary_config=primary, verifier_config=verifier, retries=args.retries)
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
        report = hybrid_evaluation(predicted, reference, threshold=args.threshold, embedding_adapter=DeterministicHashEmbeddingAdapter())
        report["provenance"] = {"embedding_model": "deterministic-local-fixture", "embedding_revision": "1", "threshold": args.threshold, "algorithm": "strict_then_local_embedding_candidate_retrieval_greedy_matching_v1", "semantic_verifier": "not_implemented"}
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


if __name__ == "__main__":
    main()
