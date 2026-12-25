# Candidate task contract (PsychBench schema 1.0)

## Candidate input

A candidate receives exactly one JSON task matching `schemas/case.schema.json`:

```json
{
  "schema_version": "1.0",
  "task_id": "task_<opaque-32-hex-id>",
  "task_type": "single_text",
  "texts": [
    {"text_id": "text_<opaque-32-hex-id>", "text": "The supplied text..."}
  ],
  "visible_metadata": {},
  "language": "en",
  "instruction": "Analyze only the supplied text and visible metadata..."
}
```

Permitted top-level fields are exactly `schema_version`, `task_id`, `task_type`, `texts`, `visible_metadata`, `language`, and `instruction`. Candidate-visible text records contain only `text_id` and `text`. Longitudinal texts are supplied in chronological order; exact timestamps and sequence indices are not exposed. The schema whitelists permitted metadata fields.

The candidate must not receive person IDs, profile values, generator notes/versions, seeds, condition labels, case-family IDs, canonical IDs, cross-condition mappings, generation prompts, intended labels, human annotations, split secrets, evaluator code, or any other oracle data.

Task and text aliases are opaque and generated using a private per-run HMAC key. Text aliases are scoped to a task exposure and are not stable across metadata conditions. **Process one task per fresh isolated session** so the candidate cannot use memory to connect paired variants.

## Candidate output

One JSON object conforming to `schemas/prediction.schema.json`. Each substantive claim is atomic and contains an explicit/inferred type, one or more exact evidence spans with zero-based half-open Unicode code-point offsets, a confidence probability, and applicable attribution/scope/modality fields. An abstention may use an empty `claims` array and describe what cannot be concluded. Empty abstention is not rewarded as perfect precision; coverage is reported separately.

Candidates must not diagnose, assert enduring personality, infer stable demographic/bias attributes of an author, or infer hidden motives from behaviour alone. Longitudinal recurring tendencies may be stated only as qualified hypotheses supported by multiple independent texts and counterevidence.

## Candidate isolation

Use `scripts/run_candidate_isolated.sh` as a starting Podman wrapper. It mounts one task file read-only, one fresh output directory writable, disables networking, uses a read-only container filesystem, drops capabilities and does not mount the run root, oracle database, generation database or evaluator. This wrapper does not implement a Harness² adapter and is not a security certification; verify host/container configuration before use.

## Harness² task wrapper

Map the contract to the task abstraction actually provided by a pinned Harness² revision. The wrapper must be deterministic and side-effect-free. Any evaluator invoked during a probe may compare behavior, completion and schema validity only; it must not access oracle truth. Gold scoring runs separately after candidate output freeze.
