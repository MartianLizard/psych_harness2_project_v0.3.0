# Candidate security checklist

## Required before any candidate run

- [ ] Candidate receives exactly one `schemas/case.schema.json` task: `schema_version`, opaque `task_id`, `task_type`, text records (`text_id`, `text`), permitted `visible_metadata`, `language`, `instruction`.
- [ ] Candidate does not receive condition, family, person, canonical IDs, seeds, profile, intent, generator provenance, annotation, split, oracle or evaluator fields.
- [ ] Candidate receives one task file read-only, not the complete candidate task directory or run root.
- [ ] Every paired condition uses a fresh process/container and clean memory/workspace.
- [ ] Candidate has no mount to `private/`, `oracle/`, evaluator, annotations or locked test.
- [ ] Candidate has no network access unless a separately approved restricted model gateway is implemented.
- [ ] No provider credentials, evaluator secrets or host secrets are passed to candidate environment.
- [ ] Candidate container is unprivileged/rootless, has no-new-privileges, drops capabilities, uses read-only root filesystem and has resource limits.
- [ ] Output directory is fresh and task-specific.
- [ ] The actual host/runtime configuration is checked; the Podman starter is not treated as formal certification.
- [ ] A deliberate filesystem and network attack fixture is run and shown to fail.
- [ ] Candidate outputs are frozen and schema-validated before the evaluator receives them.

## After candidate execution

- [ ] Reject duplicate/unknown task IDs and malformed outputs.
- [ ] Record parse failures, timeouts, missing tasks and retries.
- [ ] Hash raw outputs and preserve them immutably.
- [ ] Do not expose per-example oracle feedback to candidates or recursive improvers.
