# Candidate isolation controls

## Implemented starter control

`scripts/run_candidate_isolated.sh` uses Podman with:

- one candidate task file mounted read-only;
- one fresh output directory as the only writable host mount;
- `--network=none`;
- `--read-only` root filesystem;
- `--cap-drop=ALL`;
- `no-new-privileges`;
- PID, memory and CPU limits;
- a small no-exec/no-suid tmpfs;
- `--pull=never` so the script does not retrieve images.

The script rejects task paths under `private/` or `oracle/` and output paths under those directories. Each invocation is one task/session. Candidate session state must not be reused across paired metadata conditions.

## Limitations

This is a practical local starter, not a complete security boundary certification. The image itself must be trusted and audited; host kernel/runtime vulnerabilities remain possible. The current wrapper does not supply a model gateway, Harness² orchestration, credential management, log redaction or a write-only sink. A candidate may write or delete files inside its own output directory. Use a fresh directory per task, freeze outputs, and move them into a trusted result store after execution.

## Mandatory pre-run checks

- Use rootless Podman; never add `--privileged`.
- Inspect the image and its entrypoint.
- Do not pass provider credentials or evaluator secrets into the container.
- Never mount the repository root or a parent directory containing private stores.
- Never mount the complete candidate task directory for a paired experiment; mount one task only.
- Run a deliberate path-enumeration and network probe before a research run.
- Verify filesystem permissions and SELinux labeling on the host.
- Keep evaluator and oracle in a separate process/container after candidate output freeze.

No network exceptions, model gateway or cloud integration is enabled by this project version.
