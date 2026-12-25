#!/usr/bin/env bash
# Run one candidate task in a rootless Podman container with no network/oracle mount.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  run_candidate_isolated.sh IMAGE TASK_JSON OUTPUT_DIR -- COMMAND [ARG ...]

Runs one task per isolated container invocation. Use a fresh OUTPUT_DIR for every
candidate task so that a process cannot learn from another condition's session.
The task file is mounted read-only at /input/task.json; OUTPUT_DIR is the only
writable host mount. No network, oracle, generation database, or evaluator mount
is provided. The image must already exist locally; this script never pulls it.
EOF
}

if [[ $# -lt 5 ]]; then usage; exit 2; fi
IMAGE="$1"; TASK_JSON="$2"; OUTPUT_DIR="$3"; shift 3
if [[ "$1" != "--" ]]; then usage; exit 2; fi
shift
if [[ $# -lt 1 ]]; then usage; exit 2; fi

command -v podman >/dev/null 2>&1 || { echo "podman is required" >&2; exit 127; }
if [[ "$(id -u)" -eq 0 ]]; then
  echo "Run this script as an unprivileged user with rootless Podman; do not use sudo." >&2
  exit 2
fi
ROOTLESS_STATUS="$(podman info --format '{{.Host.Security.Rootless}}' 2>/dev/null || true)"
if [[ "$ROOTLESS_STATUS" != "true" ]]; then
  echo "Podman is not running rootless; refusing candidate execution." >&2
  exit 2
fi
[[ -f "$TASK_JSON" ]] || { echo "Task file not found: $TASK_JSON" >&2; exit 2; }
TASK_JSON="$(realpath "$TASK_JSON")"
case "$TASK_JSON" in
  */oracle/*|*/private/*|*/oracle|*/private)
    echo "Refusing to mount a task file from a private/oracle path" >&2; exit 2 ;;
esac
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(realpath "$OUTPUT_DIR")"
case "$OUTPUT_DIR" in
  */oracle|*/oracle/*|*/private|*/private/*)
    echo "Refusing to mount an output directory inside private/oracle storage" >&2; exit 2 ;;
esac
if [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Output directory must be empty for an isolated task: $OUTPUT_DIR" >&2
  exit 2
fi

exec podman run --rm \
  --pull=never \
  --network=none \
  --read-only \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --pids-limit=128 \
  --memory=1g \
  --cpus=1 \
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
  --volume "$TASK_JSON:/input/task.json:ro,Z" \
  --volume "$OUTPUT_DIR:/output:rw,Z" \
  "$IMAGE" "$@"
