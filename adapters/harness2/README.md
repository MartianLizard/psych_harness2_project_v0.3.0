# Harness² adapter

This adapter is a **contract and integration recipe**, not a claim of native upstream plugin support. Harness²'s public repo describes eight editable harness components and task/harnessing-level recursion. Exact on-disk configuration and task entry points can change; pin an upstream commit and adapt the files accordingly.

Recommended pattern: make each benchmark case a task payload; the Harness² candidate gets only the visible payload and output contract. Keep `oracle/` outside the Harness² checkout/container. Export candidate outputs to a write-only drop location. An independent evaluator reads the drop after candidate completion.

See `TASK_CONTRACT.md`, `task_manifest.example.json`, and `NETWORK_ISOLATION.md`.
