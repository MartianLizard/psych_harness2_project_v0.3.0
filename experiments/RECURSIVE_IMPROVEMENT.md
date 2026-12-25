# Recursive improvement protocol

Harness² recursion is used to improve the **execution harness**, not to expose the oracle. Its public method describes task-level Propose–Probe–Compose and a persistent improvement harness. Apply the following benchmark-specific controls around it.

## Allowed feedback
- Development tasks only.
- Sanitized execution traces and contrastive behavior summaries.
- Aggregate development metrics, with minimum cell sizes.
- Human-authored general lessons that contain no test labels or profile disclosures.

## Forbidden feedback
- Hidden profiles, generator prompts, Track B labels, locked test labels, per-example gold annotations, evaluator explanations, split manifests, or oracle IDs.
- Direct file/network access to evaluator storage.
- Repeated querying of locked evaluation for optimization.

## Gate sequence
1. Baseline frozen and hashed.
2. Run bounded recursion (small `k`, explicit parallel/sequential mode, fixed seed).
3. Candidate harness diff reviewed; reject changes that weaken boundaries or introduce data access.
4. Evaluate on development set; retain full trajectory.
5. Run regression suite and leakage audit.
6. Freeze candidate and hash all eight component files.
7. Independent evaluator executes validation and then locked test once.
8. No post-test edits under same candidate ID; a new version requires a new preregistered run.

Set explicit iteration, wall-clock, token, and monetary budgets at the orchestration layer. Default is local deterministic dry-run only. Do not configure cloud credentials until the user separately approves cost and access review.
