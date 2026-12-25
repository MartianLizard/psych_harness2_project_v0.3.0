# Custom benchmark integration plan

This companion repo is not a native Harness² plugin. The official README currently documents JobBench, LAB and WorkBuddy-Bench. No generic third-party benchmark API is assumed.

## Required reconnaissance before coding
1. Pin official upstream commit SHA.
2. Locate benchmark registry, setup, task loader, task schema, executor, judge, result writer and component-tree validation.
3. Confirm whether a custom task set can be loaded without editing upstream.
4. If not, design a minimal fork patch and record every changed upstream file.
5. Add an adapter test that proves candidate receives visible payload only.

## Candidate task contract
Input: `task_manifest.example.json` plus visible case JSON. Candidate output: one JSON object conforming to `schemas/prediction.schema.json`. No oracle access.

## Evaluator contract
Independent process reads frozen candidate outputs and joins to annotation/oracle stores. It computes A/B/C only after run freeze. No evaluator outputs are returned to the recursive improver except approved aggregate development feedback.

## Recommended first implementation
Use Harness² as a harness optimizer around a task wrapper (separate evaluator), not as a fine-tuning framework. Compare unmodified baseline harness with `k=1` Harness² first. If custom benchmark integration requires a fork, keep the patch minimal and pin upstream commit.
