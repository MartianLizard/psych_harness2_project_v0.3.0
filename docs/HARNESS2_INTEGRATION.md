# Google Harness² integration — verified boundary and implementation plan

## 1. Identity and authoritative upstream

The intended project is the public repository **https://github.com/google-research/harness2** (`google-research/harness2`), titled *Harness²: Recursive Agent Harnessing for an Open World*. It is not a generic Google agent SDK and is not the Google AI co-scientist. Upstream states that it is not an officially supported Google product. Its license is Apache-2.0; third-party benchmark code/data retain their own licenses.

Research references:
- Repository README: https://github.com/google-research/harness2
- Setup guide: https://github.com/google-research/harness2/blob/main/docs/SETUP.md
- Paper: https://arxiv.org/abs/2610.14224
- Citation: Xu, Ruiyao et al. (2026), “Harness²: Recursive Agent Harnessing for an Open World,” arXiv:2610.14224.

**Important reproducibility requirement:** `main` is mutable. Before implementation, clone upstream and record exact commit SHA, retrieval date, Python/package versions and any local patches. This handoff is based on public documentation visible on 2026-12-25; re-check current source before relying on any CLI or internal class name.

## 2. What Harness² does (documented)

Harness² optimizes the **harness around a fixed model**, not model weights. A harness includes instructions, tools, memory, skills, orchestration and related execution controls.

It connects two recursion levels:

1. **Task-level recursion:** contrastive Propose–Probe–Compose. The system proposes harness edits, probes their effects through executions on the same task, then composes a refined harness based on behavioral contrasts. The method is designed to work without direct ground-truth feedback during refinement.
2. **Harnessing-level recursion:** retains adopted harnesses and evidence-supported lessons from prior tasks to improve future harness refinement.

The README documents parallel and sequential recursion. Parallel explores multiple candidates; sequential carries the evolving harness and evidence through successive steps. `--k` controls task-level recursion budget; `--mode parallel|sequential` selects the mode. It documents OpenCode and Codex executor substrates (`--substrate cx` for Codex). Current README benchmark commands cover JobBench (`jb`), LAB (`lab`) and WorkBuddy-Bench (`wb`).

Eight editable harness components are documented:
- system prompt;
- guardrails;
- memory;
- tool guidance;
- subagents;
- skills;
- scripts;
- plugins.

## 3. What is NOT established by the public README

The public README does not document a general-purpose third-party benchmark plugin API or a stable public task schema for arbitrary custom benchmarks. It currently documents three supported benchmark integrations. Therefore this project must **not** claim that dropping a JSON file into a folder makes a new benchmark work.

The implementation agent must inspect the pinned source for:
- benchmark registry and setup dispatch;
- task loading and task ID representation;
- executor input/output contract;
- where the task prompt and deliverable paths are constructed;
- judge invocation and result schema;
- task partitioning and resume semantics;
- how the eight component files are represented/validated;
- network restrictions and subprocess/container permissions;
- how experience/memory is persisted between tasks.

Record exact paths, symbols and commit SHA in `reports/HARNESS2_COMPATIBILITY.md`. Do not invent import paths, config keys or plugin names.

## 4. Recommended architecture

Keep this project as a **companion benchmark repository** and upstream Harness² as a separately pinned dependency/checkout. Avoid copying upstream code or changing its core until a compatibility report identifies the smallest integration surface.

Three processes should be separated:

### A. Case publisher (trusted)
- Reads synthetic database and condition manifest.
- Publishes only candidate-visible task payloads to a staging directory/API.
- Does not publish person IDs that expose profile linkage unless an opaque longitudinal grouping key is needed.
- Does not publish profile, generator prompt, hidden labels, seeds, annotations, split manifests, or oracle paths.

### B. Harness² candidate execution (untrusted relative to oracle)
- Receives visible payload and output schema only.
- Has no filesystem mount, environment variable, network route, tool, plugin, subagent, or memory permission that reaches oracle/evaluator data.
- Produces candidate JSON to a write-only output sink.
- May use only the permitted model/provider configured for the experiment.

### C. Independent evaluator (trusted)
- Starts only after candidate outputs are frozen and hashed.
- Joins outputs to text-grounded annotations and hidden oracle records.
- Computes Score A, B and C.
- Exposes only approved aggregate development feedback to the next harness-improvement cycle.
- Locked-test evaluator is one-shot and does not send per-case labels, profiles, or rationales to Harness².

## 5. How to formulate tasks for Harness²

A task should be a bounded, meaningful analysis assignment with a clear deliverable, not simply a label lookup. The task payload contains:
- opaque `task_id`;
- `task_type` (`single_text`, `longitudinal`, or an auxiliary family);
- visible text(s), ordered where applicable;
- metadata visible under the assigned condition;
- a precise task instruction;
- the JSON output schema reference;
- any allowed context needed to interpret speaker/quotation/time.

For one-off analysis, task instruction asks for evidence-grounded structured interpretation, uncertainty and non-conclusions. For longitudinal analysis, it explicitly asks for recurring patterns, counterexamples and change over time, while avoiding diagnosis. Auxiliary tasks should be separate: e.g. identify an implied stereotype in the statement (SBIC-style) or classify a social norm judgment (Social Chemistry-style). Do not combine incompatible taxonomies into a single output label space.

Harness² is most useful where the task involves a sufficiently rich workflow that harness components can improve performance: prompt interpretation, evidence extraction, schema validation, tool sequencing, specialist subagents, controlled memory and output verification. For a trivial single-label classifier call, Harness² may be unnecessary overhead. Include a plain baseline with the same model and no recursive harness optimization.

## 6. Recursive improvement feedback policy

Harness²'s task-level recursion is intended to use behavioral contrast rather than oracle truth. Preserve this principle.

Allowed during development:
- whether JSON parses and validates;
- whether all required fields are present;
- tool/process errors;
- output completeness and formatting;
- candidate execution traces stripped of hidden data;
- aggregate, minimum-cell-size development metrics only if explicitly approved for outer-loop review;
- qualitative failure categories written without copying gold labels or hidden profile values.

Forbidden to candidate, improver and Harness² persistent memory:
- hidden profiles and profile dimensions;
- generation prompts, seeds and intention plans;
- text-grounded gold annotations and adjudication notes;
- profile-realization labels;
- reader impressions if they are used as held-out gold;
- locked-test answers, per-example scores or explanations;
- evaluator implementation, oracle IDs, split secrets or storage credentials.

Even development gold should not be fed into the inner Propose–Probe–Compose loop by default. If aggregate Score A is used to select a harness at an outer research stage, define that as a separate supervised development experiment with a strict boundary and preserve a clean final locked test.

## 7. Harness² component mapping

The starter component drafts live in `harness2_components/`. They are project-authored content, not guaranteed to match a specific upstream directory name. Map them to the eight upstream surfaces after inspecting the pinned revision.

| Harness² surface | Project draft | Purpose |
|---|---|---|
| system prompt | `system_prompt.md` | Evidence-first task reasoning and output contract |
| guardrails | `guardrails.md` | No profile leakage, no diagnosis, no unsupported author profiling |
| memory | `memory.md` | Only sanitized general development lessons; no example-specific gold |
| tool guidance | `tool_guidance.md` | Visible task read/write only; no web/oracle access |
| subagents | `subagents.md` | Optional independent text-only reviews; disagreement preserved |
| skills | `skills.md` | Reusable evidence extraction and uncertainty workflow |
| scripts | `scripts.md` | Deterministic schema/format utilities only |
| plugins | `plugins.md` | Disabled by default; no external connector requirement |

## 8. Runtime setup facts from upstream docs (re-check before use)

- Linux; Python 3.12 recommended for benchmark runs (package also supports 3.13 according to current setup guide).
- `uv` for environment management.
- Node.js 20+ and Google Cloud CLI for model-backed benchmark setup.
- Docker for WorkBuddy-Bench; Pandoc and Poppler are LAB-specific.
- Vertex AI is the documented default configuration; `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `HARNESS2_SOLVER_MODEL`, `HARNESS2_IMPROVER_MODEL`, `HARNESS2_JUDGE_MODEL`, and `HARNESS2_RUNS_DIR` are described in setup docs.
- Local demo can run with deterministic editors and Python without model credentials.
- Model-backed runs incur API costs. `--dry-run` previews task selection; `harness2-check` checks setup but does not prove model availability.
- Upstream warns that executor web access can be unrestricted and Codex may run without sandbox; restrict network before evaluation.

Do not infer that the user's Azure for Students credit pays for Vertex AI. Azure ML training and Harness² model calls are distinct cost paths.

## 9. Integration options (agent must compare)

**Option 1 — External task wrapper:** use Harness²'s existing executor/harness surfaces to process a batch of custom tasks through a wrapper script, without adding a first-class upstream benchmark. Lowest upstream maintenance, but may not get native benchmark scheduling/judging/resume semantics.

**Option 2 — Minimal upstream fork/adapter:** add a custom benchmark registry entry and task loader/judge adapter in a fork, pinning exact upstream commit and keeping changes minimal. More native control, but requires maintaining a fork and validating compatibility after upstream updates.

**Option 3 — Harness² as harness optimizer, separate benchmark runner:** use Harness² to propose/refine the analysis harness on development task bundles, then use an independent runner to score candidate outputs. This is the safest initial architecture and preserves hidden oracle separation.

Recommended starting point: Option 3, then Option 2 only if integration research shows a clear benefit. Do not silently decide for the user if a significant maintenance trade-off emerges.

## 10. Run discipline

- Start with upstream deterministic local demo, no credentials.
- Pin upstream commit and local project commit.
- Use a separate run directory for each model, task selection, seed, recursion budget and mode.
- Record component hashes and all run configuration.
- Compare baseline harness vs one-step Harness² (`k=1`) before increasing recursion.
- Run parallel and sequential modes as separate experiments, same tasks and seed.
- Keep candidate and judge model identities separate and record provider/model versions.
- Freeze candidate harness before locked evaluation.
- No model-backed runs until user approves provider, model, maximum budget and estimated spend.
