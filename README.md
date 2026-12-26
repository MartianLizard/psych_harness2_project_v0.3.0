# PsychBench — Psychological & Social-Cognition Benchmark Companion for Harness²

**Version:** 0.3.0 foundation release. **Status:** research scaffold, not a validated psychological instrument. **English-first. Synthetic pilot only. No model calls by default, no fine-tuning, cloud resources, paid datasets or public endpoint.** The one optional cloud path, Gemini Decision 2 for synthetic texts, is locked by default (`DECISIONS.md`, I-021).

PsychBench is a companion benchmark project for Google's `google-research/harness2`. It is not a fork and does not claim a native upstream plugin API. Harness² integration remains blocked on inspection of a pinned upstream commit.

## Start here

1. Read [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md) for the full research framing and constraints.
2. Read [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) for what v0.3.0 actually implements and what remains incomplete.
3. Read [`CODING_AGENT_IMPLEMENTATION_BRIEF.md`](CODING_AGENT_IMPLEMENTATION_BRIEF.md) before extending the project.
4. Read [`DECISIONS.md`](DECISIONS.md) and the specifications in `docs/`.

## Project concept

The primary controlled benchmark uses fictional people with hidden synthetic authoring profiles. Profiles are sampled before texts are generated. Candidate systems receive only the supplied text and permitted metadata. Hidden profiles, generator intent, seeds, condition labels, pairing identifiers, annotations and evaluator code remain private.

Three result families remain separate:

- **A — text-grounded analysis quality:** primary score against blind human annotation of the visible text/context.
- **B — characterization-alignment diagnostic:** candidate utility minus profile-prior utility against the same text-grounded reference, on independently realized and eligible dimensions.
- **C — diagnostic views:** profile-to-text realization, blind-reader impressions, generator fidelity and non-identifiability.

A hidden profile is a generative control, not psychological truth. Score A must never be defined by matching it. No single text can establish permanent personality, diagnosis, enduring motivation, author-level demographic bias or hidden motivation from behaviour alone. Longitudinal patterns remain cautious hypotheses, not diagnoses.

Auxiliary datasets such as ATOMIC, Event2Mind, Social Chemistry 101, SBIC, MFTC/MFRC and SocialIQA remain separate task families. Their event commonsense, norm, moral, stereotype-frame and social-reasoning labels must not be reinterpreted as private author traits.

## Local setup

Requires Python 3.11+ and the project dependencies (`PyYAML`, `jsonschema`; `pytest` for tests).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Generate into a **new, non-existent** run directory. Completed runs are immutable; the generator refuses to overwrite an existing path.

```bash
psychbench generate --seed 41 --people 5 --texts-per-person 3 --out runs/demo-001
psychbench validate runs/demo-001
psychbench smoke-test runs/demo-001 --out reports/demo-smoke.json
python scripts/verify_repo.py
pytest -q
```

Alternatively:

```bash
./scripts/run_local_demo.sh
```

The local demo creates a uniquely named run under `runs/`.

## Generated run layout

```text
runs/demo-001/
├── candidate/
│   ├── README.md
│   └── tasks/
│       └── task_<opaque-id>.json
├── private/
│   └── generation.sqlite
├── oracle/
│   └── oracle.sqlite
└── generation_manifest.json
```

- `candidate/tasks/` contains strictly whitelisted candidate input only.
- `private/generation.sqlite` contains canonical generated people/scenarios/texts.
- `oracle/oracle.sqlite` contains hidden profiles, generation intents, pairing/linkage, transformation audit, seeds and private alias key.
- `generation_manifest.json` contains counts, configuration hashes and a content fingerprint; it does not disclose the seed or cross-condition mappings.

The run directory and private stores are owner-only on POSIX. **Never mount the run root, `private/`, or `oracle/` into a candidate runtime.** The candidate contract intentionally omits condition labels, family identifiers, generator versions, seeds and stable cross-task text identifiers. Each text ID is task-specific and opaque.

## Candidate isolation

A candidate must process one task per fresh, isolated session. A provided Podman wrapper mounts one task file read-only and a fresh output directory writable, disables networking, drops capabilities, uses a read-only container filesystem and never mounts oracle/evaluator data:

```bash
./scripts/run_candidate_isolated.sh IMAGE \
  runs/demo-001/candidate/tasks/task_<opaque-id>.json \
  runs/candidate-output/task_<opaque-id> -- COMMAND [ARG ...]
```

The wrapper requires Podman and a locally available image. It uses `--pull=never`; no image is downloaded. It is an isolation starter, not a complete Harness² runner or formal security certification. Review `adapters/harness2/NETWORK_ISOLATION.md` and the coding-agent brief before running untrusted agents.

## Metadata conditions

The smoke generator creates paired variants from one canonical case:

- `text_only`: no metadata;
- `minimal`: coarse relative time gaps where relevant (for a single-text task there is no additional ordering/time-gap metadata, so this is intentionally equivalent to text-only);
- `contextual`: canonical metadata;
- `incomplete`: a controlled subset of metadata withheld;
- `noisy`: one plausible source-genre substitution;
- `misleading`: one plausible but deliberately incorrect domain value.

Condition names and transformation records remain in the private oracle database. The current condition engine is a deterministic implementation fixture; the research team must still review ecological plausibility and preregister the final perturbation distributions.

## Current limitations

The bundled generator is deliberately small and template-based. Its synthetic intents are not human gold. The metadata engine is functional but not validated. An offline Score A fixture evaluator, JSON annotation workflow and grouped splits exist but are not research-validated. Score B/C computation, counterfactual families, dataset adapters and Harness² execution are not yet implemented. See `IMPLEMENTATION_STATUS.md` and `CODING_AGENT_IMPLEMENTATION_BRIEF.md`.

## Harness² relationship

Harness² must be treated as an independently versioned candidate/harness optimizer. PsychBench owns task publishing and independent post-freeze evaluation. Do not fork or claim native plugin compatibility until the upstream repository is pinned and its actual task/executor/result interfaces have been inspected.

## Cost and data policy

No Azure/GCP resource provisioning, Vertex/API calls, fine-tuning, GPU allocation, paid dataset acquisition, further third-party dataset downloads or public endpoint is authorized. Two exceptions are recorded in `DECISIONS.md`: a locked Gemini path for synthetic texts (I-021; no real call approved yet) and the GoEmotions evaluation files (I-022). `configs/safety.yaml` is loaded and checked fail-closed by the local generator. Third-party registry entries are candidates, not permissions; verify version, rights, privacy and source lineage before use.

## License

This companion scaffold is MIT-licensed. Harness² is separately Apache-2.0. Third-party dataset terms remain independent.
