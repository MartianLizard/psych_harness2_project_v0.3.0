# Next-agent task — continue from PsychBench v0.3.0

The current codebase is a corrected foundation release, not a finished research benchmark.

## Read first

1. `IMPLEMENTATION_STATUS.md` — authoritative implemented/not-implemented inventory.
2. `CODING_AGENT_IMPLEMENTATION_BRIEF.md` — detailed ordered engineering assignment and acceptance criteria.
3. `AGENT_HANDOFF.md` and `DECISIONS.md` — research goals and approved constraints.
4. Relevant `docs/` specifications.

## First actions

```bash
python -m pytest -q
python scripts/verify_repo.py
bash -n scripts/run_candidate_isolated.sh scripts/run_local_demo.sh
```

Generate a new run path (never reuse an existing run):

```bash
psychbench generate --seed 41 --people 5 --texts-per-person 3 --out runs/agent-smoke-001
psychbench validate runs/agent-smoke-001
```

## Priority order

1. Verify and harden v0.3.0 candidate/oracle boundaries and Podman execution.
2. Complete the staged multi-family synthetic generator, ontology/crosswalk validation and preregistered metadata transforms.
3. Implement grouped split manifests and leakage audits.
4. Implement blind annotation workflows and reliability analysis.
5. Implement independent Score A, then separate Score B/C diagnostics.
6. Implement permission-aware auxiliary dataset adapters.
7. Pin and inspect Harness², then build an external adapter if the actual upstream API permits it.

Do not call paid APIs, provision cloud resources, download datasets or enable a public endpoint. Do not expose oracle data or locked-test feedback. Do not describe synthetic generator intent as human gold.

See `CODING_AGENT_IMPLEMENTATION_BRIEF.md` for detailed acceptance tests and deliverables.
