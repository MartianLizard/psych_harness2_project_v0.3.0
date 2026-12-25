# Security, privacy, ethics and governance

## 1. Intended-use controls

Research only. No public endpoint. No use to make decisions about real people. No clinical diagnosis or treatment recommendation. No inference of stable personal characteristics from one text. Do not collect real people's private communications for this synthetic benchmark without a separately approved protocol.

## 2. Threat model

Protect against:
- candidate agent reading hidden profile/oracle files;
- Harness² improver learning test labels through memory or traces;
- network access to public benchmark answer keys or external profile clues;
- model-generated text accidentally leaking profile fields in visible metadata;
- generator/template leakage across train/test;
- logs, environment variables, crash dumps or tool output exposing oracle values;
- data license violations or sensitive patient-content redistribution;
- recursive reward hacking or evaluator probing;
- accidental cloud spend or resource provisioning.

## 3. Data separation

A candidate process must not be able to access oracle storage. Directory naming and prompt instructions are insufficient. Use separate containers/process identities, mount only visible input read-only, use a write-only output sink, deny network by default, and keep evaluator/oracle credentials out of candidate environment. Evaluator should run after candidate output freeze.

## 4. Privacy and data minimization

Synthetic fictional data is preferred for the primary testbed. External corpora may contain sensitive patient discourse, social media content or personal information. Before acquisition, document source rights, consent/terms, purpose limitation, minimization, retention, access, deletion, and whether text can be redistributed. De-identification is not a guarantee of anonymity; rare narratives can be re-identifiable.

## 5. EU/Austria legal review (not legal advice)

Because the user is in Austria/EU, review GDPR and applicable Austrian law before handling real or sensitive human data. Text revealing health or mental-health information may constitute special-category personal data under GDPR Article 9, depending on context and identifiability. Research provisions/exemptions are conditional and do not automatically remove obligations. A DPIA may be required where processing is likely to result in high risk, especially for sensitive data or systematic evaluation/profiling. Assess lawful basis, Article 9 condition, purpose limitation, data minimization, transparency, security, processor agreements, international transfers, retention, and data subject rights with a qualified DPO/privacy counsel.

Assess EU AI Act applicability based on the actual system, provider/deployer role, intended purpose and deployment context. A research prototype may be treated differently from a marketed or operational system; do not assume a blanket research exemption. This is a technical research project, not a legal determination. Obtain legal/DPO review before real-person data or deployment.

## 6. Dataset governance

Keep a provenance and licence ledger. Verify terms for each dataset version and all underlying content. Dataset access does not imply redistribution rights. Keep raw files immutable; record hashes; store preprocessing lineage. Do not publish patient text or sensitive examples unless rights explicitly permit.

## 7. Cost and cloud governance

No Azure/GCP resource provisioning, Vertex model calls, Azure ML jobs, GPU allocation, storage provisioning or paid data acquisition without explicit user approval after a preflight that states provider, region, resource, expected duration, maximum spend, quota/credit assumptions, shutdown plan and alternatives. Never assume Azure for Students credit applies to Google Vertex AI.

## v0.3.0 implementation note

The project now includes `scripts/run_candidate_isolated.sh`, a rootless Podman starter that mounts one task file read-only and a fresh output directory writable, disables network, drops capabilities, uses a read-only container filesystem and applies basic resource limits. It refuses task/output paths under `private/` and `oracle/`. This is a practical starter, not a security certification or complete evaluator/result-collection architecture. Adversarial validation, secure output collection, log redaction and a restricted model gateway remain unfinished. See `adapters/harness2/NETWORK_ISOLATION.md` and `CODING_AGENT_IMPLEMENTATION_BRIEF.md`.
