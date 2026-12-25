# Hidden oracle storage

This directory is a **logical separation only** in the demo. Do not include real oracle files in a candidate-visible checkout or Harness² workspace. For actual experiments, move oracle data to a separate access-controlled location and give access only to the generator custodian and independent evaluator.

Oracle records should include person/profile assignment, profile sampler seed, generation intent, generator model/version/prompt hash, realization panel labels, and split membership. Never send these fields to the candidate.
