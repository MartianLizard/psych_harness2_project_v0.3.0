# Scripts component

Permitted scripts are deterministic local utilities: schema validation, JSON formatting, visible-case loading, and output writing. Do not add scripts that crawl the repository, inspect environment variables, access oracle directories, call remote APIs, or score against hidden labels. Keep evaluator scripts outside the candidate-visible mount.
