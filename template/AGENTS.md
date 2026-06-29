# Template Agent Rules

This repository is the reusable infrastructure and method layer for a
source-grounded research wiki.

## Public Boundary

- Do not add real papers, raw datasets, private project states, writing drafts, or audit logs.
- Use synthetic examples for tests, demos, and documentation.
- Keep all paths repository-relative and portable across Windows, Linux, and macOS.
- Run `python tools/wiki_public_profile.py audit --root . --format json` before exporting or publishing **from a private downstream repository**. This audit applies only when a `05_Index/public_template_profile.json` exists; a clean template clone does not ship one and does not require it.

## Operating Rules

- Keep `template/AGENTS.md` and `template/CLAUDE.md` synchronized.
- Prefer generic objects: Run, Project, Source, Evidence, Claim, Workflow, Artifact, Validation.
- Domain-specific fields belong in downstream plugins or private repositories.
- Synthetic evidence may demonstrate shape and workflow only; it must not be presented as a scientific fact.
