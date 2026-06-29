# Wiki Infra Template

This template contains reusable control-plane infrastructure for a
source-grounded research wiki. It is intentionally content-free: real papers,
real datasets, project decisions, audit logs, and writing drafts belong in a
private downstream wiki.

## Layers

```text
wiki-infra-template
    -> private research wiki
        -> project-specific research work
```

## Included Assets

- Tooling that is actually exported by the public profile: evidence/claim card
  handling, executor and executor adapters, supervisor, scientific review,
  language safety, path validation, benchmark runner, and the public export
  tool itself.
- Generic schemas for evidence cards, claim cards, executor attempts/results,
  supervisor decisions, scientific review, language safety, and context packets.
- Synthetic examples under `benchmarks/synthetic/`.

> Run Manifest, routing, and closure tooling (`wiki_run.py`, `wiki_route.py`,
> `wiki_close.py`) are **not** part of this export. Add them downstream only by
> extending the public profile allowlist after the audit passes.

## Excluded Assets

- Raw sources and experiment data.
- Real evidence cards, claim cards, project states, writing drafts, audit logs, and benchmark results.
- Local machine paths and private vault configuration.

## Minimum Checks

```bash
python -m unittest discover -s tests -v
```

The public profile audit is a private downstream repository publishing gate,
not a required check for a clean template clone unless that downstream
repository has added its own `public_template_profile.json`.
