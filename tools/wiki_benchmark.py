"""Benchmark Registry v1 validator (read-only).

This tool validates ``benchmarks/registry.json`` and every Suite manifest it
references against the contract documented in
``benchmarks/schema/benchmark_registry.schema.json`` and
``benchmarks/schema/benchmark_suite.schema.json``.

The validator is **read-only**: it never writes any file, never accesses the
network, never imports a third-party library, and never invokes any model. On
the same input it produces deterministic output (stable iteration order,
stable error codes). It exits with status 0 on success and a non-zero status
on the first failed run.

Usage::

    python tools/wiki_benchmark.py validate [--root .] [--registry benchmarks/registry.json] [--format text|json]

Error codes are stable identifiers prefixed with ``benchmark_`` and are part of
the public contract (the unit-test suite asserts on them).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Contract constants
# ---------------------------------------------------------------------------

REGISTRY_REL_PATH = "benchmarks/registry.json"
SCHEMA_VERSION = 1

REGISTRY_REQUIRED_KEYS = ("schema_version", "registry_id", "updated_at", "suites")
REGISTRY_OPTIONAL_KEYS = ("pending_records",)
REGISTRY_ALL_KEYS = REGISTRY_REQUIRED_KEYS + REGISTRY_OPTIONAL_KEYS

REGISTRY_SUITE_REQUIRED_KEYS = ("suite_id", "manifest", "status")
REGISTRY_SUITE_OPTIONAL_KEYS = ("title",)
REGISTRY_SUITE_ALL_KEYS = REGISTRY_SUITE_REQUIRED_KEYS + REGISTRY_SUITE_OPTIONAL_KEYS

PENDING_REQUIRED_KEYS = ("ref", "head_commit", "reason", "verification_status")
PENDING_OPTIONAL_KEYS = ("notes",)
PENDING_ALL_KEYS = PENDING_REQUIRED_KEYS + PENDING_OPTIONAL_KEYS

SUITE_REQUIRED_KEYS = (
    "schema_version",
    "suite_id",
    "title",
    "status",
    "benchmark_type",
    "comparability",
    "task",
    "environment",
    "rubric",
    "candidates",
)
SUITE_OPTIONAL_KEYS = ("candidate_count",)
SUITE_ALL_KEYS = SUITE_REQUIRED_KEYS + SUITE_OPTIONAL_KEYS

COMPARABILITY_KEYS = (
    "same_task_prompt",
    "same_model_family",
    "same_base_commit",
    "same_input_set",
    "same_rubric",
    "same_intervention_rules",
    "direct_score_comparison_allowed",
)

# ``direct_score_comparison_allowed`` may only be ``true`` when *every* key in
# this tuple is ``true``. ``same_model_family`` is intentionally excluded:
# cross-model leaderboards remain valid as long as the test fixture itself is
# fair. The validator enforces this invariant; downstream README / manifest
# text must agree.
DIRECT_COMPARISON_REQUIRED_FLAGS = (
    "same_task_prompt",
    "same_base_commit",
    "same_input_set",
    "same_rubric",
    "same_intervention_rules",
)

TASK_REQUIRED_KEYS = ("description",)
TASK_OPTIONAL_KEYS = ("prompt_file", "prompt_sha256")
TASK_ALL_KEYS = TASK_REQUIRED_KEYS + TASK_OPTIONAL_KEYS

ENVIRONMENT_KEYS = ("repository", "architecture_version")

RUBRIC_KEYS = ("source", "maximum_score")

CANDIDATE_REQUIRED_KEYS = (
    "candidate_id",
    "run_kind",
    "model",
    "execution",
    "git",
    "github",
    "evaluation",
    "verification_status",
    "merged_to_main",
)
CANDIDATE_OPTIONAL_KEYS = ("test_date", "notes")
CANDIDATE_ALL_KEYS = CANDIDATE_REQUIRED_KEYS + CANDIDATE_OPTIONAL_KEYS

MODEL_KEYS = ("family", "version")
EXECUTION_REQUIRED_KEYS = ("environment", "agent_client")
EXECUTION_OPTIONAL_KEYS = ("reviewer",)
EXECUTION_ALL_KEYS = EXECUTION_REQUIRED_KEYS + EXECUTION_OPTIONAL_KEYS

GIT_KEYS = ("branch", "head_commit", "base_commit")
GITHUB_KEYS = ("pull_request", "ci_status")
EVALUATION_KEYS = ("status", "score", "maximum_score", "score_source")

REGISTRY_STATUS_ENUM = (
    "planned",
    "running",
    "under_review",
    "completed",
    "superseded",
    "archived",
)
SUITE_STATUS_ENUM = REGISTRY_STATUS_ENUM
EVAL_STATUS_ENUM = ("planned", "running", "under_review", "scored", "withdrawn")
RUN_KIND_ENUM = ("initial", "reviewed", "repaired", "rerun")
VERIFICATION_STATUS_ENUM = ("verified", "partial", "unverified")
PENDING_VERIFICATION_ENUM = ("unverified", "partial")
SCORE_SOURCE_ENUM = ("historical_human_review", "ci_automated", "manual_rubric", "none")
CI_STATUS_ENUM = ("success", "failure", "mixed", "neutral", "pending", "unknown")

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    """A single validation finding.

    ``code`` is a stable error identifier (part of the public contract).
    ``severity`` is ``"error"`` (blocks the run) or ``"warning"``.
    ``path`` is the repository-relative POSIX path of the offending file.
    ``location`` is a free-form pointer (suite_id, candidate_id, key path).
    """

    code: str
    severity: str
    path: str
    location: str
    message: str


@dataclass
class ValidationResult:
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]


def _add(
    result: ValidationResult,
    code: str,
    path: str,
    location: str,
    message: str,
    severity: str = "error",
) -> None:
    result.findings.append(
        Finding(code=code, severity=severity, path=path, location=location, message=message)
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_strict_int(value: Any) -> bool:
    """True iff ``value`` is an int and NOT a bool.

    ``isinstance(True, int)`` is True in Python, but the contract requires
    booleans to be rejected when an integer is expected.
    """

    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    """True iff ``value`` is a bool. Excludes ``int`` values like 0/1."""

    return isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    """True iff ``value`` is an int or float and NOT a bool."""

    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_keys(
    obj: dict,
    required: tuple,
    allowed: tuple,
    *,
    code_missing: str,
    code_unknown: str,
    result: ValidationResult,
    path: str,
    location: str,
) -> None:
    """Report missing required keys and unknown keys in a deterministic order."""

    keys = sorted(obj.keys())
    for key in required:
        if key not in obj:
            _add(
                result,
                code_missing,
                path,
                location,
                f"missing required key '{key}'",
            )
    for key in keys:
        if key not in allowed:
            _add(
                result,
                code_unknown,
                path,
                location,
                f"unknown key '{key}'",
            )


def _resolve_relative(root: Path, rel: str) -> Path | None:
    """Resolve ``rel`` (a POSIX path) against ``root`` with fail-closed checks.

    Returns ``None`` when ``rel``:

    - is empty, not a string, contains a backslash, contains a ``..``/``.``/empty
      segment, is absolute, or does not start with ``benchmarks``;
    - resolves (via :py:meth:`Path.resolve`, which follows symlinks) to a
      location outside the on-disk ``benchmarks/`` directory under ``root``.

    The lexical checks alone are insufficient: a path like
    ``benchmarks/suites/external/suite.json`` is lexically clean even when
    ``benchmarks/suites/external`` is a symlink pointing outside the
    repository. The :py:meth:`Path.resolve` step is the fail-closed boundary
    against that symlink escape.

    Existence and file-vs-directory checks are NOT performed here. The caller
    separately reports ``benchmark_registry_manifest_missing`` for a
    non-existent path so that a typo in the manifest still produces a
    targeted error rather than the generic escape code.
    """

    if not isinstance(rel, str) or not rel:
        return None
    if "\\" in rel:
        return None
    if rel.startswith("/"):
        return None
    parts = rel.split("/")
    if any(p == ".." or p == "." or p == "" for p in parts):
        return None
    if parts[0] != "benchmarks":
        return None
    candidate = root / Path(*parts)
    try:
        benchmarks_root = (root / "benchmarks").resolve()
    except (OSError, RuntimeError):
        return None
    try:
        # ``resolve()`` (default ``strict=False``) follows every symlink in
        # the path it can, even if the leaf does not exist yet, which is
        # exactly what we need to detect a symlink-mediated escape from
        # ``benchmarks/`` regardless of whether the manifest leaf is
        # present on disk.
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    try:
        resolved.relative_to(benchmarks_root)
    except ValueError:
        return None
    return candidate


def _read_json(path: Path) -> tuple[Any, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"could not read {path}: {exc}"
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON ({exc.msg} at line {exc.lineno})"


# ---------------------------------------------------------------------------
# Registry validation
# ---------------------------------------------------------------------------


def validate_registry(root: Path, registry_rel_path: str = REGISTRY_REL_PATH) -> ValidationResult:
    """Validate the Benchmark Registry plus every referenced Suite manifest.

    The validator is independent of the working directory: ``root`` is the
    repository root, and all reported paths are POSIX-relative to ``root``.
    """

    result = ValidationResult()
    registry_path = root / registry_rel_path
    if not registry_path.exists():
        _add(
            result,
            "benchmark_registry_missing",
            registry_rel_path,
            "<registry>",
            f"benchmark registry file does not exist at {registry_rel_path}",
        )
        return result

    data, err = _read_json(registry_path)
    if err is not None:
        _add(
            result,
            "benchmark_registry_invalid_json",
            registry_rel_path,
            "<registry>",
            err,
        )
        return result

    if not isinstance(data, dict):
        _add(
            result,
            "benchmark_registry_not_object",
            registry_rel_path,
            "<registry>",
            "top-level value must be a JSON object",
        )
        return result

    _check_keys(
        data,
        REGISTRY_REQUIRED_KEYS,
        REGISTRY_ALL_KEYS,
        code_missing="benchmark_registry_missing_key",
        code_unknown="benchmark_registry_unknown_key",
        result=result,
        path=registry_rel_path,
        location="<registry>",
    )

    schema_version = data.get("schema_version")
    if not _is_strict_int(schema_version) or schema_version != SCHEMA_VERSION:
        _add(
            result,
            "benchmark_registry_invalid_schema_version",
            registry_rel_path,
            "schema_version",
            f"schema_version must be the integer literal {SCHEMA_VERSION}, got {type(schema_version).__name__} value {schema_version!r}",
        )

    registry_id = data.get("registry_id")
    if not isinstance(registry_id, str) or not registry_id.strip():
        _add(
            result,
            "benchmark_registry_invalid_id",
            registry_rel_path,
            "registry_id",
            "registry_id must be a non-empty string",
        )

    updated_at = data.get("updated_at")
    if not isinstance(updated_at, str) or not DATE_RE.match(updated_at or ""):
        _add(
            result,
            "benchmark_registry_invalid_updated_at",
            registry_rel_path,
            "updated_at",
            "updated_at must match YYYY-MM-DD",
        )

    suites = data.get("suites")
    if not isinstance(suites, list):
        _add(
            result,
            "benchmark_registry_suites_not_array",
            registry_rel_path,
            "suites",
            "suites must be a JSON array",
        )
        suites = []

    seen_suite_ids: dict[str, int] = {}
    seen_manifests: dict[str, int] = {}
    # branch -> "<suite_id> candidates[<idx>]" for pending overlap detection.
    candidate_branch_owners: dict[str, str] = {}
    # Registry-wide Candidate identity indexes. Every Suite shares these so
    # that a clone in a *different* Suite is rejected just like a clone in
    # the same Suite. The owner string carries enough context to point the
    # human at the prior declaration.
    global_candidate_ids: dict[str, str] = {}
    global_identity_pair: dict[tuple[str, str], str] = {}
    global_identity_triple: dict[tuple[str, str, str], str] = {}

    for idx, entry in enumerate(suites):
        loc = f"suites[{idx}]"
        if not isinstance(entry, dict):
            _add(
                result,
                "benchmark_registry_suite_not_object",
                registry_rel_path,
                loc,
                f"suite entry must be a JSON object, got {type(entry).__name__}",
            )
            continue
        _check_keys(
            entry,
            REGISTRY_SUITE_REQUIRED_KEYS,
            REGISTRY_SUITE_ALL_KEYS,
            code_missing="benchmark_registry_suite_missing_key",
            code_unknown="benchmark_registry_suite_unknown_key",
            result=result,
            path=registry_rel_path,
            location=loc,
        )

        suite_id = entry.get("suite_id")
        if not isinstance(suite_id, str) or not suite_id.strip():
            _add(
                result,
                "benchmark_registry_suite_invalid_id",
                registry_rel_path,
                loc,
                "suite_id must be a non-empty string",
            )
        else:
            if suite_id in seen_suite_ids:
                _add(
                    result,
                    "benchmark_registry_duplicate_suite_id",
                    registry_rel_path,
                    loc,
                    f"suite_id '{suite_id}' is already declared at suites[{seen_suite_ids[suite_id]}]",
                )
            else:
                seen_suite_ids[suite_id] = idx

        status = entry.get("status")
        if status not in REGISTRY_STATUS_ENUM:
            _add(
                result,
                "benchmark_registry_suite_invalid_status",
                registry_rel_path,
                loc,
                f"status must be one of {sorted(REGISTRY_STATUS_ENUM)}, got {status!r}",
            )

        manifest = entry.get("manifest")
        manifest_path: Path | None = None
        if not isinstance(manifest, str) or not manifest:
            _add(
                result,
                "benchmark_registry_suite_invalid_manifest",
                registry_rel_path,
                loc,
                "manifest must be a non-empty repository-relative POSIX path under benchmarks/",
            )
        else:
            manifest_path = _resolve_relative(root, manifest)
            if manifest_path is None:
                _add(
                    result,
                    "benchmark_registry_manifest_path_escape",
                    registry_rel_path,
                    loc,
                    f"manifest '{manifest}' is not a clean repository-relative POSIX path under benchmarks/",
                )
            else:
                if manifest in seen_manifests:
                    _add(
                        result,
                        "benchmark_registry_duplicate_manifest",
                        registry_rel_path,
                        loc,
                        f"manifest '{manifest}' is already referenced at suites[{seen_manifests[manifest]}]",
                    )
                else:
                    seen_manifests[manifest] = idx
                if not manifest_path.is_file():
                    _add(
                        result,
                        "benchmark_registry_manifest_missing",
                        registry_rel_path,
                        loc,
                        f"manifest '{manifest}' does not resolve to an existing regular file",
                    )

        # Recurse into the suite manifest if path resolved and exists.
        if (
            manifest_path is not None
            and manifest_path.is_file()
            and isinstance(suite_id, str)
            and isinstance(status, str)
        ):
            suite_branches = _validate_suite_manifest(
                root=root,
                manifest_rel=manifest if isinstance(manifest, str) else "",
                manifest_path=manifest_path,
                registry_suite_id=suite_id,
                registry_status=status,
                result=result,
                global_candidate_ids=global_candidate_ids,
                global_identity_pair=global_identity_pair,
                global_identity_triple=global_identity_triple,
            )
            for branch_name, cand_idx in suite_branches.items():
                # Two Suites may legitimately reference the same branch under
                # different run_kinds, so only record the first owner; the
                # pending-overlap check below treats any owner as sufficient.
                candidate_branch_owners.setdefault(
                    branch_name, f"{suite_id} candidates[{cand_idx}]"
                )

    pending = data.get("pending_records")
    if pending is not None:
        if not isinstance(pending, list):
            _add(
                result,
                "benchmark_registry_pending_not_array",
                registry_rel_path,
                "pending_records",
                "pending_records must be a JSON array if present",
            )
        else:
            seen_pending_refs: dict[str, int] = {}
            for idx, entry in enumerate(pending):
                loc = f"pending_records[{idx}]"
                if not isinstance(entry, dict):
                    _add(
                        result,
                        "benchmark_registry_pending_not_object",
                        registry_rel_path,
                        loc,
                        f"pending entry must be a JSON object, got {type(entry).__name__}",
                    )
                    continue
                _check_keys(
                    entry,
                    PENDING_REQUIRED_KEYS,
                    PENDING_ALL_KEYS,
                    code_missing="benchmark_registry_pending_missing_key",
                    code_unknown="benchmark_registry_pending_unknown_key",
                    result=result,
                    path=registry_rel_path,
                    location=loc,
                )
                ref = entry.get("ref")
                if not isinstance(ref, str) or not ref.strip():
                    _add(
                        result,
                        "benchmark_registry_pending_invalid_ref",
                        registry_rel_path,
                        loc,
                        "ref must be a non-empty string",
                    )
                else:
                    if ref in seen_pending_refs:
                        _add(
                            result,
                            "benchmark_registry_pending_duplicate_ref",
                            registry_rel_path,
                            loc,
                            f"ref '{ref}' is already declared at pending_records[{seen_pending_refs[ref]}]",
                        )
                    else:
                        seen_pending_refs[ref] = idx

                head_commit = entry.get("head_commit")
                if head_commit is not None and not (
                    isinstance(head_commit, str) and SHA40_RE.match(head_commit)
                ):
                    _add(
                        result,
                        "benchmark_registry_pending_invalid_head_commit",
                        registry_rel_path,
                        loc,
                        "head_commit must be a 40-char lowercase hex SHA or null",
                    )

                reason = entry.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    _add(
                        result,
                        "benchmark_registry_pending_invalid_reason",
                        registry_rel_path,
                        loc,
                        "reason must be a non-empty string",
                    )

                vstatus = entry.get("verification_status")
                if vstatus not in PENDING_VERIFICATION_ENUM:
                    _add(
                        result,
                        "benchmark_registry_pending_invalid_verification_status",
                        registry_rel_path,
                        loc,
                        f"verification_status must be one of {sorted(PENDING_VERIFICATION_ENUM)}, got {vstatus!r}",
                    )

                # A branch ref cannot simultaneously be a Suite Candidate and a
                # pending record. Pending means "not yet promoted"; overlap
                # would let a ref claim two contradictory identities at once.
                if (
                    isinstance(ref, str)
                    and ref.strip()
                    and ref in candidate_branch_owners
                ):
                    _add(
                        result,
                        "benchmark_registry_pending_overlaps_candidate",
                        registry_rel_path,
                        loc,
                        f"ref '{ref}' is already a Candidate branch in {candidate_branch_owners[ref]}; a ref cannot be both a Candidate and a pending record",
                    )

    return result


# ---------------------------------------------------------------------------
# Suite manifest validation
# ---------------------------------------------------------------------------


def _validate_suite_manifest(
    *,
    root: Path,
    manifest_rel: str,
    manifest_path: Path,
    registry_suite_id: str,
    registry_status: str,
    result: ValidationResult,
    global_candidate_ids: dict[str, str],
    global_identity_pair: dict[tuple[str, str], str],
    global_identity_triple: dict[tuple[str, str, str], str],
) -> dict[str, int]:
    """Validate a single Suite manifest and reconcile it against the registry.

    Returns a mapping ``branch -> first candidate index`` for every Candidate
    in this Suite that declared a non-empty ``git.branch``. The caller uses
    that mapping to detect overlap with ``registry.json#/pending_records``.

    The three ``global_*`` dictionaries are mutated in place and shared
    across every Suite in the registry. They implement Registry-wide
    identity uniqueness: a Candidate cannot reuse an identity declared by
    any other Suite. The intra-Suite indexes still flag clones inside the
    same manifest first, so error attribution stays local when possible.
    """

    data, err = _read_json(manifest_path)
    if err is not None:
        _add(
            result,
            "benchmark_suite_invalid_json",
            manifest_rel,
            "<suite>",
            err,
        )
        return {}

    if not isinstance(data, dict):
        _add(
            result,
            "benchmark_suite_not_object",
            manifest_rel,
            "<suite>",
            "suite manifest top-level value must be a JSON object",
        )
        return {}

    _check_keys(
        data,
        SUITE_REQUIRED_KEYS,
        SUITE_ALL_KEYS,
        code_missing="benchmark_suite_missing_key",
        code_unknown="benchmark_suite_unknown_key",
        result=result,
        path=manifest_rel,
        location="<suite>",
    )

    schema_version = data.get("schema_version")
    if not _is_strict_int(schema_version) or schema_version != SCHEMA_VERSION:
        _add(
            result,
            "benchmark_suite_invalid_schema_version",
            manifest_rel,
            "schema_version",
            f"schema_version must be the integer literal {SCHEMA_VERSION}, got {type(schema_version).__name__} value {schema_version!r}",
        )

    suite_id = data.get("suite_id")
    if not isinstance(suite_id, str) or not suite_id.strip():
        _add(
            result,
            "benchmark_suite_invalid_id",
            manifest_rel,
            "suite_id",
            "suite_id must be a non-empty string",
        )
    elif suite_id != registry_suite_id:
        _add(
            result,
            "benchmark_suite_id_mismatch",
            manifest_rel,
            "suite_id",
            f"suite manifest suite_id '{suite_id}' does not match registry entry '{registry_suite_id}'",
        )

    title = data.get("title")
    if not isinstance(title, str) or not title.strip():
        _add(
            result,
            "benchmark_suite_invalid_title",
            manifest_rel,
            "title",
            "title must be a non-empty string",
        )

    status = data.get("status")
    if status not in SUITE_STATUS_ENUM:
        _add(
            result,
            "benchmark_suite_invalid_status",
            manifest_rel,
            "status",
            f"status must be one of {sorted(SUITE_STATUS_ENUM)}, got {status!r}",
        )

    if isinstance(status, str) and status in SUITE_STATUS_ENUM and status != registry_status:
        _add(
            result,
            "benchmark_suite_status_mismatch",
            manifest_rel,
            "status",
            f"suite manifest status '{status}' does not match registry entry status '{registry_status}'",
        )

    benchmark_type = data.get("benchmark_type")
    if not isinstance(benchmark_type, str) or not benchmark_type.strip():
        _add(
            result,
            "benchmark_suite_invalid_type",
            manifest_rel,
            "benchmark_type",
            "benchmark_type must be a non-empty string",
        )

    comparability = data.get("comparability")
    comparability_ok = False
    direct_score_comparison_allowed = False
    if not isinstance(comparability, dict):
        _add(
            result,
            "benchmark_suite_comparability_not_object",
            manifest_rel,
            "comparability",
            "comparability must be a JSON object",
        )
    else:
        _check_keys(
            comparability,
            COMPARABILITY_KEYS,
            COMPARABILITY_KEYS,
            code_missing="benchmark_suite_comparability_missing_key",
            code_unknown="benchmark_suite_comparability_unknown_key",
            result=result,
            path=manifest_rel,
            location="comparability",
        )
        all_bool = True
        for key in COMPARABILITY_KEYS:
            if key in comparability and not _is_strict_bool(comparability[key]):
                _add(
                    result,
                    "benchmark_suite_comparability_invalid_value",
                    manifest_rel,
                    f"comparability.{key}",
                    f"{key} must be a strict boolean (no truthy ints)",
                )
                all_bool = False
        if all_bool and all(k in comparability for k in COMPARABILITY_KEYS):
            comparability_ok = True
            direct_score_comparison_allowed = bool(
                comparability.get("direct_score_comparison_allowed", False)
            )

    task = data.get("task")
    if not isinstance(task, dict):
        _add(
            result,
            "benchmark_suite_task_not_object",
            manifest_rel,
            "task",
            "task must be a JSON object",
        )
    else:
        _check_keys(
            task,
            TASK_REQUIRED_KEYS,
            TASK_ALL_KEYS,
            code_missing="benchmark_suite_task_missing_key",
            code_unknown="benchmark_suite_task_unknown_key",
            result=result,
            path=manifest_rel,
            location="task",
        )
        description = task.get("description")
        if not isinstance(description, str) or not description.strip():
            _add(
                result,
                "benchmark_suite_task_invalid_description",
                manifest_rel,
                "task.description",
                "task.description must be a non-empty string",
            )
        prompt_file = task.get("prompt_file")
        if prompt_file is not None and not (
            isinstance(prompt_file, str) and prompt_file.strip()
        ):
            _add(
                result,
                "benchmark_suite_task_invalid_prompt_file",
                manifest_rel,
                "task.prompt_file",
                "task.prompt_file must be a non-empty string or null",
            )
        prompt_sha = task.get("prompt_sha256")
        if prompt_sha is not None and not (
            isinstance(prompt_sha, str) and SHA256_RE.match(prompt_sha)
        ):
            _add(
                result,
                "benchmark_suite_task_invalid_prompt_sha256",
                manifest_rel,
                "task.prompt_sha256",
                "task.prompt_sha256 must be a 64-char lowercase hex digest or null",
            )

    environment = data.get("environment")
    if not isinstance(environment, dict):
        _add(
            result,
            "benchmark_suite_environment_not_object",
            manifest_rel,
            "environment",
            "environment must be a JSON object",
        )
    else:
        _check_keys(
            environment,
            ENVIRONMENT_KEYS,
            ENVIRONMENT_KEYS,
            code_missing="benchmark_suite_environment_missing_key",
            code_unknown="benchmark_suite_environment_unknown_key",
            result=result,
            path=manifest_rel,
            location="environment",
        )
        for key in ENVIRONMENT_KEYS:
            value = environment.get(key)
            if not isinstance(value, str) or not value.strip():
                _add(
                    result,
                    "benchmark_suite_environment_invalid_value",
                    manifest_rel,
                    f"environment.{key}",
                    f"environment.{key} must be a non-empty string",
                )

    rubric = data.get("rubric")
    rubric_max: int | None = None
    if not isinstance(rubric, dict):
        _add(
            result,
            "benchmark_suite_rubric_not_object",
            manifest_rel,
            "rubric",
            "rubric must be a JSON object",
        )
    else:
        _check_keys(
            rubric,
            RUBRIC_KEYS,
            RUBRIC_KEYS,
            code_missing="benchmark_suite_rubric_missing_key",
            code_unknown="benchmark_suite_rubric_unknown_key",
            result=result,
            path=manifest_rel,
            location="rubric",
        )
        source = rubric.get("source")
        if not isinstance(source, str) or not source.strip():
            _add(
                result,
                "benchmark_suite_rubric_invalid_source",
                manifest_rel,
                "rubric.source",
                "rubric.source must be a non-empty string",
            )
        max_score = rubric.get("maximum_score")
        if not _is_strict_int(max_score) or max_score < 1:
            _add(
                result,
                "benchmark_suite_rubric_invalid_maximum",
                manifest_rel,
                "rubric.maximum_score",
                "rubric.maximum_score must be a positive integer",
            )
        else:
            rubric_max = max_score

    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        _add(
            result,
            "benchmark_suite_candidates_not_array",
            manifest_rel,
            "candidates",
            "candidates must be a JSON array",
        )
        candidates = []

    candidate_count = data.get("candidate_count")
    if "candidate_count" in data:
        if not _is_strict_int(candidate_count) or candidate_count < 0:
            _add(
                result,
                "benchmark_suite_candidate_count_invalid",
                manifest_rel,
                "candidate_count",
                "candidate_count must be a non-negative integer if present",
            )
        elif candidate_count != len(candidates):
            _add(
                result,
                "benchmark_suite_candidate_count_mismatch",
                manifest_rel,
                "candidate_count",
                f"candidate_count={candidate_count} does not equal len(candidates)={len(candidates)}",
            )

    seen_candidate_ids: dict[str, int] = {}
    # Identity reuse tracking. Two Candidates that reuse the same head_commit
    # under the same run_kind, or the same branch+head_commit+run_kind triple,
    # are almost always the same execution claimed twice. Both flag.
    seen_identity_pair: dict[tuple[str, str], int] = {}
    seen_identity_triple: dict[tuple[str, str, str], int] = {}
    # Branches claimed by Candidates. Used to reject overlap with pending refs.
    candidate_branches: dict[str, int] = {}
    has_running_candidate = False
    has_non_terminal_candidate = False
    has_any_candidate = False

    for idx, candidate in enumerate(candidates):
        loc = f"candidates[{idx}]"
        if not isinstance(candidate, dict):
            _add(
                result,
                "benchmark_suite_candidate_not_object",
                manifest_rel,
                loc,
                "candidate must be a JSON object",
            )
            continue
        has_any_candidate = True
        _check_keys(
            candidate,
            CANDIDATE_REQUIRED_KEYS,
            CANDIDATE_ALL_KEYS,
            code_missing="benchmark_suite_candidate_missing_key",
            code_unknown="benchmark_suite_candidate_unknown_key",
            result=result,
            path=manifest_rel,
            location=loc,
        )
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            _add(
                result,
                "benchmark_suite_candidate_invalid_id",
                manifest_rel,
                loc,
                "candidate_id must be a non-empty string",
            )
        else:
            if candidate_id in seen_candidate_ids:
                _add(
                    result,
                    "benchmark_suite_duplicate_candidate_id",
                    manifest_rel,
                    loc,
                    f"candidate_id '{candidate_id}' is already declared at candidates[{seen_candidate_ids[candidate_id]}]",
                )
            else:
                seen_candidate_ids[candidate_id] = idx
            # Registry-global uniqueness. The intra-Suite check above fires
            # first when both clones live in the same manifest, so we only
            # add the cross-Suite code when the prior owner is in a
            # *different* Suite. ``setdefault`` keeps the first global owner.
            prior_owner = global_candidate_ids.get(candidate_id)
            if prior_owner is not None and not prior_owner.startswith(
                f"{registry_suite_id} "
            ):
                _add(
                    result,
                    "benchmark_registry_duplicate_candidate_id_across_suites",
                    manifest_rel,
                    loc,
                    f"candidate_id '{candidate_id}' is already declared in {prior_owner}",
                )
            else:
                global_candidate_ids.setdefault(
                    candidate_id, f"{registry_suite_id} candidates[{idx}]"
                )

        run_kind = candidate.get("run_kind")
        if run_kind not in RUN_KIND_ENUM:
            _add(
                result,
                "benchmark_suite_candidate_invalid_run_kind",
                manifest_rel,
                f"{loc}.run_kind",
                f"run_kind must be one of {sorted(RUN_KIND_ENUM)}, got {run_kind!r}",
            )

        # model: family + version (version may be null)
        model = candidate.get("model")
        if not isinstance(model, dict):
            _add(
                result,
                "benchmark_suite_candidate_model_not_object",
                manifest_rel,
                f"{loc}.model",
                "candidate.model must be a JSON object",
            )
        else:
            _check_keys(
                model,
                MODEL_KEYS,
                MODEL_KEYS,
                code_missing="benchmark_suite_candidate_model_missing_key",
                code_unknown="benchmark_suite_candidate_model_unknown_key",
                result=result,
                path=manifest_rel,
                location=f"{loc}.model",
            )
            family = model.get("family")
            if not isinstance(family, str) or not family.strip():
                _add(
                    result,
                    "benchmark_suite_candidate_model_invalid_family",
                    manifest_rel,
                    f"{loc}.model.family",
                    "model.family must be a non-empty string",
                )
            version = model.get("version")
            if version is not None and not (
                isinstance(version, str) and version.strip()
            ):
                _add(
                    result,
                    "benchmark_suite_candidate_model_invalid_version",
                    manifest_rel,
                    f"{loc}.model.version",
                    "model.version must be a non-empty string or null",
                )

        # execution: environment + agent_client (+ optional reviewer)
        execution = candidate.get("execution")
        if not isinstance(execution, dict):
            _add(
                result,
                "benchmark_suite_candidate_execution_not_object",
                manifest_rel,
                f"{loc}.execution",
                "candidate.execution must be a JSON object",
            )
        else:
            _check_keys(
                execution,
                EXECUTION_REQUIRED_KEYS,
                EXECUTION_ALL_KEYS,
                code_missing="benchmark_suite_candidate_execution_missing_key",
                code_unknown="benchmark_suite_candidate_execution_unknown_key",
                result=result,
                path=manifest_rel,
                location=f"{loc}.execution",
            )
            for key in EXECUTION_REQUIRED_KEYS:
                value = execution.get(key)
                if value is not None and not (
                    isinstance(value, str) and value.strip()
                ):
                    _add(
                        result,
                        "benchmark_suite_candidate_execution_invalid_value",
                        manifest_rel,
                        f"{loc}.execution.{key}",
                        f"execution.{key} must be a non-empty string or null",
                    )
            reviewer = execution.get("reviewer")
            if reviewer is not None and not (
                isinstance(reviewer, str) and reviewer.strip()
            ):
                _add(
                    result,
                    "benchmark_suite_candidate_execution_invalid_reviewer",
                    manifest_rel,
                    f"{loc}.execution.reviewer",
                    "execution.reviewer must be a non-empty string or null",
                )

        # git block
        git = candidate.get("git")
        if not isinstance(git, dict):
            _add(
                result,
                "benchmark_suite_candidate_git_not_object",
                manifest_rel,
                f"{loc}.git",
                "candidate.git must be a JSON object",
            )
        else:
            _check_keys(
                git,
                GIT_KEYS,
                GIT_KEYS,
                code_missing="benchmark_suite_candidate_git_missing_key",
                code_unknown="benchmark_suite_candidate_git_unknown_key",
                result=result,
                path=manifest_rel,
                location=f"{loc}.git",
            )
            branch = git.get("branch")
            if branch is not None and not (
                isinstance(branch, str) and branch.strip()
            ):
                _add(
                    result,
                    "benchmark_suite_candidate_git_invalid_branch",
                    manifest_rel,
                    f"{loc}.git.branch",
                    "git.branch must be a non-empty string or null",
                )
            for key in ("head_commit", "base_commit"):
                value = git.get(key)
                if value is not None and not (
                    isinstance(value, str) and SHA40_RE.match(value)
                ):
                    _add(
                        result,
                        "benchmark_suite_candidate_git_invalid_sha",
                        manifest_rel,
                        f"{loc}.git.{key}",
                        f"git.{key} must be a 40-char lowercase hex SHA or null",
                    )

        # github block
        github = candidate.get("github")
        if not isinstance(github, dict):
            _add(
                result,
                "benchmark_suite_candidate_github_not_object",
                manifest_rel,
                f"{loc}.github",
                "candidate.github must be a JSON object",
            )
        else:
            _check_keys(
                github,
                GITHUB_KEYS,
                GITHUB_KEYS,
                code_missing="benchmark_suite_candidate_github_missing_key",
                code_unknown="benchmark_suite_candidate_github_unknown_key",
                result=result,
                path=manifest_rel,
                location=f"{loc}.github",
            )
            pr = github.get("pull_request")
            if pr is not None and not (_is_strict_int(pr) and pr >= 1):
                _add(
                    result,
                    "benchmark_suite_candidate_github_invalid_pr",
                    manifest_rel,
                    f"{loc}.github.pull_request",
                    "github.pull_request must be a positive integer or null",
                )
            ci_status = github.get("ci_status")
            if ci_status is not None and ci_status not in CI_STATUS_ENUM:
                _add(
                    result,
                    "benchmark_suite_candidate_github_invalid_ci_status",
                    manifest_rel,
                    f"{loc}.github.ci_status",
                    f"github.ci_status must be one of {sorted(CI_STATUS_ENUM)} or null, got {ci_status!r}",
                )

        # evaluation block
        evaluation = candidate.get("evaluation")
        eval_status: str | None = None
        score: Any = None
        max_for_candidate: int | None = None
        if not isinstance(evaluation, dict):
            _add(
                result,
                "benchmark_suite_candidate_evaluation_not_object",
                manifest_rel,
                f"{loc}.evaluation",
                "candidate.evaluation must be a JSON object",
            )
        else:
            _check_keys(
                evaluation,
                EVALUATION_KEYS,
                EVALUATION_KEYS,
                code_missing="benchmark_suite_candidate_evaluation_missing_key",
                code_unknown="benchmark_suite_candidate_evaluation_unknown_key",
                result=result,
                path=manifest_rel,
                location=f"{loc}.evaluation",
            )
            eval_status = evaluation.get("status")
            if eval_status not in EVAL_STATUS_ENUM:
                _add(
                    result,
                    "benchmark_suite_candidate_evaluation_invalid_status",
                    manifest_rel,
                    f"{loc}.evaluation.status",
                    f"evaluation.status must be one of {sorted(EVAL_STATUS_ENUM)}, got {eval_status!r}",
                )
            score = evaluation.get("score")
            if score is not None and not _is_strict_number(score):
                _add(
                    result,
                    "benchmark_suite_candidate_evaluation_invalid_score",
                    manifest_rel,
                    f"{loc}.evaluation.score",
                    "evaluation.score must be a non-negative number or null",
                )
            elif _is_strict_number(score) and score < 0:
                _add(
                    result,
                    "benchmark_suite_candidate_evaluation_invalid_score",
                    manifest_rel,
                    f"{loc}.evaluation.score",
                    "evaluation.score must be a non-negative number",
                )
            max_for_candidate = evaluation.get("maximum_score")
            if max_for_candidate is not None and not (
                _is_strict_int(max_for_candidate) and max_for_candidate >= 1
            ):
                _add(
                    result,
                    "benchmark_suite_candidate_evaluation_invalid_maximum",
                    manifest_rel,
                    f"{loc}.evaluation.maximum_score",
                    "evaluation.maximum_score must be a positive integer or null",
                )
            score_source = evaluation.get("score_source")
            if score_source is not None and score_source not in SCORE_SOURCE_ENUM:
                _add(
                    result,
                    "benchmark_suite_candidate_evaluation_invalid_score_source",
                    manifest_rel,
                    f"{loc}.evaluation.score_source",
                    f"evaluation.score_source must be one of {sorted(SCORE_SOURCE_ENUM)} or null, got {score_source!r}",
                )

            # Score-vs-maximum
            if (
                _is_strict_number(score)
                and _is_strict_int(max_for_candidate)
                and score > max_for_candidate
            ):
                _add(
                    result,
                    "benchmark_suite_candidate_score_above_maximum",
                    manifest_rel,
                    f"{loc}.evaluation.score",
                    f"evaluation.score {score} exceeds candidate maximum {max_for_candidate}",
                )
            if (
                _is_strict_int(rubric_max)
                and _is_strict_int(max_for_candidate)
                and max_for_candidate != rubric_max
            ):
                _add(
                    result,
                    "benchmark_suite_candidate_maximum_mismatch",
                    manifest_rel,
                    f"{loc}.evaluation.maximum_score",
                    f"evaluation.maximum_score {max_for_candidate} does not equal rubric.maximum_score {rubric_max}",
                )

            # Score absent but evaluation pretends to be final.
            if score is None and eval_status == "scored":
                _add(
                    result,
                    "benchmark_suite_candidate_scored_without_score",
                    manifest_rel,
                    f"{loc}.evaluation",
                    "evaluation.status is 'scored' but evaluation.score is null",
                )
            if score is None and score_source not in (None, "none"):
                _add(
                    result,
                    "benchmark_suite_candidate_score_source_without_score",
                    manifest_rel,
                    f"{loc}.evaluation",
                    f"evaluation.score is null but evaluation.score_source is {score_source!r}",
                )

            # Reverse direction: if score IS set, the rest of the evaluation
            # block must agree that scoring really happened.
            if _is_strict_number(score):
                if eval_status != "scored":
                    _add(
                        result,
                        "benchmark_suite_candidate_score_without_scored_status",
                        manifest_rel,
                        f"{loc}.evaluation.status",
                        f"evaluation.score is {score} but evaluation.status is {eval_status!r}; expected 'scored'",
                    )
                if score_source in (None, "none"):
                    _add(
                        result,
                        "benchmark_suite_candidate_score_without_source",
                        manifest_rel,
                        f"{loc}.evaluation.score_source",
                        f"evaluation.score is {score} but evaluation.score_source is {score_source!r}; expected a real source enum",
                    )
                if max_for_candidate is None:
                    _add(
                        result,
                        "benchmark_suite_candidate_score_without_maximum",
                        manifest_rel,
                        f"{loc}.evaluation.maximum_score",
                        "evaluation.score is set but evaluation.maximum_score is null",
                    )
                if (
                    rubric_max is not None
                    and max_for_candidate is not None
                    and _is_strict_int(max_for_candidate)
                    and max_for_candidate != rubric_max
                ):
                    # Already covered by maximum_mismatch above when both sides
                    # are ints. Keep the loop deterministic.
                    pass

            if eval_status == "running":
                has_running_candidate = True
            if eval_status in ("planned", "running", "under_review"):
                has_non_terminal_candidate = True

        verification_status = candidate.get("verification_status")
        if verification_status not in VERIFICATION_STATUS_ENUM:
            _add(
                result,
                "benchmark_suite_candidate_invalid_verification_status",
                manifest_rel,
                f"{loc}.verification_status",
                f"verification_status must be one of {sorted(VERIFICATION_STATUS_ENUM)}, got {verification_status!r}",
            )

        # Unverified Candidates must NOT live inside any Suite — they belong in
        # registry.json#/pending_records.
        if verification_status == "unverified":
            _add(
                result,
                "benchmark_suite_candidate_unverified_in_suite",
                manifest_rel,
                f"{loc}.verification_status",
                "verification_status='unverified' is forbidden inside a Suite; "
                "unverified branch refs must live in registry.json#/pending_records",
            )

        # Verified Candidates must carry a fully resolved identity. Null fields
        # are only permitted under verification_status='partial'.
        if verification_status == "verified":
            verified_required = {
                f"{loc}.model.version": (
                    isinstance(model, dict)
                    and isinstance(model.get("version"), str)
                    and bool(model.get("version", "").strip())
                ),
                f"{loc}.execution.environment": (
                    isinstance(execution, dict)
                    and isinstance(execution.get("environment"), str)
                    and bool(execution.get("environment", "").strip())
                ),
                f"{loc}.execution.agent_client": (
                    isinstance(execution, dict)
                    and isinstance(execution.get("agent_client"), str)
                    and bool(execution.get("agent_client", "").strip())
                ),
                f"{loc}.git.branch": (
                    isinstance(git, dict)
                    and isinstance(git.get("branch"), str)
                    and bool(git.get("branch", "").strip())
                ),
                f"{loc}.git.head_commit": (
                    isinstance(git, dict)
                    and isinstance(git.get("head_commit"), str)
                    and bool(SHA40_RE.match(git.get("head_commit") or ""))
                ),
                f"{loc}.git.base_commit": (
                    isinstance(git, dict)
                    and isinstance(git.get("base_commit"), str)
                    and bool(SHA40_RE.match(git.get("base_commit") or ""))
                ),
            }
            for field_loc, ok in verified_required.items():
                if not ok:
                    _add(
                        result,
                        "benchmark_suite_candidate_verified_field_missing",
                        manifest_rel,
                        field_loc,
                        "verification_status='verified' requires this field to be a non-empty, contract-valid value (no null, no placeholder)",
                    )

        merged = candidate.get("merged_to_main")
        if not _is_strict_bool(merged):
            _add(
                result,
                "benchmark_suite_candidate_invalid_merged_flag",
                manifest_rel,
                f"{loc}.merged_to_main",
                "merged_to_main must be a strict boolean (no truthy ints)",
            )

        test_date = candidate.get("test_date")
        if test_date is not None and not (
            isinstance(test_date, str) and DATE_RE.match(test_date)
        ):
            _add(
                result,
                "benchmark_suite_candidate_invalid_test_date",
                manifest_rel,
                f"{loc}.test_date",
                "test_date must match YYYY-MM-DD or be null",
            )

        # Identity reuse detection. Two Candidates that share the same
        # (head_commit, run_kind), or the same (branch, head_commit, run_kind)
        # triple, are almost certainly the same execution registered twice.
        # The intra-Suite indexes flag a clone inside one manifest; the
        # ``global_*`` indexes catch the same identity reappearing in a
        # different Suite. Null head_commit is exempt — multiple "partial"
        # historical Candidates legitimately share head_commit=null.
        head_commit_val = git.get("head_commit") if isinstance(git, dict) else None
        branch_val = git.get("branch") if isinstance(git, dict) else None
        run_kind_val = candidate.get("run_kind")
        if (
            isinstance(head_commit_val, str)
            and SHA40_RE.match(head_commit_val)
            and isinstance(run_kind_val, str)
            and run_kind_val in RUN_KIND_ENUM
        ):
            pair = (head_commit_val, run_kind_val)
            if pair in seen_identity_pair:
                _add(
                    result,
                    "benchmark_suite_candidate_duplicate_head_runkind",
                    manifest_rel,
                    loc,
                    f"head_commit={head_commit_val} with run_kind={run_kind_val!r} is already declared at candidates[{seen_identity_pair[pair]}]",
                )
            else:
                seen_identity_pair[pair] = idx
            prior_pair_owner = global_identity_pair.get(pair)
            if prior_pair_owner is not None and not prior_pair_owner.startswith(
                f"{registry_suite_id} "
            ):
                _add(
                    result,
                    "benchmark_registry_duplicate_head_runkind_across_suites",
                    manifest_rel,
                    loc,
                    f"head_commit={head_commit_val} with run_kind={run_kind_val!r} is already declared in {prior_pair_owner}",
                )
            else:
                global_identity_pair.setdefault(
                    pair, f"{registry_suite_id} candidates[{idx}]"
                )
            if isinstance(branch_val, str) and branch_val.strip():
                triple = (branch_val, head_commit_val, run_kind_val)
                if triple in seen_identity_triple:
                    _add(
                        result,
                        "benchmark_suite_candidate_duplicate_branch_head_runkind",
                        manifest_rel,
                        loc,
                        f"(branch={branch_val}, head_commit={head_commit_val}, run_kind={run_kind_val!r}) is already declared at candidates[{seen_identity_triple[triple]}]",
                    )
                else:
                    seen_identity_triple[triple] = idx
                prior_triple_owner = global_identity_triple.get(triple)
                if prior_triple_owner is not None and not prior_triple_owner.startswith(
                    f"{registry_suite_id} "
                ):
                    _add(
                        result,
                        "benchmark_registry_duplicate_branch_head_runkind_across_suites",
                        manifest_rel,
                        loc,
                        f"(branch={branch_val}, head_commit={head_commit_val}, run_kind={run_kind_val!r}) is already declared in {prior_triple_owner}",
                    )
                else:
                    global_identity_triple.setdefault(
                        triple, f"{registry_suite_id} candidates[{idx}]"
                    )
        if isinstance(branch_val, str) and branch_val.strip():
            candidate_branches.setdefault(branch_val, idx)

    # Suite-level cross-checks
    if status == "completed" and has_running_candidate:
        _add(
            result,
            "benchmark_suite_completed_with_running_candidate",
            manifest_rel,
            "<suite>",
            "suite.status='completed' but at least one candidate has evaluation.status='running'",
        )

    if status == "completed" and has_non_terminal_candidate:
        _add(
            result,
            "benchmark_suite_completed_with_non_terminal_candidate",
            manifest_rel,
            "<suite>",
            "suite.status='completed' requires every candidate.evaluation.status to be 'scored' or 'withdrawn'",
        )

    if status == "completed" and not has_any_candidate:
        _add(
            result,
            "benchmark_suite_completed_without_candidates",
            manifest_rel,
            "<suite>",
            "suite.status='completed' must contain at least one candidate",
        )

    if comparability_ok and direct_score_comparison_allowed:
        # When direct cross-Candidate score comparison is allowed, every Candidate that is
        # claimed to be 'scored' must carry a numeric score against the same rubric maximum.
        # We do NOT require all Candidates to be scored — a Suite may still be under review —
        # but a Suite that promises direct comparison must declare a non-null rubric_max.
        if rubric_max is None:
            _add(
                result,
                "benchmark_suite_direct_comparison_without_rubric_max",
                manifest_rel,
                "comparability.direct_score_comparison_allowed",
                "direct_score_comparison_allowed=true but rubric.maximum_score is invalid or missing",
            )

        # Every key in DIRECT_COMPARISON_REQUIRED_FLAGS must be true. Note
        # that ``same_model_family`` is intentionally excluded — cross-model
        # leaderboards remain valid as long as the test fixture itself is
        # fair (same prompt / base / inputs / rubric / intervention rules).
        if isinstance(comparability, dict):
            for required_flag in DIRECT_COMPARISON_REQUIRED_FLAGS:
                if comparability.get(required_flag) is not True:
                    _add(
                        result,
                        "benchmark_suite_direct_comparison_missing_flag",
                        manifest_rel,
                        f"comparability.{required_flag}",
                        f"direct_score_comparison_allowed=true requires comparability.{required_flag}=true",
                    )

    return candidate_branches


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _format_text(result: ValidationResult) -> str:
    if not result.findings:
        return "No benchmark registry problems found.\n"
    # Stable ordering: by (severity, code, path, location, message)
    ordered = sorted(
        result.findings,
        key=lambda f: (0 if f.severity == "error" else 1, f.code, f.path, f.location, f.message),
    )
    lines = [
        f"{f.severity.upper()} {f.code} {f.path} {f.location} :: {f.message}"
        for f in ordered
    ]
    return "\n".join(lines) + "\n"


def _format_json(result: ValidationResult) -> str:
    ordered = sorted(
        result.findings,
        key=lambda f: (0 if f.severity == "error" else 1, f.code, f.path, f.location, f.message),
    )
    payload = {
        "errors": [asdict(f) for f in ordered if f.severity == "error"],
        "warnings": [asdict(f) for f in ordered if f.severity == "warning"],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wiki_benchmark",
        description="Validate the Physics Research Wiki Benchmark Registry (read-only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_validate = sub.add_parser("validate", help="Validate the Benchmark Registry.")
    p_validate.add_argument("--root", default=".", help="Repository root.")
    p_validate.add_argument(
        "--registry",
        default=REGISTRY_REL_PATH,
        help="Repository-relative path to the registry JSON.",
    )
    p_validate.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format.",
    )

    args = parser.parse_args(argv)
    if args.command != "validate":
        parser.error(f"unknown command: {args.command}")
        return 2

    root = Path(args.root).resolve()
    result = validate_registry(root, args.registry)
    if args.format == "json":
        sys.stdout.write(_format_json(result))
    else:
        sys.stdout.write(_format_text(result))
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
