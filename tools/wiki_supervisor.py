"""Codex Supervisor gate validator for the Infrastructure Freeze Goal.

This module is the deterministic, offline, fail-closed validator that
backs the Codex Supervisor Protocol v1
(``05_Index/Codex Supervisor Protocol.md``). It owns *no* state. It
reads a single supervisor gate record (a JSON document) and returns
``pass`` or ``reject`` with a structured error list.

It is intentionally narrow:

* It MUST NOT mutate any file in the repository, including the record.
* It MUST NOT make network calls. CI / review / mergeability values
  are inputs, not things this validator looks up.
* It MUST NOT modify ``run.json``, ``task_packet.md``, executor Attempt
  state, or scientific content under ``00_Inbox/``, ``01_Raw_Sources/``,
  ``02_Compiled_Wiki/``, ``03_Projects/``, ``04_Writing/``, or
  ``06_Evidence_Cards/``. The validator only *reads* a record file.
* It MUST reject fail-closed on every form of malformed input:
  malformed JSON, wrong top-level type, missing required fields, wrong
  field types, illegal path forms, illegal status values.

Schema version 1 fields, all required:

* ``schema_version``           - must be the integer ``1``.
* ``phase_id``                 - non-empty string identifier.
* ``run_id``                   - non-empty string identifier.
* ``run_status``               - must be the literal ``review_required``.
* ``branch``                   - non-empty string identifier.
* ``base_branch``              - non-empty string identifier.
* ``changed_files``            - non-empty list of POSIX-relative paths.
* ``allowed_write_paths``      - list of POSIX-relative paths or
  prefixes; ``[]`` rejects (a Run must declare its allowed surface).
* ``forbidden_write_paths``    - list of POSIX-relative paths /
  prefixes; ``[]`` is allowed.
* ``local_validations``        - list of ``{name, status}`` records
  whose ``status`` must be ``pass``.
* ``default_guard``            - ``{errors: int, warnings: int}``.
* ``harness_guard``            - ``{errors: int, warnings: int}``.
* ``scope_check``              - ``{status: pass|...}`` (must be pass).
* ``diff_check``                - ``{status: pass|...}`` (must be pass).
* ``ci``                       - ``{required_checks: [{name, status}]}``;
  every status must be ``success`` or ``pass``.
* ``review``                   - ``{findings: [{severity, status}]}``;
  any unresolved P0 or P1 rejects.
* ``mergeability``             - ``{status: clean|mergeable|...}``.

Path matching is strict and POSIX-relative. Absolute paths, parent
traversal (``..``), and empty path strings are rejected before any
allowed/forbidden comparison. The forbidden list always wins over the
allowed list; a path that is in both rejects.

The CLI exits 0 only when the record passes; any reject or malformed
input exits non-zero. When ``--format json`` is requested (the
default), a deterministic JSON object is emitted on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Bootstrap so ``tools.wiki_paths`` resolves under ``python tools/wiki_supervisor.py``.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.wiki_paths import (  # noqa: E402
    is_relative_posix_path as _is_relative_posix_path,
    path_matches_prefix as _path_matches_prefix,
)


SCHEMA_VERSION = 1
DECISION_SCHEMA_VERSION = 1
DECISION_ID_DOMAIN = b"wiki-supervisor-decision-v1\0"

# Top-level required fields and their expected JSON types. ``None`` in
# the second position means "any non-None JSON value of any type"; the
# concrete shape is verified later by the dedicated checker.
REQUIRED_TOP_LEVEL: tuple[tuple[str, type | tuple[type, ...] | None], ...] = (
    ("schema_version", int),
    ("phase_id", str),
    ("run_id", str),
    ("run_status", str),
    ("branch", str),
    ("base_branch", str),
    ("changed_files", list),
    ("allowed_write_paths", list),
    ("forbidden_write_paths", list),
    ("local_validations", list),
    ("default_guard", dict),
    ("harness_guard", dict),
    ("scope_check", dict),
    ("diff_check", dict),
    ("ci", dict),
    ("review", dict),
    ("mergeability", dict),
)

REQUIRED_RUN_STATUS = "review_required"

PASS_STATUSES = frozenset({"pass"})
CI_OK_STATUSES = frozenset({"success", "pass"})
MERGEABLE_OK_STATUSES = frozenset({"clean", "mergeable"})
BLOCKING_REVIEW_SEVERITIES = frozenset({"P0", "P1"})
RESOLVED_REVIEW_STATUSES = frozenset({"resolved", "dismissed", "outdated"})

VALID_RUN_STATUSES = frozenset({
    "prepared",
    "in_progress",
    "validation_failed",
    "review_required",
    "completed",
})
VALID_ATTEMPT_STATES = frozenset({
    "initialized",
    "running",
    "step_recorded",
    "candidate_completed",
    "failed",
    "aborted",
})
RESUMABLE_FAILURE_CLASSES = frozenset({
    "launch_failed",
    "interrupted_resumable",
    "turn_limit_reached",
})
STOP_FAILURE_CLASSES = frozenset({
    "protocol_failure",
    "scope_violation",
    "failed_nonresumable",
    "blocked_executor_failure",
    "git_observation_failed",
    "control_plane_violation",
})
VALID_FAILURE_CLASSES = frozenset({"none"}) | RESUMABLE_FAILURE_CLASSES | STOP_FAILURE_CLASSES
VALID_NEXT_SCOPE_STATUSES = frozenset({
    "within_current_run",
    "requires_new_run",
})
REWORK_GATE_ERROR_CODES = frozenset({
    "local_validation_not_pass",
    "empty_local_validations",
    "guard_errors_present",
    "scope_check_not_pass",
    "diff_check_not_pass",
    "ci_check_not_success",
    "ci_missing_required_checks",
    "unresolved_blocking_review",
    "mergeability_not_clean",
})
ESCALATE_GATE_ERROR_CODES = frozenset({
    "malformed_record",
    "missing_required_field",
    "wrong_field_type",
    "unsupported_schema_version",
    "changed_file_invalid_path_form",
    "changed_file_scientific_content_path",
    "malformed_json",
    "record_not_found",
    "record_read_error",
})

# Scientific-content prefixes are *always* forbidden inside an
# Infrastructure Freeze implementation Run, regardless of whether the
# record forgot to list them. The supervisor gate enforces this even
# if a buggy Run Manifest or buggy executor self-report omitted them.
SCIENTIFIC_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "00_Inbox/",
    "01_Raw_Sources/",
    "02_Compiled_Wiki/",
    "03_Projects/",
    "04_Writing/",
    "06_Evidence_Cards/",
    "90_Templates/",
)


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------


def _err(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Return a deterministic error object."""
    out: dict[str, Any] = {"code": code, "message": message}
    for key in sorted(extra):
        out[key] = extra[key]
    return out


def _classify_changed_file(
    path: str,
    allowed: list[str],
    forbidden: list[str],
) -> tuple[bool, list[str]]:
    """Return ``(ok, reasons)`` for one changed file.

    A file is OK iff it matches at least one allowed prefix AND no
    forbidden prefix AND no scientific-content prefix.
    """
    reasons: list[str] = []
    if not _is_relative_posix_path(path):
        reasons.append("invalid_path_form")
        return False, reasons
    in_allowed = any(_path_matches_prefix(path, p) for p in allowed)
    if not in_allowed:
        reasons.append("not_in_allowed_write_paths")
    in_forbidden = any(_path_matches_prefix(path, p) for p in forbidden)
    if in_forbidden:
        reasons.append("in_forbidden_write_paths")
    in_scientific = any(
        _path_matches_prefix(path, p) for p in SCIENTIFIC_FORBIDDEN_PREFIXES
    )
    if in_scientific:
        reasons.append("scientific_content_path")
    return (not reasons), reasons


# ---------------------------------------------------------------------------
# Field-shape checkers
# ---------------------------------------------------------------------------


def _check_top_level_shape(record: Any) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if not isinstance(record, dict):
        errors.append(_err(
            "malformed_record",
            "supervisor record top-level must be a JSON object",
        ))
        return errors
    for name, expected_type in REQUIRED_TOP_LEVEL:
        if name not in record:
            errors.append(_err(
                "missing_required_field",
                f"required field '{name}' is missing",
                field=name,
            ))
            continue
        value = record[name]
        if expected_type is not None and not isinstance(value, expected_type):
            errors.append(_err(
                "wrong_field_type",
                f"field '{name}' has wrong type",
                field=name,
            ))
        # Reject bool sneaking into int slots (bool is a subclass of int).
        if expected_type is int and isinstance(value, bool):
            errors.append(_err(
                "wrong_field_type",
                f"field '{name}' must be int, got bool",
                field=name,
            ))
    return errors


def _check_local_validations(record: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    items = record.get("local_validations")
    if not isinstance(items, list):
        return errors  # already reported by shape check
    if not items:
        errors.append(_err(
            "empty_local_validations",
            "local_validations must list at least one mechanical check",
        ))
        return errors
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(_err(
                "malformed_local_validation",
                f"local_validations[{index}] must be an object",
                index=index,
            ))
            continue
        name = item.get("name")
        status = item.get("status")
        if not isinstance(name, str) or not name:
            errors.append(_err(
                "malformed_local_validation",
                f"local_validations[{index}].name missing or empty",
                index=index,
            ))
        if status not in PASS_STATUSES:
            errors.append(_err(
                "local_validation_not_pass",
                f"local_validations[{index}] status must be 'pass'",
                index=index,
                name=name if isinstance(name, str) else None,
                status=status,
            ))
    return errors


def _check_guard_block(
    record: dict[str, Any],
    field: str,
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    block = record.get(field)
    if not isinstance(block, dict):
        return errors
    err_count = block.get("errors")
    warn_count = block.get("warnings")
    if not isinstance(err_count, int) or isinstance(err_count, bool):
        errors.append(_err(
            "malformed_guard_block",
            f"{field}.errors must be a non-negative integer",
            field=field,
        ))
    elif err_count < 0:
        errors.append(_err(
            "malformed_guard_block",
            f"{field}.errors must be non-negative",
            field=field,
        ))
    elif err_count > 0:
        errors.append(_err(
            "guard_errors_present",
            f"{field}.errors is {err_count}; must be 0",
            field=field,
            errors=err_count,
        ))
    if not isinstance(warn_count, int) or isinstance(warn_count, bool):
        errors.append(_err(
            "malformed_guard_block",
            f"{field}.warnings must be a non-negative integer",
            field=field,
        ))
    return errors


def _check_status_block(
    record: dict[str, Any],
    field: str,
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    block = record.get(field)
    if not isinstance(block, dict):
        return errors
    status = block.get("status")
    if status not in PASS_STATUSES:
        errors.append(_err(
            f"{field}_not_pass",
            f"{field}.status must be 'pass', got {status!r}",
            field=field,
            status=status,
        ))
    return errors


def _check_ci(record: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    block = record.get("ci")
    if not isinstance(block, dict):
        return errors
    required = block.get("required_checks")
    if not isinstance(required, list):
        errors.append(_err(
            "malformed_ci",
            "ci.required_checks must be a list",
        ))
        return errors
    if not required:
        errors.append(_err(
            "ci_missing_required_checks",
            "ci.required_checks must list at least one required check",
        ))
        return errors
    for index, check in enumerate(required):
        if not isinstance(check, dict):
            errors.append(_err(
                "malformed_ci_check",
                f"ci.required_checks[{index}] must be an object",
                index=index,
            ))
            continue
        name = check.get("name")
        status = check.get("status")
        if not isinstance(name, str) or not name:
            errors.append(_err(
                "malformed_ci_check",
                f"ci.required_checks[{index}].name missing",
                index=index,
            ))
        if status not in CI_OK_STATUSES:
            errors.append(_err(
                "ci_check_not_success",
                f"ci.required_checks[{index}] status must be success/pass",
                index=index,
                name=name if isinstance(name, str) else None,
                status=status,
            ))
    return errors


def _check_review(record: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    block = record.get("review")
    if not isinstance(block, dict):
        return errors
    findings = block.get("findings")
    if not isinstance(findings, list):
        errors.append(_err(
            "malformed_review",
            "review.findings must be a list",
        ))
        return errors
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            errors.append(_err(
                "malformed_review_finding",
                f"review.findings[{index}] must be an object",
                index=index,
            ))
            continue
        severity = finding.get("severity")
        status = finding.get("status")
        if severity in BLOCKING_REVIEW_SEVERITIES and status not in RESOLVED_REVIEW_STATUSES:
            errors.append(_err(
                "unresolved_blocking_review",
                f"review.findings[{index}] severity {severity} must be resolved",
                index=index,
                severity=severity,
                status=status,
            ))
    return errors


def _check_mergeability(record: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    block = record.get("mergeability")
    if not isinstance(block, dict):
        return errors
    status = block.get("status")
    if status not in MERGEABLE_OK_STATUSES:
        errors.append(_err(
            "mergeability_not_clean",
            f"mergeability.status must be clean/mergeable, got {status!r}",
            status=status,
        ))
    return errors


def _check_paths(record: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    allowed = record.get("allowed_write_paths")
    forbidden = record.get("forbidden_write_paths")
    changed = record.get("changed_files")
    if not isinstance(allowed, list) or not isinstance(forbidden, list) \
            or not isinstance(changed, list):
        return errors
    if not allowed:
        errors.append(_err(
            "empty_allowed_write_paths",
            "allowed_write_paths must declare at least one path",
        ))
    if not changed:
        errors.append(_err(
            "empty_changed_files",
            "changed_files must declare at least one path",
        ))
    for index, p in enumerate(allowed):
        if not _is_relative_posix_path(p, allow_trailing_slash=True):
            errors.append(_err(
                "invalid_allowed_path",
                f"allowed_write_paths[{index}] is not a POSIX-relative path",
                index=index,
                path=p if isinstance(p, str) else None,
            ))
    for index, p in enumerate(forbidden):
        if not _is_relative_posix_path(p, allow_trailing_slash=True):
            errors.append(_err(
                "invalid_forbidden_path",
                f"forbidden_write_paths[{index}] is not a POSIX-relative path",
                index=index,
                path=p if isinstance(p, str) else None,
            ))
    if errors:
        return errors
    for index, p in enumerate(changed):
        ok, reasons = _classify_changed_file(p, allowed, forbidden)
        if ok:
            continue
        for reason in reasons:
            errors.append(_err(
                f"changed_file_{reason}",
                f"changed_files[{index}] failed: {reason}",
                index=index,
                path=p if isinstance(p, str) else None,
            ))
    return errors


def _check_simple_strings(record: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for field in ("phase_id", "run_id", "branch", "base_branch"):
        value = record.get(field)
        if isinstance(value, str) and not value:
            errors.append(_err(
                "empty_string_field",
                f"field '{field}' must be a non-empty string",
                field=field,
            ))
    return errors


# ---------------------------------------------------------------------------
# Main validation entry point
# ---------------------------------------------------------------------------


def validate_record(record: Any) -> dict[str, Any]:
    """Validate a parsed supervisor gate record.

    Returns a deterministic ``{status, errors, warnings}`` dict.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    shape_errors = _check_top_level_shape(record)
    if shape_errors:
        return {"status": "reject", "errors": shape_errors, "warnings": warnings}

    assert isinstance(record, dict)  # narrowed by the shape check

    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append(_err(
            "unsupported_schema_version",
            f"schema_version must be {SCHEMA_VERSION}",
            field="schema_version",
            value=record.get("schema_version"),
        ))

    if record.get("run_status") != REQUIRED_RUN_STATUS:
        errors.append(_err(
            "run_status_not_review_required",
            "run_status must be 'review_required'",
            field="run_status",
            value=record.get("run_status"),
        ))

    errors.extend(_check_simple_strings(record))
    errors.extend(_check_paths(record))
    errors.extend(_check_local_validations(record))
    errors.extend(_check_guard_block(record, "default_guard"))
    errors.extend(_check_guard_block(record, "harness_guard"))
    errors.extend(_check_status_block(record, "scope_check"))
    errors.extend(_check_status_block(record, "diff_check"))
    errors.extend(_check_ci(record))
    errors.extend(_check_review(record))
    errors.extend(_check_mergeability(record))

    status = "pass" if not errors else "reject"
    return {"status": status, "errors": errors, "warnings": warnings}


# ---------------------------------------------------------------------------
# Supervisor Decision v1
# ---------------------------------------------------------------------------


def _gate_error_codes(gate: Any) -> list[str]:
    if not isinstance(gate, dict):
        return []
    errors = gate.get("errors")
    if not isinstance(errors, list):
        return []
    codes: list[str] = []
    for item in errors:
        if isinstance(item, dict) and isinstance(item.get("code"), str):
            codes.append(item["code"])
    return codes


def _check_decision_input_shape(record: Any) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if not isinstance(record, dict):
        return [_err(
            "malformed_decision_record",
            "supervisor decision input top-level must be a JSON object",
        )]
    required = ("schema_version", "run_id", "run_status", "attempt", "gate")
    for field in required:
        if field not in record:
            errors.append(_err(
                "missing_required_field",
                f"required decision input field '{field}' is missing",
                field=field,
            ))
    if errors:
        return errors

    schema_version = record.get("schema_version")
    if type(schema_version) is not int or schema_version != DECISION_SCHEMA_VERSION:
        errors.append(_err(
            "unsupported_decision_schema_version",
            f"schema_version must be {DECISION_SCHEMA_VERSION}",
            field="schema_version",
            value=schema_version,
        ))
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        errors.append(_err(
            "empty_string_field",
            "run_id must be a non-empty string",
            field="run_id",
        ))
    run_status = record.get("run_status")
    if run_status not in VALID_RUN_STATUSES:
        errors.append(_err(
            "invalid_run_status",
            "run_status is not a known Wiki Run status",
            field="run_status",
            value=run_status,
        ))

    attempt = record.get("attempt")
    if not isinstance(attempt, dict):
        errors.append(_err(
            "malformed_attempt",
            "attempt must be a JSON object",
            field="attempt",
        ))
    else:
        state = attempt.get("state")
        if state not in VALID_ATTEMPT_STATES:
            errors.append(_err(
                "invalid_attempt_state",
                "attempt.state is not a known executor Attempt state",
                field="attempt.state",
                value=state,
            ))
        failure_class = attempt.get("failure_class")
        if failure_class not in VALID_FAILURE_CLASSES:
            errors.append(_err(
                "invalid_failure_class",
                "attempt.failure_class is not a known executor failure class",
                field="attempt.failure_class",
                value=failure_class,
            ))
        for field in ("resume_count", "resume_limit"):
            value = attempt.get(field)
            if type(value) is not int or value < 0:
                errors.append(_err(
                    "invalid_resume_budget",
                    f"attempt.{field} must be a non-negative integer",
                    field=f"attempt.{field}",
                ))

    gate = record.get("gate")
    if not isinstance(gate, dict):
        errors.append(_err(
            "malformed_gate",
            "gate must be a JSON object",
            field="gate",
        ))
    else:
        if gate.get("status") not in {"pass", "reject"}:
            errors.append(_err(
                "invalid_gate_status",
                "gate.status must be pass or reject",
                field="gate.status",
                value=gate.get("status"),
            ))
        for field in ("errors", "warnings"):
            if field not in gate:
                errors.append(_err(
                    "malformed_gate",
                    f"gate.{field} must be present and must be a list",
                    field=f"gate.{field}",
                ))
            elif not isinstance(gate.get(field), list):
                errors.append(_err(
                    "malformed_gate",
                    f"gate.{field} must be a list",
                    field=f"gate.{field}",
                ))
        gate_status = gate.get("status")
        gate_errors = gate.get("errors")
        if gate_status == "pass" and isinstance(gate_errors, list) and gate_errors:
            errors.append(_err(
                "contradictory_gate_status",
                "gate.status cannot be pass when gate.errors is non-empty",
                field="gate",
            ))

    next_scope_status = record.get("next_scope_status", "within_current_run")
    if next_scope_status not in VALID_NEXT_SCOPE_STATUSES:
        errors.append(_err(
            "invalid_next_scope_status",
            "next_scope_status must be within_current_run or requires_new_run",
            field="next_scope_status",
            value=next_scope_status,
        ))
    return errors


def _decision_payload(
    *,
    run_id: str,
    decision_status: str,
    decision: str,
    reason_codes: list[str],
    rationale: str,
    next_required_actor: str,
    allowed_next_actions: list[str],
    forbidden_next_actions: list[str],
    evidence_summary: dict[str, Any],
) -> dict[str, Any]:
    body = {
        "schema_version": DECISION_SCHEMA_VERSION,
        "run_id": run_id,
        "decision_status": decision_status,
        "decision": decision,
        "reason_codes": reason_codes,
        "rationale": rationale,
        "next_required_actor": next_required_actor,
        "allowed_next_actions": allowed_next_actions,
        "forbidden_next_actions": forbidden_next_actions,
        "evidence_summary": evidence_summary,
    }
    digest = hashlib.sha256(
        DECISION_ID_DOMAIN
        + json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    out = dict(body)
    out["decision_id"] = f"sha256:{digest}"
    return out


def _malformed_decision(record: Any, errors: list[dict[str, Any]]) -> dict[str, Any]:
    run_id = record.get("run_id") if isinstance(record, dict) else ""
    if not isinstance(run_id, str):
        run_id = ""
    return _decision_payload(
        run_id=run_id,
        decision_status="rejected",
        decision="escalate_to_user",
        reason_codes=[e["code"] for e in errors],
        rationale="Supervisor decision input is malformed or missing required evidence; user decision is required.",
        next_required_actor="user",
        allowed_next_actions=["open_dedicated_governance_run"],
        forbidden_next_actions=[
            "continue_executor",
            "complete_run",
            "merge_pr",
            "apply_closure",
        ],
        evidence_summary={
            "shape_errors": errors,
        },
    )


def decide_next_action(record: Any) -> dict[str, Any]:
    """Return a deterministic Supervisor Decision v1 object.

    The decision layer is deliberately read-only. It consumes already-observed
    Run / Attempt / gate evidence and selects the next actor and action; it
    does not mutate Run lifecycle state, executor Attempt state, PR state, or
    scientific content.
    """
    shape_errors = _check_decision_input_shape(record)
    if shape_errors:
        return _malformed_decision(record, shape_errors)

    assert isinstance(record, dict)
    attempt = record["attempt"]
    gate = record["gate"]
    assert isinstance(attempt, dict)
    assert isinstance(gate, dict)
    run_id = record["run_id"]
    run_status = record["run_status"]
    attempt_state = attempt["state"]
    failure_class = attempt["failure_class"]
    resume_count = attempt["resume_count"]
    resume_limit = attempt["resume_limit"]
    gate_status = gate["status"]
    gate_codes = _gate_error_codes(gate)
    next_scope_status = record.get("next_scope_status", "within_current_run")

    evidence = {
        "run_status": run_status,
        "attempt_state": attempt_state,
        "failure_class": failure_class,
        "resume_count": resume_count,
        "resume_limit": resume_limit,
        "gate_status": gate_status,
        "gate_error_codes": gate_codes,
        "next_scope_status": next_scope_status,
    }

    if any(code in ESCALATE_GATE_ERROR_CODES for code in gate_codes):
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="escalate_to_user",
            reason_codes=gate_codes,
            rationale="Supervisor evidence indicates malformed control evidence or scientific-content mutation; user escalation is required.",
            next_required_actor="user",
            allowed_next_actions=["inspect_evidence", "open_dedicated_governance_run"],
            forbidden_next_actions=["continue_executor", "complete_run", "merge_pr", "apply_closure"],
            evidence_summary=evidence,
        )

    if gate_status == "reject" and run_status == "completed":
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="escalate_to_user",
            reason_codes=["closed_run_requires_user_decision"] + gate_codes,
            rationale="The Run is already completed; Supervisor must not send a closed lifecycle back to executor rework.",
            next_required_actor="user",
            allowed_next_actions=["inspect_evidence", "open_followup_run"],
            forbidden_next_actions=[
                "continue_executor",
                "start_new_attempt",
                "fix_current_run_scope",
                "complete_run",
                "merge_pr",
                "apply_closure",
            ],
            evidence_summary=evidence,
        )

    if gate_status == "reject" and gate_codes and not (
        any(code in REWORK_GATE_ERROR_CODES for code in gate_codes)
        or attempt_state == "failed"
    ):
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="escalate_to_user",
            reason_codes=["unclassified_gate_reject"] + gate_codes,
            rationale="The supervisor gate rejected evidence with an unclassified error; continuation is unsafe without user review.",
            next_required_actor="user",
            allowed_next_actions=["inspect_evidence", "open_dedicated_governance_run"],
            forbidden_next_actions=["continue_executor", "complete_run", "merge_pr", "apply_closure"],
            evidence_summary=evidence,
        )

    if next_scope_status == "requires_new_run":
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="suggest_new_run",
            reason_codes=["work_outside_current_run_scope"],
            rationale="The next work item is outside the current Run scope; a new Run should be opened instead of expanding this one.",
            next_required_actor="user",
            allowed_next_actions=["create_new_run"],
            forbidden_next_actions=["expand_current_run_scope", "continue_executor"],
            evidence_summary=evidence,
        )

    if attempt_state == "failed" and failure_class in STOP_FAILURE_CLASSES:
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="stop_execution",
            reason_codes=[failure_class],
            rationale="The executor Attempt failed with a non-resumable failure class; execution must stop for governance review.",
            next_required_actor="governance",
            allowed_next_actions=["inspect_attempt_artifacts", "record_stop"],
            forbidden_next_actions=["resume_attempt", "complete_run", "merge_pr"],
            evidence_summary=evidence,
        )

    if attempt_state == "failed" and failure_class in RESUMABLE_FAILURE_CLASSES:
        if resume_count < resume_limit:
            return _decision_payload(
                run_id=run_id,
                decision_status="decided",
                decision="continue_same_execution",
                reason_codes=[failure_class, "resume_budget_available"],
                rationale="The executor failure is resumable and the Attempt still has resume budget.",
                next_required_actor="executor",
                allowed_next_actions=["resume_attempt"],
                forbidden_next_actions=["complete_run", "merge_pr", "apply_closure"],
                evidence_summary=evidence,
            )
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="stop_execution",
            reason_codes=[failure_class, "resume_budget_exhausted"],
            rationale="The executor failure is normally resumable, but the Attempt resume budget is exhausted.",
            next_required_actor="governance",
            allowed_next_actions=["record_stop", "open_followup_run"],
            forbidden_next_actions=["resume_attempt", "complete_run", "merge_pr"],
            evidence_summary=evidence,
        )

    if (
        gate_status == "pass"
        and run_status == "review_required"
        and attempt_state == "candidate_completed"
    ):
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="send_to_validator",
            reason_codes=["gate_passed", "run_review_required", "candidate_completed"],
            rationale="The candidate Attempt has completed and the supervisor gate passed; mechanical acceptance belongs to the Validator.",
            next_required_actor="validator",
            allowed_next_actions=["run_validator_checks"],
            forbidden_next_actions=["codex_implementation_fallback", "complete_run_without_validator"],
            evidence_summary=evidence,
        )

    if gate_status == "reject" and any(code in REWORK_GATE_ERROR_CODES for code in gate_codes):
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="require_rework",
            reason_codes=gate_codes,
            rationale="The gate rejected recoverable implementation evidence; the same Run needs executor rework.",
            next_required_actor="executor",
            allowed_next_actions=["start_new_attempt", "fix_current_run_scope"],
            forbidden_next_actions=["complete_run", "merge_pr", "apply_closure"],
            evidence_summary=evidence,
        )

    if attempt_state in {"initialized", "running", "step_recorded"} and run_status in {"prepared", "in_progress"}:
        return _decision_payload(
            run_id=run_id,
            decision_status="decided",
            decision="continue_same_execution",
            reason_codes=["run_still_in_progress"],
            rationale="The Run and Attempt are not terminal; the executor may continue inside the current Run.",
            next_required_actor="executor",
            allowed_next_actions=["continue_attempt"],
            forbidden_next_actions=["complete_run", "merge_pr", "apply_closure"],
            evidence_summary=evidence,
        )

    return _decision_payload(
        run_id=run_id,
        decision_status="decided",
        decision="escalate_to_user",
        reason_codes=["no_safe_automatic_decision"],
        rationale="The evidence did not match a safe automatic Supervisor decision path.",
        next_required_actor="user",
        allowed_next_actions=["inspect_evidence"],
        forbidden_next_actions=["continue_executor", "complete_run", "merge_pr"],
        evidence_summary=evidence,
    )


def decide_from_files(
    *,
    run_path: Path,
    attempt_path: Path,
    gate_path: Path,
    next_scope_status: str = "within_current_run",
) -> dict[str, Any]:
    """Build and decide from persisted Run / Attempt / gate evidence.

    This is the integration bridge between the existing Controller-owned
    artefacts and the Supervisor Decision layer. It is read-only: all three
    inputs are loaded from disk, cross-checked, and folded into the same
    in-memory decision record consumed by :func:`decide_next_action`.
    """
    run_obj, run_error = _read_record(run_path)
    if run_error is not None:
        return _malformed_decision({}, [run_error])
    attempt_obj, attempt_error = _read_record(attempt_path)
    if attempt_error is not None:
        return _malformed_decision(run_obj, [attempt_error])
    gate_obj, gate_error = _read_record(gate_path)
    if gate_error is not None:
        return _malformed_decision(run_obj, [gate_error])

    if not isinstance(run_obj, dict):
        return _malformed_decision({}, [_err(
            "malformed_run_manifest",
            "Run manifest top-level must be a JSON object",
        )])
    if not isinstance(attempt_obj, dict):
        return _malformed_decision(run_obj, [_err(
            "malformed_attempt",
            "Executor Attempt top-level must be a JSON object",
        )])
    if not isinstance(gate_obj, dict):
        return _malformed_decision(run_obj, [_err(
            "malformed_gate",
            "Supervisor gate result top-level must be a JSON object",
        )])

    run_id = run_obj.get("run_id")
    attempt_run_id = attempt_obj.get("run_id")
    if (
        not isinstance(run_id, str)
        or not isinstance(attempt_run_id, str)
        or run_id != attempt_run_id
    ):
        return _malformed_decision(run_obj, [_err(
            "run_attempt_mismatch",
            "Run manifest run_id and Executor Attempt run_id must match",
            attempt_run_id=attempt_run_id,
            run_id=run_id,
        )])

    decision_record = {
        "schema_version": DECISION_SCHEMA_VERSION,
        "run_id": run_id,
        "run_status": run_obj.get("status"),
        "attempt": {
            "state": attempt_obj.get("state"),
            "failure_class": attempt_obj.get("failure_class", "none"),
            "resume_count": attempt_obj.get("resume_count", 0),
            "resume_limit": attempt_obj.get("resume_limit", 0),
        },
        "gate": {
            "status": gate_obj.get("status"),
            "errors": gate_obj.get("errors", []),
            "warnings": gate_obj.get("warnings", []),
        },
        "next_scope_status": next_scope_status,
    }
    decision = decide_next_action(decision_record)
    if "evidence_summary" in decision:
        decision["evidence_summary"]["run_path"] = str(run_path)
        decision["evidence_summary"]["attempt_path"] = str(attempt_path)
        decision["evidence_summary"]["gate_path"] = str(gate_path)
    return decision


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------


def _read_record(path: Path) -> tuple[Any, dict[str, Any] | None]:
    """Return ``(record, error)``. ``error`` is ``None`` on success."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, _err(
            "record_not_found",
            f"supervisor record not found: {path}",
            path=str(path),
        )
    except OSError as exc:
        return None, _err(
            "record_read_error",
            f"could not read supervisor record: {exc}",
            path=str(path),
        )
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, _err(
            "malformed_json",
            f"supervisor record is not valid JSON: {exc.msg}",
            path=str(path),
            line=exc.lineno,
            column=exc.colno,
        )


def _emit(result: dict[str, Any], fmt: str) -> None:
    if fmt == "json":
        sys.stdout.write(
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False)
        )
        sys.stdout.write("\n")
        return
    # Human text fallback. Deterministic line ordering.
    if "status" in result:
        sys.stdout.write(f"status: {result['status']}\n")
    elif "decision" in result:
        sys.stdout.write(f"decision: {result['decision']}\n")
        sys.stdout.write(f"decision_status: {result['decision_status']}\n")
        sys.stdout.write(f"next_required_actor: {result['next_required_actor']}\n")
    for err in result.get("errors", []):
        sys.stdout.write(f"  ERROR {err['code']}: {err['message']}\n")
    for warn in result.get("warnings", []):
        sys.stdout.write(f"  WARN  {warn['code']}: {warn['message']}\n")


def cmd_validate_gate(args: argparse.Namespace) -> int:
    record_path = Path(args.record)
    record, read_error = _read_record(record_path)
    if read_error is not None:
        result = {"status": "reject", "errors": [read_error], "warnings": []}
        _emit(result, args.format)
        return 2
    result = validate_record(record)
    _emit(result, args.format)
    return 0 if result["status"] == "pass" else 1


def cmd_decide(args: argparse.Namespace) -> int:
    record_path = Path(args.record)
    record, read_error = _read_record(record_path)
    if read_error is not None:
        result = _malformed_decision({}, [read_error])
        _emit(result, args.format)
        return 2
    result = decide_next_action(record)
    _emit(result, args.format)
    return 0 if result["decision_status"] == "decided" else 1


def cmd_decide_run(args: argparse.Namespace) -> int:
    result = decide_from_files(
        run_path=Path(args.run),
        attempt_path=Path(args.attempt),
        gate_path=Path(args.gate),
        next_scope_status=args.next_scope_status,
    )
    _emit(result, args.format)
    return 0 if result["decision_status"] == "decided" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wiki_supervisor",
        description="Codex Supervisor gate validator (offline, deterministic).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser(
        "validate-gate",
        help="validate a supervisor gate record JSON file",
    )
    p_validate.add_argument(
        "record",
        help="path to the supervisor gate record JSON file",
    )
    p_validate.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="output format (default: json)",
    )
    p_validate.set_defaults(func=cmd_validate_gate)

    p_decide = sub.add_parser(
        "decide",
        help="emit a Supervisor Decision v1 object from observed evidence",
    )
    p_decide.add_argument(
        "record",
        help="path to the supervisor decision input JSON file",
    )
    p_decide.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="output format (default: json)",
    )
    p_decide.set_defaults(func=cmd_decide)

    p_decide_run = sub.add_parser(
        "decide-run",
        help="emit a Supervisor Decision from Run, Attempt, and gate files",
    )
    p_decide_run.add_argument("--run", required=True, help="path to run.json")
    p_decide_run.add_argument(
        "--attempt",
        required=True,
        help="path to executor attempt.json",
    )
    p_decide_run.add_argument(
        "--gate",
        required=True,
        help="path to supervisor gate result JSON",
    )
    p_decide_run.add_argument(
        "--next-scope-status",
        choices=sorted(VALID_NEXT_SCOPE_STATUSES),
        default="within_current_run",
        help="whether discovered follow-up work stays in the current Run scope",
    )
    p_decide_run.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="output format (default: json)",
    )
    p_decide_run.set_defaults(func=cmd_decide_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
