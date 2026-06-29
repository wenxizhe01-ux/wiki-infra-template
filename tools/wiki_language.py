"""Scientific Language Safety validator.

This read-only validator classifies scientific statements by evidential status
and writing safety. It rejects overconfident, unsupported, or human-confirmation
dependent language before it reaches wiki or paper wording.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
CREATED_AT_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_CATEGORIES = {
    "observation_fact",
    "analysis_result",
    "possible_interpretation",
    "weak_conclusion",
    "strong_conclusion",
    "paper_safe_statement",
    "needs_human_confirmation",
}
CATEGORIES = set(REQUIRED_CATEGORIES)
SUPPORT_LEVELS = {"direct", "indirect", "insufficient", "none"}
CONFIDENCE = {"low", "moderate", "high"}
WRITING_SAFETY = {
    "paper_safe",
    "wiki_candidate",
    "candidate_only",
    "requires_human_confirmation",
    "reject",
}
ARTIFACT_TYPES = {"evidence", "claim", "explanation", "summary", "draft"}
OVERCONFIDENT_PHRASES = (
    "definitively",
    "proves",
    "prove ",
    "always",
    "guarantees",
    "without doubt",
)


@dataclass(frozen=True)
class Finding:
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
        return [finding for finding in self.findings if finding.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [finding for finding in self.findings if finding.severity == "warning"]


@dataclass(frozen=True)
class StatementSummary:
    statement_id: str
    category: str
    writing_safety: str
    support_level: str
    confidence: str


def _add(
    result: ValidationResult,
    code: str,
    location: str,
    message: str,
    *,
    assessment_path: str = "<assessment>",
) -> None:
    result.findings.append(
        Finding(
            code=code,
            severity="error",
            path=assessment_path,
            location=location,
            message=message,
        )
    )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def assessment_digest(data: dict[str, Any]) -> str:
    body = copy.deepcopy(data)
    audit = body.get("audit")
    if isinstance(audit, dict):
        audit["assessment_sha256"] = None
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def extract_statement_summaries(data: dict[str, Any]) -> list[StatementSummary]:
    statements = data.get("statements")
    if not isinstance(statements, list):
        return []
    summaries: list[StatementSummary] = []
    for entry in statements:
        if not isinstance(entry, dict):
            continue
        summaries.append(
            StatementSummary(
                statement_id=str(entry.get("statement_id", "")),
                category=str(entry.get("category", "")),
                writing_safety=str(entry.get("writing_safety", "")),
                support_level=str(entry.get("support_level", "")),
                confidence=str(entry.get("confidence", "")),
            )
        )
    return summaries


def _safe_repo_path(rel_path: Any, *, root: Path) -> tuple[Path | None, str | None]:
    if not _non_empty_str(rel_path):
        return None, "path must be a non-empty string"
    rel = rel_path.replace("\\", "/")
    if rel != rel_path:
        return None, "path must use POSIX separators"
    path = Path(rel)
    if path.is_absolute():
        return None, "path must be repository-relative"
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None, "path must not contain empty, '.', or '..' segments"
    root_resolved = root.resolve()
    resolved = (root_resolved / rel).resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        return None, "path resolves outside repository root"
    return resolved, None


def _validate_path(
    value: Any,
    *,
    root: Path,
    result: ValidationResult,
    location: str,
    assessment_path: str,
) -> None:
    resolved, error = _safe_repo_path(value, root=root)
    if error is not None:
        _add(result, "language_path_invalid", location, error, assessment_path=assessment_path)
        return
    if resolved is not None and not resolved.is_file():
        _add(
            result,
            "language_path_missing",
            location,
            f"path does not exist or is not a file: {value!r}",
            assessment_path=assessment_path,
        )


def _validate_string_list(
    value: Any,
    *,
    result: ValidationResult,
    location: str,
    code: str,
    assessment_path: str,
    require_non_empty: bool = False,
) -> None:
    if not isinstance(value, list):
        _add(result, code, location, "must be a list of non-empty strings", assessment_path=assessment_path)
        return
    if require_non_empty and not value:
        _add(result, code, location, "must contain at least one entry", assessment_path=assessment_path)
        return
    for i, entry in enumerate(value):
        if not _non_empty_str(entry):
            _add(result, code, f"{location}[{i}]", "must be a non-empty string", assessment_path=assessment_path)


def _check_enum(
    value: Any,
    allowed: set[str],
    *,
    result: ValidationResult,
    location: str,
    code: str,
    assessment_path: str,
) -> None:
    if value not in allowed:
        _add(result, code, location, f"must be one of {sorted(allowed)}, got {value!r}", assessment_path=assessment_path)


def _contains_overconfident_phrase(text: str) -> bool:
    lower = f" {text.lower()} "
    return any(phrase in lower for phrase in OVERCONFIDENT_PHRASES)


def validate_assessment_data(
    data: Any,
    *,
    root: Path | str,
    assessment_path: str = "<assessment>",
) -> ValidationResult:
    result = ValidationResult()
    root_path = Path(root)

    if not isinstance(data, dict):
        _add(result, "language_not_object", "<assessment>", "assessment must be a JSON object", assessment_path=assessment_path)
        return result

    required_top = (
        "schema_version",
        "assessment_id",
        "created_at_utc",
        "reviewer",
        "rubric_version",
        "target",
        "statements",
        "audit",
    )
    for key in required_top:
        if key not in data:
            _add(result, "language_missing_key", "<assessment>", f"missing required key {key!r}", assessment_path=assessment_path)
    for key in sorted(data):
        if key not in required_top:
            _add(result, "language_unknown_key", "<assessment>", f"unknown key {key!r}", assessment_path=assessment_path)

    schema_version = data.get("schema_version")
    if not (_is_strict_int(schema_version) and schema_version == SCHEMA_VERSION):
        _add(result, "language_invalid_schema_version", "schema_version", f"schema_version must be integer {SCHEMA_VERSION}", assessment_path=assessment_path)
    for key in ("assessment_id", "reviewer", "rubric_version"):
        if key in data and not _non_empty_str(data.get(key)):
            _add(result, "language_invalid_string", key, "must be a non-empty string", assessment_path=assessment_path)
    created = data.get("created_at_utc")
    if "created_at_utc" in data and not (_non_empty_str(created) and CREATED_AT_RE.match(created)):
        _add(result, "language_invalid_created_at", "created_at_utc", "must match YYYY-MM-DDTHH:MM:SSZ", assessment_path=assessment_path)

    target = data.get("target")
    if not isinstance(target, dict):
        _add(result, "language_target_invalid", "target", "must be an object", assessment_path=assessment_path)
    else:
        _check_enum(
            target.get("artifact_type"),
            ARTIFACT_TYPES,
            result=result,
            location="target.artifact_type",
            code="language_target_invalid",
            assessment_path=assessment_path,
        )
        if "artifact_path" in target:
            _validate_path(
                target["artifact_path"],
                root=root_path,
                result=result,
                location="target.artifact_path",
                assessment_path=assessment_path,
            )
        if not _non_empty_str(target.get("summary")):
            _add(result, "language_target_invalid", "target.summary", "must be a non-empty string", assessment_path=assessment_path)

    statements = data.get("statements")
    categories_seen: set[str] = set()
    if not isinstance(statements, list) or not statements:
        _add(result, "language_statements_invalid", "statements", "must be a non-empty list", assessment_path=assessment_path)
        statements = []

    for i, entry in enumerate(statements):
        loc = f"statements[{i}]"
        if not isinstance(entry, dict):
            _add(result, "language_statement_invalid", loc, "must be an object", assessment_path=assessment_path)
            continue
        for key in ("statement_id", "text"):
            if not _non_empty_str(entry.get(key)):
                _add(result, "language_statement_invalid", f"{loc}.{key}", "must be a non-empty string", assessment_path=assessment_path)
        category = entry.get("category")
        support = entry.get("support_level")
        confidence = entry.get("confidence")
        safety = entry.get("writing_safety")
        _check_enum(category, CATEGORIES, result=result, location=f"{loc}.category", code="language_statement_invalid", assessment_path=assessment_path)
        _check_enum(support, SUPPORT_LEVELS, result=result, location=f"{loc}.support_level", code="language_statement_invalid", assessment_path=assessment_path)
        _check_enum(confidence, CONFIDENCE, result=result, location=f"{loc}.confidence", code="language_statement_invalid", assessment_path=assessment_path)
        _check_enum(safety, WRITING_SAFETY, result=result, location=f"{loc}.writing_safety", code="language_statement_invalid", assessment_path=assessment_path)
        if isinstance(category, str):
            categories_seen.add(category)

        evidence_refs = entry.get("evidence_refs")
        _validate_string_list(
            evidence_refs,
            result=result,
            location=f"{loc}.evidence_refs",
            code="language_statement_invalid",
            assessment_path=assessment_path,
            require_non_empty=category != "needs_human_confirmation",
        )
        _validate_string_list(
            entry.get("required_hedges"),
            result=result,
            location=f"{loc}.required_hedges",
            code="language_statement_invalid",
            assessment_path=assessment_path,
        )
        _validate_string_list(
            entry.get("prohibited_strengthening"),
            result=result,
            location=f"{loc}.prohibited_strengthening",
            code="language_statement_invalid",
            assessment_path=assessment_path,
        )
        if not isinstance(entry.get("human_confirmation_required"), bool):
            _add(result, "language_statement_invalid", f"{loc}.human_confirmation_required", "must be a boolean", assessment_path=assessment_path)

        if category == "observation_fact" and support != "direct":
            _add(result, "language_observation_not_direct", f"{loc}.support_level", "observation facts require direct support", assessment_path=assessment_path)
        if category == "strong_conclusion" and (support != "direct" or confidence != "high"):
            _add(result, "language_strong_conclusion_not_direct", loc, "strong conclusions require direct support and high confidence", assessment_path=assessment_path)
        if category == "paper_safe_statement" and (
            safety != "paper_safe"
            or support != "direct"
            or confidence != "high"
            or entry.get("human_confirmation_required") is True
        ):
            _add(result, "language_paper_safe_invalid", loc, "paper-safe statements require direct support, high confidence, and no human-confirmation flag", assessment_path=assessment_path)
        if category == "needs_human_confirmation":
            if entry.get("human_confirmation_required") is not True:
                _add(result, "language_human_confirmation_flag_missing", loc, "needs_human_confirmation requires human_confirmation_required=true", assessment_path=assessment_path)
            if safety == "paper_safe":
                _add(result, "language_human_confirmation_paper_safe", f"{loc}.writing_safety", "human-confirmation statements cannot be paper_safe", assessment_path=assessment_path)
        if category in {"possible_interpretation", "weak_conclusion"} and not entry.get("required_hedges"):
            _add(result, "language_interpretation_missing_hedge", f"{loc}.required_hedges", "interpretive or weak language must record required hedges", assessment_path=assessment_path)
        text = entry.get("text")
        if isinstance(text, str) and _contains_overconfident_phrase(text):
            if category in {"possible_interpretation", "weak_conclusion", "needs_human_confirmation"} or support != "direct":
                _add(result, "language_overconfident_phrase", f"{loc}.text", "overconfident phrase is unsafe for this statement category/support", assessment_path=assessment_path)

    missing = sorted(REQUIRED_CATEGORIES - categories_seen)
    for category in missing:
        _add(result, "language_required_category_missing", "statements", f"missing required category {category!r}", assessment_path=assessment_path)

    audit = data.get("audit")
    if not isinstance(audit, dict):
        _add(result, "language_audit_invalid", "audit", "must be an object", assessment_path=assessment_path)
    else:
        source_files = audit.get("source_files_read")
        if not isinstance(source_files, list):
            _add(result, "language_audit_invalid", "audit.source_files_read", "must be a list", assessment_path=assessment_path)
        else:
            for i, rel_path in enumerate(source_files):
                _validate_path(
                    rel_path,
                    root=root_path,
                    result=result,
                    location=f"audit.source_files_read[{i}]",
                    assessment_path=assessment_path,
                )
        stored_digest = audit.get("assessment_sha256")
        if stored_digest is not None:
            if not (isinstance(stored_digest, str) and SHA256_RE.match(stored_digest)):
                _add(result, "language_digest_invalid", "audit.assessment_sha256", "must be lowercase SHA-256 or null", assessment_path=assessment_path)
            else:
                expected = assessment_digest(data)
                if stored_digest != expected:
                    _add(
                        result,
                        "language_digest_mismatch",
                        "audit.assessment_sha256",
                        f"stored digest {stored_digest!r} does not match computed {expected!r}",
                        assessment_path=assessment_path,
                    )

    return result


def _load_json(path: Path) -> tuple[Any, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return None, f"file not found: {path}"
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"


def _payload(result: ValidationResult, *, digest: str | None) -> dict[str, Any]:
    return {
        "errors": [asdict(finding) for finding in result.errors],
        "warnings": [asdict(finding) for finding in result.warnings],
        "assessment_digest": digest,
    }


def cmd_validate(args: argparse.Namespace) -> int:
    assessment_path = Path(args.assessment)
    data, error = _load_json(assessment_path)
    if error is not None:
        result = ValidationResult()
        _add(result, "language_json_invalid", str(assessment_path), error, assessment_path=str(assessment_path))
        digest = None
    else:
        digest = assessment_digest(data) if isinstance(data, dict) else None
        result = validate_assessment_data(data, root=Path(args.root), assessment_path=str(assessment_path))

    payload = _payload(result, digest=digest)
    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for finding in result.findings:
            print(f"{finding.severity.upper()} {finding.code} {finding.location}: {finding.message}")
        if not result.findings:
            print(f"Scientific language assessment valid. assessment_digest={digest}")
    return 1 if result.errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="Validate a scientific language assessment JSON file.")
    validate.add_argument("assessment", help="Path to language assessment JSON.")
    validate.add_argument("--root", default=".", help="Repository root used for path checks.")
    validate.add_argument("--format", choices=("text", "json"), default="text")
    validate.set_defaults(func=cmd_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
