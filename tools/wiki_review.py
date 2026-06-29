"""Scientific Reviewer Rubric validator.

The review report is a machine-checkable record for judging whether Evidence,
Claim, explanations, or summaries are scientifically reliable enough for wiki
or paper use. The validator is read-only and fails closed on unsafe review
conclusions.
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

TOP_REQUIRED = (
    "schema_version",
    "review_id",
    "created_at_utc",
    "reviewer",
    "rubric_version",
    "target",
    "findings",
    "decision",
    "audit",
)
TOP_ALLOWED = TOP_REQUIRED

ARTIFACT_TYPES = {"evidence", "claim", "explanation", "summary"}
EVIDENCE_SUPPORT = {"supported", "partial", "unsupported", "not_applicable"}
ALTERNATIVES = {"addressed", "missing", "not_applicable"}
CATEGORY_SEPARATION = {"separated", "mixed"}
OVER_EXTRAPOLATION = {"none", "present"}
SUITABILITY = {"suitable", "candidate", "reject"}
DECISIONS = {"accept", "revise", "reject"}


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


def _add(
    result: ValidationResult,
    code: str,
    location: str,
    message: str,
    *,
    report_path: str = "<review>",
) -> None:
    result.findings.append(
        Finding(
            code=code,
            severity="error",
            path=report_path,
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


def review_digest(data: dict[str, Any]) -> str:
    body = copy.deepcopy(data)
    audit = body.get("audit")
    if isinstance(audit, dict):
        audit["review_sha256"] = None
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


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
    report_path: str,
) -> None:
    resolved, error = _safe_repo_path(value, root=root)
    if error is not None:
        _add(result, "scientific_review_path_invalid", location, error, report_path=report_path)
        return
    if resolved is not None and not resolved.is_file():
        _add(
            result,
            "scientific_review_path_missing",
            location,
            f"path does not exist or is not a file: {value!r}",
            report_path=report_path,
        )


def _validate_string_list(
    value: Any,
    *,
    result: ValidationResult,
    location: str,
    code: str,
    report_path: str,
    require_non_empty: bool = False,
) -> None:
    if not isinstance(value, list):
        _add(result, code, location, "must be a list of non-empty strings", report_path=report_path)
        return
    if require_non_empty and not value:
        _add(result, code, location, "must contain at least one entry", report_path=report_path)
        return
    for i, entry in enumerate(value):
        if not _non_empty_str(entry):
            _add(result, code, f"{location}[{i}]", "must be a non-empty string", report_path=report_path)


def _check_enum(
    value: Any,
    allowed: set[str],
    *,
    result: ValidationResult,
    location: str,
    code: str,
    report_path: str,
) -> None:
    if value not in allowed:
        _add(result, code, location, f"must be one of {sorted(allowed)}, got {value!r}", report_path=report_path)


def _check_top_keys(data: dict[str, Any], result: ValidationResult, report_path: str) -> None:
    for key in TOP_REQUIRED:
        if key not in data:
            _add(result, "scientific_review_missing_key", "<review>", f"missing required key {key!r}", report_path=report_path)
    for key in sorted(data):
        if key not in TOP_ALLOWED:
            _add(result, "scientific_review_unknown_key", "<review>", f"unknown key {key!r}", report_path=report_path)


def validate_review_data(
    data: Any,
    *,
    root: Path | str,
    report_path: str = "<review>",
) -> ValidationResult:
    result = ValidationResult()
    root_path = Path(root)

    if not isinstance(data, dict):
        _add(result, "scientific_review_not_object", "<review>", "review must be a JSON object", report_path=report_path)
        return result

    _check_top_keys(data, result, report_path)

    schema_version = data.get("schema_version")
    if not (_is_strict_int(schema_version) and schema_version == SCHEMA_VERSION):
        _add(
            result,
            "scientific_review_invalid_schema_version",
            "schema_version",
            f"schema_version must be integer {SCHEMA_VERSION}",
            report_path=report_path,
        )
    for key in ("review_id", "reviewer", "rubric_version"):
        if key in data and not _non_empty_str(data.get(key)):
            _add(result, "scientific_review_invalid_string", key, "must be a non-empty string", report_path=report_path)
    created = data.get("created_at_utc")
    if "created_at_utc" in data and not (_non_empty_str(created) and CREATED_AT_RE.match(created)):
        _add(result, "scientific_review_invalid_created_at", "created_at_utc", "must match YYYY-MM-DDTHH:MM:SSZ", report_path=report_path)

    target = data.get("target")
    if not isinstance(target, dict):
        _add(result, "scientific_review_target_invalid", "target", "must be an object", report_path=report_path)
    else:
        _check_enum(
            target.get("artifact_type"),
            ARTIFACT_TYPES,
            result=result,
            location="target.artifact_type",
            code="scientific_review_target_invalid",
            report_path=report_path,
        )
        if "artifact_path" in target:
            _validate_path(
                target["artifact_path"],
                root=root_path,
                result=result,
                location="target.artifact_path",
                report_path=report_path,
            )
        if not _non_empty_str(target.get("summary")):
            _add(result, "scientific_review_target_invalid", "target.summary", "must be a non-empty string", report_path=report_path)

    findings = data.get("findings")
    if not isinstance(findings, dict):
        _add(result, "scientific_review_findings_invalid", "findings", "must be an object", report_path=report_path)
        findings = {}

    support = findings.get("evidence_support")
    if not isinstance(support, dict):
        _add(result, "scientific_review_evidence_support_invalid", "findings.evidence_support", "must be an object", report_path=report_path)
        support = {}
    _check_enum(
        support.get("status"),
        EVIDENCE_SUPPORT,
        result=result,
        location="findings.evidence_support.status",
        code="scientific_review_evidence_support_invalid",
        report_path=report_path,
    )
    if not _non_empty_str(support.get("rationale")):
        _add(result, "scientific_review_evidence_support_invalid", "findings.evidence_support.rationale", "must be non-empty", report_path=report_path)
    _validate_string_list(
        support.get("evidence_refs"),
        result=result,
        location="findings.evidence_support.evidence_refs",
        code="scientific_review_evidence_support_invalid",
        report_path=report_path,
    )

    alternatives = findings.get("alternative_explanations")
    if not isinstance(alternatives, dict):
        _add(result, "scientific_review_alternatives_invalid", "findings.alternative_explanations", "must be an object", report_path=report_path)
        alternatives = {}
    _check_enum(
        alternatives.get("status"),
        ALTERNATIVES,
        result=result,
        location="findings.alternative_explanations.status",
        code="scientific_review_alternatives_invalid",
        report_path=report_path,
    )
    if alternatives.get("status") == "addressed":
        _validate_string_list(
            alternatives.get("alternatives"),
            result=result,
            location="findings.alternative_explanations.alternatives",
            code="scientific_review_alternatives_invalid",
            report_path=report_path,
            require_non_empty=True,
        )

    categories = findings.get("category_separation")
    if not isinstance(categories, dict):
        _add(result, "scientific_review_category_invalid", "findings.category_separation", "must be an object", report_path=report_path)
        categories = {}
    _check_enum(
        categories.get("status"),
        CATEGORY_SEPARATION,
        result=result,
        location="findings.category_separation.status",
        code="scientific_review_category_invalid",
        report_path=report_path,
    )
    for key in ("observations", "interpretations", "claims"):
        _validate_string_list(
            categories.get(key),
            result=result,
            location=f"findings.category_separation.{key}",
            code="scientific_review_category_invalid",
            report_path=report_path,
        )

    over = findings.get("over_extrapolation")
    if not isinstance(over, dict):
        _add(result, "scientific_review_over_extrapolation_invalid", "findings.over_extrapolation", "must be an object", report_path=report_path)
        over = {}
    _check_enum(
        over.get("status"),
        OVER_EXTRAPOLATION,
        result=result,
        location="findings.over_extrapolation.status",
        code="scientific_review_over_extrapolation_invalid",
        report_path=report_path,
    )
    _validate_string_list(
        over.get("examples"),
        result=result,
        location="findings.over_extrapolation.examples",
        code="scientific_review_over_extrapolation_invalid",
        report_path=report_path,
        require_non_empty=over.get("status") == "present",
    )

    suitability = findings.get("suitability")
    if not isinstance(suitability, dict):
        _add(result, "scientific_review_suitability_invalid", "findings.suitability", "must be an object", report_path=report_path)
        suitability = {}
    for key in ("wiki", "paper"):
        _check_enum(
            suitability.get(key),
            SUITABILITY,
            result=result,
            location=f"findings.suitability.{key}",
            code="scientific_review_suitability_invalid",
            report_path=report_path,
        )
    if not _non_empty_str(suitability.get("rationale")):
        _add(result, "scientific_review_suitability_invalid", "findings.suitability.rationale", "must be non-empty", report_path=report_path)

    decision = data.get("decision")
    if not isinstance(decision, dict):
        _add(result, "scientific_review_decision_invalid", "decision", "must be an object", report_path=report_path)
        decision = {}
    _check_enum(
        decision.get("status"),
        DECISIONS,
        result=result,
        location="decision.status",
        code="scientific_review_decision_invalid",
        report_path=report_path,
    )
    actions = decision.get("required_actions")
    _validate_string_list(
        actions,
        result=result,
        location="decision.required_actions",
        code="scientific_review_decision_invalid",
        report_path=report_path,
        require_non_empty=decision.get("status") in {"revise", "reject"},
    )

    accepted = decision.get("status") == "accept"
    wiki_suitable = suitability.get("wiki") == "suitable"
    paper_suitable = suitability.get("paper") == "suitable"
    any_suitable = wiki_suitable or paper_suitable

    if support.get("status") == "unsupported" and accepted:
        _add(
            result,
            "scientific_review_unsupported_accept",
            "decision.status",
            "unsupported conclusions cannot be accepted",
            report_path=report_path,
        )
    if alternatives.get("status") == "missing" and accepted:
        _add(
            result,
            "scientific_review_missing_alternatives_accept",
            "decision.status",
            "reports missing alternative explanations cannot be accepted",
            report_path=report_path,
        )
    if categories.get("status") == "mixed" and any_suitable:
        _add(
            result,
            "scientific_review_mixed_category_suitable",
            "findings.suitability",
            "mixed observation/interpretation/claim categories cannot be marked suitable",
            report_path=report_path,
        )
    if over.get("status") == "present" and any_suitable:
        _add(
            result,
            "scientific_review_over_extrapolation_suitable",
            "findings.suitability",
            "over-extrapolated outputs cannot be marked suitable",
            report_path=report_path,
        )

    audit = data.get("audit")
    if not isinstance(audit, dict):
        _add(result, "scientific_review_audit_invalid", "audit", "must be an object", report_path=report_path)
    else:
        source_files = audit.get("source_files_read")
        if not isinstance(source_files, list):
            _add(result, "scientific_review_audit_invalid", "audit.source_files_read", "must be a list", report_path=report_path)
        else:
            for i, rel_path in enumerate(source_files):
                _validate_path(
                    rel_path,
                    root=root_path,
                    result=result,
                    location=f"audit.source_files_read[{i}]",
                    report_path=report_path,
                )
        stored_digest = audit.get("review_sha256")
        if stored_digest is not None:
            if not (isinstance(stored_digest, str) and SHA256_RE.match(stored_digest)):
                _add(result, "scientific_review_digest_invalid", "audit.review_sha256", "must be lowercase SHA-256 or null", report_path=report_path)
            else:
                expected = review_digest(data)
                if stored_digest != expected:
                    _add(
                        result,
                        "scientific_review_digest_mismatch",
                        "audit.review_sha256",
                        f"stored digest {stored_digest!r} does not match computed {expected!r}",
                        report_path=report_path,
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
        "review_digest": digest,
    }


def cmd_validate(args: argparse.Namespace) -> int:
    report_path = Path(args.report)
    data, error = _load_json(report_path)
    if error is not None:
        result = ValidationResult()
        _add(result, "scientific_review_json_invalid", str(report_path), error, report_path=str(report_path))
        digest = None
    else:
        digest = review_digest(data) if isinstance(data, dict) else None
        result = validate_review_data(data, root=Path(args.root), report_path=str(report_path))

    payload = _payload(result, digest=digest)
    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for finding in result.findings:
            print(f"{finding.severity.upper()} {finding.code} {finding.location}: {finding.message}")
        if not result.findings:
            print(f"Scientific review valid. review_digest={digest}")
    return 1 if result.errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="Validate a scientific review report JSON file.")
    validate.add_argument("report", help="Path to review JSON.")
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
