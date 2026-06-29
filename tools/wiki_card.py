"""Evidence Card front matter contract: parser, validator, and legacy baseline.

This module defines the machine-readable Evidence Card front matter contract v1
and provides:

- A restricted YAML-like front matter parser (one ``key: value`` per line).
- A schema validator for machine Evidence Cards (front matter v1).
- A legacy baseline loader/writer that records ``relative_path`` and
  line-ending-normalized ``content_sha256`` for cards that have not been
  migrated to the machine contract.
- A repository-level validator that returns structured findings suitable for
  integration into ``tools/wiki_guard.py``.
- A small command-line interface with ``validate`` and ``update-baseline``
  subcommands.

This module never imports a YAML library and never edits Evidence Card content.
The legacy baseline file is updated only through the explicit
``update-baseline`` CLI command; ordinary ``validate`` invocations and the
``wiki_guard`` integration do not write the baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field as dc_field
from datetime import date as _date
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Contract constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
CARD_TYPE_EVIDENCE = "evidence"
CARD_TYPE_CLAIM = "claim"

REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "card_type",
    "card_id",
    "source_id",
    "source_location",
    "evidence_label",
    "extraction_status",
    "support_basis",
    "related_project",
)
OPTIONAL_FIELDS: tuple[str, ...] = ("verification_date", "verified_by")
ALL_FIELDS: tuple[str, ...] = REQUIRED_FIELDS + OPTIONAL_FIELDS

CLAIM_REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "card_type",
    "claim_id",
    "claim_text",
    "claim_status",
    "writing_safety",
    "evidence_refs",
    "scope_condition",
    "contradiction_status",
    "related_project",
)
CLAIM_OPTIONAL_FIELDS: tuple[str, ...] = ("verification_date", "verified_by")
CLAIM_ALL_FIELDS: tuple[str, ...] = CLAIM_REQUIRED_FIELDS + CLAIM_OPTIONAL_FIELDS

ALLOWED_EVIDENCE_LABELS: frozenset[str] = frozenset(
    {
        "Established fact",
        "Author interpretation",
        "My interpretation",
        "Open question",
        "Needs verification",
    }
)

ALLOWED_EXTRACTION_STATUSES: frozenset[str] = frozenset(
    {"placeholder", "source-extracted", "reviewed", "superseded"}
)

ALLOWED_SUPPORT_BASES: frozenset[str] = frozenset(
    {
        "primary-full-text",
        "primary-partial",
        "secondary-source",
        "metadata-only",
        "experiment-log",
    }
)

ALLOWED_CLAIM_STATUSES: frozenset[str] = frozenset(
    {"supported", "partial", "conflicting", "speculative", "needs verification"}
)

ALLOWED_WRITING_SAFETIES: frozenset[str] = frozenset(
    {"thesis-safe", "candidate", "not-safe"}
)

ALLOWED_CONTRADICTION_STATUSES: frozenset[str] = frozenset(
    {"none", "tracked", "unresolved"}
)

EVIDENCE_CARDS_DIR = "06_Evidence_Cards/Evidence_Cards"
CLAIM_CARDS_DIR = "06_Evidence_Cards/Claim_Cards"
BASELINE_RELATIVE_PATH = "05_Index/evidence_card_legacy_baseline.json"
CLAIM_BASELINE_RELATIVE_PATH = "05_Index/evidence_claim_legacy_baseline.json"
BASELINE_SCHEMA_VERSION = 1

# Placeholder strings rejected for ``source_location`` when ``support_basis`` is
# ``primary-full-text``. Comparison is performed after ``strip()`` and
# ``casefold()``-equivalent ``lower()``; non-ASCII placeholders such as the
# em dash are matched literally because they are case-stable.
PLACEHOLDER_FULLTEXT_LOCATIONS: frozenset[str] = frozenset(
    {"n/a", "tbd", "-", "—"}
)

_KEY_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)$")
_UNSAFE_TAG_RE = re.compile(r"!![A-Za-z0-9_/.+-]+")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_legal_calendar_date(value: str) -> bool:
    """Return True iff ``value`` is a real YYYY-MM-DD calendar date.

    The check is two-stage: first the lexical shape must match ``_DATE_RE``
    (four-digit year, two-digit month, two-digit day separated by ``-``),
    and then ``datetime.date`` must accept the components. This rejects
    regex-shaped but non-existent dates such as ``2026-99-99`` or
    ``2026-02-30`` while accepting genuine leap days like ``2024-02-29``.
    Uses only the Python standard library.
    """

    if not isinstance(value, str) or not _DATE_RE.match(value):
        return False
    year, month, day = value.split("-")
    try:
        _date(int(year), int(month), int(day))
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CardError:
    """A structured contract violation for an evidence card.

    ``path`` is the relative POSIX path of the card file (or the baseline
    file). ``field`` is empty when the error is not field-scoped.
    """

    path: str
    code: str
    field: str
    message: str

    def format(self) -> str:
        prefix = f"{self.path}"
        if self.field:
            prefix += f" [{self.field}]"
        return f"{prefix}: {self.message}"


@dataclass
class FrontMatterParse:
    """The result of parsing a card's optional front matter block."""

    has_front_matter: bool
    fields: dict
    errors: list[CardError] = dc_field(default_factory=list)


@dataclass
class CardKind:
    """Category of an Evidence Card file as seen by the contract."""

    is_machine: bool  # True iff a front-matter block is present at file start
    parse_failed: bool  # True iff machine card has parse-level failures


@dataclass
class ValidationFindings:
    """All findings produced by a repository scan."""

    errors: list[CardError] = dc_field(default_factory=list)
    warnings: list[CardError] = dc_field(default_factory=list)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _rel_posix(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _is_evidence_card_file(path: Path) -> bool:
    """Whether ``path`` is treated as an Evidence Card by the contract.

    Files named ``README.md`` (case-insensitive) and ``INDEX.md`` are excluded.
    """

    if not path.is_file() or path.suffix.lower() != ".md":
        return False
    name_lower = path.name.lower()
    if name_lower in {"readme.md", "index.md"}:
        return False
    return True


def iter_evidence_card_paths(root: Path) -> list[Path]:
    """Return all Evidence Card files under ``EVIDENCE_CARDS_DIR`` sorted by path."""
    base = root / EVIDENCE_CARDS_DIR
    if not base.exists():
        return []
    paths = [p for p in base.rglob("*.md") if _is_evidence_card_file(p)]
    return sorted(paths)


def _is_claim_card_file(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".md":
        return False
    name_lower = path.name.lower()
    if name_lower in {"readme.md", "index.md"}:
        return False
    return True


def iter_claim_card_paths(root: Path) -> list[Path]:
    """Return all Claim Card files under ``CLAIM_CARDS_DIR`` sorted by path."""
    base = root / CLAIM_CARDS_DIR
    if not base.exists():
        return []
    paths = [p for p in base.rglob("*.md") if _is_claim_card_file(p)]
    return sorted(paths)


# ---------------------------------------------------------------------------
# Restricted front-matter parser
# ---------------------------------------------------------------------------


def _read_card_text(path: Path) -> str:
    """Decode an evidence card as UTF-8 with BOM tolerance."""
    return path.read_text(encoding="utf-8-sig", errors="replace")


class _ListMarker:
    """Sentinel produced when a value resembles an inline YAML list."""

    __slots__ = ("raw",)

    def __init__(self, raw: str) -> None:
        self.raw = raw

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"_ListMarker({self.raw!r})"


class _DictMarker:
    """Sentinel produced when a value resembles an inline YAML mapping."""

    __slots__ = ("raw",)

    def __init__(self, raw: str) -> None:
        self.raw = raw

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"_DictMarker({self.raw!r})"


_NULL_TOKENS = {"null", "Null", "NULL", "~"}
_TRUE_TOKENS = {"true", "True", "TRUE"}
_FALSE_TOKENS = {"false", "False", "FALSE"}


def _parse_scalar(raw: str):
    """Parse the right-hand side of a ``key: value`` line.

    The grammar is intentionally restricted: integers, floats, booleans, null,
    quoted/unquoted strings, and inline list/mapping markers. Inline lists and
    mappings are kept as marker objects so that downstream validators can
    reject them as non-string values.
    """

    s = raw.strip()
    if s == "":
        return ""
    if s.startswith("["):
        return _ListMarker(s)
    if s.startswith("{"):
        return _DictMarker(s)
    if s in _NULL_TOKENS:
        return None
    if s in _TRUE_TOKENS:
        return True
    if s in _FALSE_TOKENS:
        return False
    if len(s) >= 2 and (
        (s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")
    ):
        return s[1:-1]
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            return s
    if re.fullmatch(r"-?\d+\.\d*|-?\.\d+", s):
        try:
            return float(s)
        except ValueError:
            return s
    return s


def parse_front_matter(text: str, rel_path: str = "") -> FrontMatterParse:
    """Detect and parse the front matter at the start of an Evidence Card.

    Returns a :class:`FrontMatterParse`. ``has_front_matter`` is False when no
    ``---`` delimiter line is present anywhere; in that case ``errors`` is empty
    and the file is treated as a legacy card.

    A misplaced ``---`` line (not at file start) is reported as a parse error
    and ``has_front_matter`` is set to True so callers know it was attempted.
    """

    errors: list[CardError] = []
    if text == "":
        return FrontMatterParse(has_front_matter=False, fields={}, errors=[])

    lines = text.splitlines()
    if not lines:
        return FrontMatterParse(has_front_matter=False, fields={}, errors=[])

    # Find first non-blank line.
    first_nonblank = None
    for i, line in enumerate(lines):
        if line.strip() != "":
            first_nonblank = i
            break

    delimiter_anywhere = any(line.rstrip() == "---" for line in lines)
    if first_nonblank is None or lines[first_nonblank].rstrip() != "---":
        if not delimiter_anywhere:
            return FrontMatterParse(has_front_matter=False, fields={}, errors=[])
        # A '---' delimiter exists but not at file start.
        errors.append(
            CardError(
                rel_path,
                "front_matter_misplaced",
                "",
                "front matter delimiter '---' is not at the start of the file",
            )
        )
        return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)

    if first_nonblank != 0:
        errors.append(
            CardError(
                rel_path,
                "front_matter_misplaced",
                "",
                "front matter delimiter '---' must appear on line 1, "
                "with no leading blank lines",
            )
        )
        return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)

    # Find closing delimiter.
    closing_idx: int | None = None
    for j in range(1, len(lines)):
        if lines[j].rstrip() == "---":
            closing_idx = j
            break
    if closing_idx is None:
        errors.append(
            CardError(
                rel_path,
                "front_matter_unterminated",
                "",
                "front matter is missing closing '---' delimiter",
            )
        )
        return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)

    fields: dict = {}
    seen_keys: set[str] = set()
    for k in range(1, closing_idx):
        raw_line = lines[k]
        line_no = k + 1
        if raw_line.strip() == "":
            continue
        if raw_line.startswith((" ", "\t")):
            errors.append(
                CardError(
                    rel_path,
                    "front_matter_parse_error",
                    "",
                    f"line {line_no}: indented continuation lines are not allowed; "
                    "use one 'key: value' pair per line",
                )
            )
            return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)
        if raw_line.lstrip().startswith("#"):
            errors.append(
                CardError(
                    rel_path,
                    "front_matter_parse_error",
                    "",
                    f"line {line_no}: comments are not allowed in front matter",
                )
            )
            return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)
        if _UNSAFE_TAG_RE.search(raw_line):
            errors.append(
                CardError(
                    rel_path,
                    "front_matter_unsafe_tag",
                    "",
                    f"line {line_no}: unsafe YAML tag is not allowed in restricted "
                    "front matter",
                )
            )
            return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)
        m = _KEY_LINE_RE.match(raw_line)
        if not m:
            errors.append(
                CardError(
                    rel_path,
                    "front_matter_parse_error",
                    "",
                    f"line {line_no}: cannot parse front matter line; expected "
                    "'key: value'",
                )
            )
            return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)
        key, value_raw = m.group(1), m.group(2)
        if key in seen_keys:
            errors.append(
                CardError(
                    rel_path,
                    "front_matter_duplicate_key",
                    key,
                    f"duplicate key on line {line_no}",
                )
            )
            return FrontMatterParse(has_front_matter=True, fields={}, errors=errors)
        seen_keys.add(key)
        fields[key] = _parse_scalar(value_raw)

    return FrontMatterParse(has_front_matter=True, fields=fields, errors=[])


# ---------------------------------------------------------------------------
# Field validation
# ---------------------------------------------------------------------------


def _is_strict_int_one(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == 1


def _is_invalid_string(value) -> bool:
    """Required-string-field rule for everything except schema_version.

    Reject ``None``, non-strings, empty, and whitespace-only values.
    """

    if value is None:
        return True
    if isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, (_ListMarker, _DictMarker)):
        return True
    if not isinstance(value, str):
        return True
    return value.strip() == ""


def _value_kind(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, _ListMarker):
        return "list"
    if isinstance(value, _DictMarker):
        return "dict"
    if isinstance(value, str):
        if value == "":
            return "empty-string"
        if value.strip() == "":
            return "whitespace-string"
        return "string"
    return type(value).__name__


def validate_machine_fields(fields: dict, rel_path: str) -> list[CardError]:
    """Validate the fields of a machine Evidence Card against contract v1."""

    errors: list[CardError] = []

    # Unknown keys are allowed but warned at the CLI; the contract is "extend
    # later" without breaking existing cards. For now we silently accept extras
    # so optional future fields do not fail validation.

    # Required fields presence and string-type rules.
    for fname in REQUIRED_FIELDS:
        if fname not in fields:
            errors.append(
                CardError(
                    rel_path,
                    "missing_required_field",
                    fname,
                    f"required field '{fname}' is missing",
                )
            )
            continue
        value = fields[fname]
        if fname == "schema_version":
            if not _is_strict_int_one(value):
                errors.append(
                    CardError(
                        rel_path,
                        "invalid_schema_version",
                        fname,
                        f"schema_version must be the integer literal 1; "
                        f"got {_value_kind(value)} value {value!r}",
                    )
                )
            continue
        if _is_invalid_string(value):
            errors.append(
                CardError(
                    rel_path,
                    "invalid_required_field",
                    fname,
                    f"required field '{fname}' must be a non-empty, non-whitespace "
                    f"string; got {_value_kind(value)} value {value!r}",
                )
            )

    # Field-specific enumerations and conditionals (only when value is a usable
    # string -- otherwise the missing/invalid error above already covers it).
    card_type = fields.get("card_type")
    if isinstance(card_type, str) and card_type.strip():
        if card_type != CARD_TYPE_EVIDENCE:
            errors.append(
                CardError(
                    rel_path,
                    "invalid_card_type",
                    "card_type",
                    f"card_type must be exactly 'evidence'; got {card_type!r}",
                )
            )

    label = fields.get("evidence_label")
    if isinstance(label, str) and label.strip():
        if label not in ALLOWED_EVIDENCE_LABELS:
            errors.append(
                CardError(
                    rel_path,
                    "invalid_evidence_label",
                    "evidence_label",
                    f"evidence_label {label!r} is not in allowed set "
                    f"{sorted(ALLOWED_EVIDENCE_LABELS)}",
                )
            )

    ext_status = fields.get("extraction_status")
    if isinstance(ext_status, str) and ext_status.strip():
        if ext_status not in ALLOWED_EXTRACTION_STATUSES:
            errors.append(
                CardError(
                    rel_path,
                    "invalid_extraction_status",
                    "extraction_status",
                    f"extraction_status {ext_status!r} is not in allowed set "
                    f"{sorted(ALLOWED_EXTRACTION_STATUSES)}",
                )
            )

    basis = fields.get("support_basis")
    if isinstance(basis, str) and basis.strip():
        if basis not in ALLOWED_SUPPORT_BASES:
            errors.append(
                CardError(
                    rel_path,
                    "invalid_support_basis",
                    "support_basis",
                    f"support_basis {basis!r} is not in allowed set "
                    f"{sorted(ALLOWED_SUPPORT_BASES)}",
                )
            )

    # Conditional: reviewed -> verification_date YYYY-MM-DD, verified_by string.
    if isinstance(ext_status, str) and ext_status == "reviewed":
        vdate = fields.get("verification_date")
        if vdate is None or not isinstance(vdate, str) or vdate.strip() == "":
            errors.append(
                CardError(
                    rel_path,
                    "missing_verification_date",
                    "verification_date",
                    "extraction_status 'reviewed' requires 'verification_date' "
                    "to be a non-empty YYYY-MM-DD string",
                )
            )
        elif not _is_legal_calendar_date(vdate):
            errors.append(
                CardError(
                    rel_path,
                    "invalid_verification_date",
                    "verification_date",
                    f"verification_date {vdate!r} is not a legal YYYY-MM-DD "
                    "calendar date",
                )
            )
        vby = fields.get("verified_by")
        if vby is None or not isinstance(vby, str) or vby.strip() == "":
            errors.append(
                CardError(
                    rel_path,
                    "missing_verified_by",
                    "verified_by",
                    "extraction_status 'reviewed' requires 'verified_by' to be "
                    "a non-empty string",
                )
            )

    # Conditional: primary-full-text -> source_location must be a concrete,
    # non-placeholder string (page/figure/section). Reject empty, whitespace,
    # and common placeholders after strip / case normalization.
    if isinstance(basis, str) and basis == "primary-full-text":
        loc = fields.get("source_location")
        if not isinstance(loc, str) or loc.strip() == "":
            errors.append(
                CardError(
                    rel_path,
                    "fulltext_missing_source_location",
                    "source_location",
                    "support_basis 'primary-full-text' requires 'source_location' "
                    "to be a non-empty string",
                )
            )
        else:
            normalized = loc.strip().lower()
            if normalized in PLACEHOLDER_FULLTEXT_LOCATIONS:
                errors.append(
                    CardError(
                        rel_path,
                        "fulltext_missing_source_location",
                        "source_location",
                        "support_basis 'primary-full-text' requires a concrete "
                        "'source_location' (page/figure/section); placeholder "
                        f"value {loc!r} is not allowed",
                    )
                )

    # Conditional: metadata-only / secondary-source cards may not claim
    # source-extracted or reviewed extraction status. This mirrors the legacy
    # bullet-style check so machine cards inherit the same maturity semantics.
    if (
        isinstance(basis, str)
        and basis in {"metadata-only", "secondary-source"}
        and isinstance(ext_status, str)
        and ext_status in {"source-extracted", "reviewed"}
    ):
        errors.append(
            CardError(
                rel_path,
                "metadata_impostor",
                "extraction_status",
                f"support_basis {basis!r} cannot be combined with "
                f"extraction_status {ext_status!r}; metadata-only and "
                "secondary-source cards must remain placeholder or superseded",
            )
        )

    # Optional verification_date format check even when not reviewed.
    vdate = fields.get("verification_date")
    if isinstance(vdate, str) and vdate.strip() and not _is_legal_calendar_date(vdate):
        errors.append(
            CardError(
                rel_path,
                "invalid_verification_date",
                "verification_date",
                f"verification_date {vdate!r} is not a legal YYYY-MM-DD "
                "calendar date",
            )
        )

    return errors


def _split_id_list(value: str) -> list[str]:
    return [
        item.strip()
        for item in re.split(r"\s*,\s*|\s*;\s*", value)
        if item.strip()
    ]


def validate_claim_fields(
    fields: dict,
    rel_path: str,
    valid_evidence_ids: set[str],
) -> list[CardError]:
    """Validate the fields of a machine Claim Card against contract v1."""

    errors: list[CardError] = []

    for fname in CLAIM_REQUIRED_FIELDS:
        if fname not in fields:
            errors.append(
                CardError(
                    rel_path,
                    "missing_required_field",
                    fname,
                    f"required field '{fname}' is missing",
                )
            )
            continue
        value = fields[fname]
        if fname == "schema_version":
            if not _is_strict_int_one(value):
                errors.append(
                    CardError(
                        rel_path,
                        "invalid_schema_version",
                        fname,
                        f"schema_version must be the integer literal 1; "
                        f"got {_value_kind(value)} value {value!r}",
                    )
                )
            continue
        if _is_invalid_string(value):
            code = "missing_evidence_refs" if fname == "evidence_refs" else "invalid_required_field"
            errors.append(
                CardError(
                    rel_path,
                    code,
                    fname,
                    f"required field '{fname}' must be a non-empty, "
                    f"non-whitespace string; got {_value_kind(value)} value {value!r}",
                )
            )

    card_type = fields.get("card_type")
    if isinstance(card_type, str) and card_type.strip() and card_type != CARD_TYPE_CLAIM:
        errors.append(
            CardError(
                rel_path,
                "invalid_card_type",
                "card_type",
                f"card_type must be exactly 'claim'; got {card_type!r}",
            )
        )

    status = fields.get("claim_status")
    if isinstance(status, str) and status.strip() and status not in ALLOWED_CLAIM_STATUSES:
        errors.append(
            CardError(
                rel_path,
                "invalid_claim_status",
                "claim_status",
                f"claim_status {status!r} is not in allowed set "
                f"{sorted(ALLOWED_CLAIM_STATUSES)}",
            )
        )

    safety = fields.get("writing_safety")
    if isinstance(safety, str) and safety.strip() and safety not in ALLOWED_WRITING_SAFETIES:
        errors.append(
            CardError(
                rel_path,
                "invalid_writing_safety",
                "writing_safety",
                f"writing_safety {safety!r} is not in allowed set "
                f"{sorted(ALLOWED_WRITING_SAFETIES)}",
            )
        )

    contradiction = fields.get("contradiction_status")
    if (
        isinstance(contradiction, str)
        and contradiction.strip()
        and contradiction not in ALLOWED_CONTRADICTION_STATUSES
    ):
        errors.append(
            CardError(
                rel_path,
                "invalid_contradiction_status",
                "contradiction_status",
                f"contradiction_status {contradiction!r} is not in allowed set "
                f"{sorted(ALLOWED_CONTRADICTION_STATUSES)}",
            )
        )

    refs_value = fields.get("evidence_refs")
    if isinstance(refs_value, str) and refs_value.strip():
        refs = _split_id_list(refs_value)
        if not refs:
            errors.append(
                CardError(
                    rel_path,
                    "missing_evidence_refs",
                    "evidence_refs",
                    "evidence_refs must list at least one Evidence Card id",
                )
            )
        for ref in refs:
            if ref not in valid_evidence_ids:
                errors.append(
                    CardError(
                        rel_path,
                        "unknown_evidence_ref",
                        "evidence_refs",
                        f"evidence_refs contains {ref!r}, which does not resolve "
                        "to a machine Evidence Card card_id or legacy Evidence "
                        "Card baseline stem",
                    )
                )

    if isinstance(status, str) and status in {"supported", "partial"}:
        if not isinstance(refs_value, str) or not refs_value.strip():
            errors.append(
                CardError(
                    rel_path,
                    "missing_evidence_refs",
                    "evidence_refs",
                    f"claim_status {status!r} requires at least one evidence ref",
                )
            )
        elif safety == "thesis-safe" and len(_split_id_list(refs_value)) == 0:
            errors.append(
                CardError(
                    rel_path,
                    "missing_evidence_refs",
                    "evidence_refs",
                    "thesis-safe claims require resolvable evidence refs",
                )
            )

    vdate = fields.get("verification_date")
    if isinstance(vdate, str) and vdate.strip() and not _is_legal_calendar_date(vdate):
        errors.append(
            CardError(
                rel_path,
                "invalid_verification_date",
                "verification_date",
                f"verification_date {vdate!r} is not a legal YYYY-MM-DD "
                "calendar date",
            )
        )

    return errors


# ---------------------------------------------------------------------------
# Legacy baseline
# ---------------------------------------------------------------------------


def _normalized_content_bytes(path: Path) -> bytes:
    """Read ``path`` bytes with platform line endings normalized to LF.

    The legacy baseline is committed and checked by both Windows worktrees and
    Linux CI. Hashing raw checkout bytes would make unchanged Markdown files
    appear modified when Git normalizes line endings differently. This keeps
    all other bytes intact and only canonicalizes CRLF/CR to LF.
    """

    data = path.read_bytes()
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def compute_content_sha256(path: Path) -> str:
    """SHA-256 of ``path`` after cross-platform line-ending normalization."""
    h = hashlib.sha256()
    h.update(_normalized_content_bytes(path))
    return h.hexdigest()


def baseline_path(root: Path, relative_path: str = BASELINE_RELATIVE_PATH) -> Path:
    return root / relative_path


def claim_baseline_path(root: Path) -> Path:
    return baseline_path(root, CLAIM_BASELINE_RELATIVE_PATH)


def load_baseline(
    root: Path,
    relative_path: str = BASELINE_RELATIVE_PATH,
) -> tuple[dict | None, list[CardError]]:
    """Load and validate the legacy baseline file.

    Returns ``(data, errors)``. ``data`` is None when the file is missing or
    structurally invalid; in that case the caller should treat all legacy
    cards as un-baselined.
    """

    path = baseline_path(root, relative_path)
    rel_path = relative_path
    if not path.exists():
        return None, [
            CardError(
                rel_path,
                "baseline_missing",
                "",
                "evidence card legacy baseline file is missing",
            )
        ]
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, [
            CardError(
                rel_path,
                "baseline_read_error",
                "",
                f"could not read baseline: {exc}",
            )
        ]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [
            CardError(
                rel_path,
                "baseline_invalid",
                "",
                f"baseline is not valid JSON: {exc.msg} (line {exc.lineno})",
            )
        ]
    if not isinstance(data, dict):
        return None, [
            CardError(
                rel_path,
                "baseline_invalid",
                "",
                "baseline top-level value must be a JSON object",
            )
        ]
    if not _is_strict_int_one(data.get("schema_version")):
        return None, [
            CardError(
                rel_path,
                "baseline_invalid",
                "schema_version",
                f"baseline schema_version must be the integer literal "
                f"{BASELINE_SCHEMA_VERSION}; got {_value_kind(data.get('schema_version'))} "
                f"value {data.get('schema_version')!r}",
            )
        ]
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        return None, [
            CardError(
                rel_path,
                "baseline_invalid",
                "entries",
                "baseline 'entries' must be a JSON array",
            )
        ]
    cleaned: list[dict] = []
    seen_paths: set[str] = set()
    errors: list[CardError] = []
    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            errors.append(
                CardError(
                    rel_path,
                    "baseline_invalid",
                    f"entries[{idx}]",
                    "entry must be a JSON object",
                )
            )
            continue
        rp = entry.get("relative_path")
        sha = entry.get("content_sha256")
        if not isinstance(rp, str) or rp.strip() == "":
            errors.append(
                CardError(
                    rel_path,
                    "baseline_invalid",
                    f"entries[{idx}].relative_path",
                    "relative_path must be a non-empty string",
                )
            )
            continue
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            errors.append(
                CardError(
                    rel_path,
                    "baseline_invalid",
                    f"entries[{idx}].content_sha256",
                    "content_sha256 must be a 64-character hexadecimal string",
                )
            )
            continue
        rp_norm = rp.replace("\\", "/")
        if rp_norm in seen_paths:
            errors.append(
                CardError(
                    rel_path,
                    "baseline_invalid",
                    f"entries[{idx}].relative_path",
                    f"relative_path {rp_norm!r} is duplicated in baseline",
                )
            )
            continue
        seen_paths.add(rp_norm)
        cleaned.append(
            {"relative_path": rp_norm, "content_sha256": sha.lower()}
        )
    if errors:
        return None, errors
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "entries": cleaned,
    }, []


def compute_baseline(root: Path) -> dict:
    """Build a fresh baseline payload for all current legacy cards.

    A "legacy card" here is any Evidence Card file that does not start with a
    front matter block. Files with front matter (machine cards) are excluded
    from the baseline because the contract validates them mechanically.
    """

    entries: list[dict] = []
    for path in iter_evidence_card_paths(root):
        text = _read_card_text(path)
        parse = parse_front_matter(text, _rel_posix(root, path))
        if parse.has_front_matter:
            continue
        entries.append(
            {
                "relative_path": _rel_posix(root, path),
                "content_sha256": compute_content_sha256(path),
            }
        )
    entries.sort(key=lambda e: e["relative_path"])
    return {"schema_version": BASELINE_SCHEMA_VERSION, "entries": entries}


def compute_claim_baseline(root: Path) -> dict:
    """Build a fresh baseline payload for all current legacy Claim Cards."""

    entries: list[dict] = []
    for path in iter_claim_card_paths(root):
        text = _read_card_text(path)
        parse = parse_front_matter(text, _rel_posix(root, path))
        if parse.has_front_matter:
            continue
        entries.append(
            {
                "relative_path": _rel_posix(root, path),
                "content_sha256": compute_content_sha256(path),
            }
        )
    entries.sort(key=lambda e: e["relative_path"])
    return {"schema_version": BASELINE_SCHEMA_VERSION, "entries": entries}


def write_baseline(
    root: Path,
    data: dict,
    relative_path: str = BASELINE_RELATIVE_PATH,
) -> None:
    """Write the baseline file with stable formatting (sorted, 2-space indent)."""
    path = baseline_path(root, relative_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": int(data.get("schema_version", BASELINE_SCHEMA_VERSION)),
        "entries": [
            {
                "relative_path": e["relative_path"],
                "content_sha256": e["content_sha256"],
            }
            for e in sorted(data.get("entries", []), key=lambda e: e["relative_path"])
        ],
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_claim_baseline(root: Path, data: dict) -> None:
    """Write the Claim Card legacy baseline file."""
    write_baseline(root, data, CLAIM_BASELINE_RELATIVE_PATH)


# ---------------------------------------------------------------------------
# Repository-level validation
# ---------------------------------------------------------------------------


def validate_repository(root: Path) -> ValidationFindings:
    """Validate all Evidence Cards under ``root`` against contract v1.

    The findings are partitioned into errors and warnings:

    - ``error``: a machine card that fails the schema, a legacy card whose
      content has changed since the baseline was last updated, or a new
      Evidence Card without front matter.
    - ``warning``: a baseline entry whose target file no longer exists, or an
      unreadable Evidence Card.
    """

    findings = ValidationFindings()

    paths = iter_evidence_card_paths(root)
    rel_to_path: dict[str, Path] = {_rel_posix(root, p): p for p in paths}

    baseline, baseline_errors = load_baseline(root)
    # Baseline-load errors are turned into errors *only when* there are legacy
    # cards in the repo; an entirely-machine repo can run without a baseline.
    legacy_paths: list[Path] = []
    machine_paths: list[Path] = []
    parse_errors_by_path: dict[str, list[CardError]] = {}
    fields_by_path: dict[str, dict] = {}

    for path in paths:
        rel = _rel_posix(root, path)
        try:
            text = _read_card_text(path)
        except OSError as exc:
            findings.warnings.append(
                CardError(rel, "card_read_error", "", f"could not read card: {exc}")
            )
            continue
        parse = parse_front_matter(text, rel)
        if not parse.has_front_matter:
            legacy_paths.append(path)
            continue
        machine_paths.append(path)
        if parse.errors:
            parse_errors_by_path[rel] = list(parse.errors)
            findings.errors.extend(parse.errors)
            continue
        fields_by_path[rel] = parse.fields
        schema_errors = validate_machine_fields(parse.fields, rel)
        if schema_errors:
            findings.errors.extend(schema_errors)

    # Cross-card uniqueness on card_id.
    seen_ids: dict[str, str] = {}
    for rel, fields in fields_by_path.items():
        cid = fields.get("card_id")
        if not isinstance(cid, str) or cid.strip() == "":
            continue
        if cid in seen_ids:
            findings.errors.append(
                CardError(
                    rel,
                    "duplicate_card_id",
                    "card_id",
                    f"card_id {cid!r} is also used by {seen_ids[cid]}",
                )
            )
        else:
            seen_ids[cid] = rel

    # Legacy/baseline reconciliation.
    if legacy_paths:
        if baseline is None:
            for err in baseline_errors:
                findings.errors.append(err)
            for path in legacy_paths:
                rel = _rel_posix(root, path)
                findings.errors.append(
                    CardError(
                        rel,
                        "legacy_card_unbaselined",
                        "",
                        "Evidence Card has no front matter and the legacy "
                        "baseline is missing or invalid; new cards must use "
                        "machine front matter",
                    )
                )
        else:
            baseline_entries = {
                e["relative_path"]: e["content_sha256"] for e in baseline["entries"]
            }
            for path in legacy_paths:
                rel = _rel_posix(root, path)
                if rel not in baseline_entries:
                    findings.errors.append(
                        CardError(
                            rel,
                            "legacy_card_unbaselined",
                            "",
                            "new Evidence Card does not have machine front "
                            "matter; new cards must follow the front matter "
                            "contract (see 06_Evidence_Cards/README.md)",
                        )
                    )
                    continue
                actual_hash = compute_content_sha256(path)
                if actual_hash.lower() != baseline_entries[rel].lower():
                    findings.errors.append(
                        CardError(
                            rel,
                            "legacy_card_modified",
                            "",
                            "legacy Evidence Card content has changed; modified "
                            "historical cards must be migrated to machine front "
                            "matter or have their baseline entry refreshed via "
                            "'python tools/wiki_card.py update-baseline'",
                        )
                    )

    # Stale baseline entries are warnings, never errors.
    if baseline is not None:
        for entry in baseline["entries"]:
            rel = entry["relative_path"]
            if rel not in rel_to_path:
                findings.warnings.append(
                    CardError(
                        rel,
                        "baseline_stale_entry",
                        "",
                        "baseline entry refers to a file that no longer exists; "
                        "remove the entry via 'python tools/wiki_card.py "
                        "update-baseline'",
                    )
                )

    valid_evidence_ids: set[str] = set()
    for rel, fields in fields_by_path.items():
        cid = fields.get("card_id")
        if isinstance(cid, str) and cid.strip():
            valid_evidence_ids.add(cid)
    if baseline is not None:
        for entry in baseline["entries"]:
            rel = entry["relative_path"]
            if rel in rel_to_path:
                valid_evidence_ids.add(Path(rel).stem)

    claim_paths = iter_claim_card_paths(root)
    claim_rel_to_path: dict[str, Path] = {
        _rel_posix(root, p): p for p in claim_paths
    }
    claim_baseline, claim_baseline_errors = load_baseline(
        root, CLAIM_BASELINE_RELATIVE_PATH,
    )
    legacy_claim_paths: list[Path] = []
    claim_fields_by_path: dict[str, dict] = {}
    for path in claim_paths:
        rel = _rel_posix(root, path)
        try:
            text = _read_card_text(path)
        except OSError as exc:
            findings.warnings.append(
                CardError(rel, "claim_card_read_error", "", f"could not read card: {exc}")
            )
            continue
        parse = parse_front_matter(text, rel)
        if not parse.has_front_matter:
            legacy_claim_paths.append(path)
            continue
        if parse.errors:
            findings.errors.extend(
                CardError(e.path, f"claim_{e.code}", e.field, e.message)
                for e in parse.errors
            )
            continue
        claim_fields_by_path[rel] = parse.fields
        schema_errors = validate_claim_fields(parse.fields, rel, valid_evidence_ids)
        if schema_errors:
            findings.errors.extend(schema_errors)

    seen_claim_ids: dict[str, str] = {}
    for rel, fields in claim_fields_by_path.items():
        cid = fields.get("claim_id")
        if not isinstance(cid, str) or cid.strip() == "":
            continue
        if cid in seen_claim_ids:
            findings.errors.append(
                CardError(
                    rel,
                    "duplicate_claim_id",
                    "claim_id",
                    f"claim_id {cid!r} is also used by {seen_claim_ids[cid]}",
                )
            )
        else:
            seen_claim_ids[cid] = rel

    if legacy_claim_paths:
        if claim_baseline is None:
            for err in claim_baseline_errors:
                findings.errors.append(
                    CardError(
                        err.path,
                        f"claim_{err.code}",
                        err.field,
                        err.message,
                    )
                )
            for path in legacy_claim_paths:
                rel = _rel_posix(root, path)
                findings.errors.append(
                    CardError(
                        rel,
                        "claim_legacy_card_unbaselined",
                        "",
                        "Claim Card has no front matter and the legacy claim "
                        "baseline is missing or invalid; new claim cards must "
                        "use machine front matter",
                    )
                )
        else:
            claim_entries = {
                e["relative_path"]: e["content_sha256"]
                for e in claim_baseline["entries"]
            }
            for path in legacy_claim_paths:
                rel = _rel_posix(root, path)
                if rel not in claim_entries:
                    findings.errors.append(
                        CardError(
                            rel,
                            "claim_legacy_card_unbaselined",
                            "",
                            "new Claim Card does not have machine front matter; "
                            "new cards must follow the Claim Card contract",
                        )
                    )
                    continue
                actual_hash = compute_content_sha256(path)
                if actual_hash.lower() != claim_entries[rel].lower():
                    findings.errors.append(
                        CardError(
                            rel,
                            "claim_legacy_card_modified",
                            "",
                            "legacy Claim Card content has changed; modified "
                            "historical cards must be migrated to machine front "
                            "matter or have their baseline entry refreshed via "
                            "'python tools/wiki_card.py update-baseline'",
                        )
                    )

    if claim_baseline is not None:
        for entry in claim_baseline["entries"]:
            rel = entry["relative_path"]
            if rel not in claim_rel_to_path:
                findings.warnings.append(
                    CardError(
                        rel,
                        "claim_baseline_stale_entry",
                        "",
                        "claim baseline entry refers to a file that no longer "
                        "exists; remove the entry via 'python tools/wiki_card.py "
                        "update-baseline'",
                    )
                )

    return findings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _format_findings_text(findings: ValidationFindings) -> str:
    out: list[str] = []
    for err in findings.errors:
        out.append(f"ERROR {err.code} {err.format()}")
    for warn in findings.warnings:
        out.append(f"WARNING {warn.code} {warn.format()}")
    if not findings.errors and not findings.warnings:
        out.append("Evidence Card contract: no problems found.")
    return "\n".join(out)


def _format_findings_json(findings: ValidationFindings) -> str:
    def to_dict(e: CardError) -> dict:
        return {
            "path": e.path,
            "code": e.code,
            "field": e.field,
            "message": e.message,
        }

    return json.dumps(
        {
            "errors": [to_dict(e) for e in findings.errors],
            "warnings": [to_dict(e) for e in findings.warnings],
        },
        ensure_ascii=False,
        indent=2,
    )


def cmd_validate(root: Path, output_format: str) -> int:
    findings = validate_repository(root)
    if output_format == "json":
        print(_format_findings_json(findings))
    else:
        print(_format_findings_text(findings))
    return 1 if findings.errors else 0


def cmd_update_baseline(root: Path) -> int:
    data = compute_baseline(root)
    write_baseline(root, data)
    claim_data = compute_claim_baseline(root)
    write_claim_baseline(root, claim_data)
    print(
        f"Wrote {BASELINE_RELATIVE_PATH} with {len(data['entries'])} legacy "
        "Evidence Card entries."
    )
    print(
        f"Wrote {CLAIM_BASELINE_RELATIVE_PATH} with "
        f"{len(claim_data['entries'])} legacy Claim Card entries."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wiki_card.py",
        description=(
            "Evidence Card front matter contract: validate machine cards "
            "and reconcile legacy cards against the legacy baseline."
        ),
    )
    parser.add_argument("--root", default=".", help="Wiki root directory.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser(
        "validate",
        help="Validate all Evidence Cards. Does not modify the baseline file.",
    )
    p_validate.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format.",
    )

    sub.add_parser(
        "update-baseline",
        help=(
            "Recompute and overwrite the legacy baseline. This is the only "
            "command that may modify 05_Index/evidence_card_legacy_baseline.json."
        ),
    )

    args = parser.parse_args(argv)
    root = Path(args.root).resolve()

    if args.command == "validate":
        return cmd_validate(root, args.format)
    if args.command == "update-baseline":
        return cmd_update_baseline(root)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
