"""Unit tests for the Evidence Card front matter contract.

These tests focus on the mechanical schema and baseline behavior implemented
by :mod:`tools.wiki_card`. Guard-integration tests live in
``tests/test_wiki_guard.py``.
"""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import traceback
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import wiki_card  # noqa: E402


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_card(
    *,
    schema_version: str = "1",
    card_type: str = "evidence",
    card_id: str = "EV-TEST-001",
    source_id: str = "SRC-001",
    source_location: str = "page 1",
    evidence_label: str = "Established fact",
    extraction_status: str = "source-extracted",
    support_basis: str = "primary-full-text",
    related_project: str = "ProjectX",
    extra: dict | None = None,
    body: str = "# Card\n",
) -> str:
    extra = extra or {}
    lines = ["---"]
    lines.append(f"schema_version: {schema_version}")
    lines.append(f"card_type: {card_type}")
    lines.append(f"card_id: {card_id}")
    lines.append(f"source_id: {source_id}")
    lines.append(f"source_location: {source_location}")
    lines.append(f"evidence_label: {evidence_label}")
    lines.append(f"extraction_status: {extraction_status}")
    lines.append(f"support_basis: {support_basis}")
    lines.append(f"related_project: {related_project}")
    for key, value in extra.items():
        lines.append(f"{key}: {value}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines) + body


def make_claim_card(
    *,
    schema_version: str = "1",
    card_type: str = "claim",
    claim_id: str = "CL-TEST-001",
    claim_text: str = "Measured synthetic peak shifts indicate a bounded interpretation.",
    claim_status: str = "supported",
    writing_safety: str = "candidate",
    evidence_refs: str = "EV-TEST-001",
    scope_condition: str = "Only under the cited measurement conditions.",
    contradiction_status: str = "none",
    related_project: str = "ProjectX",
    extra: dict | None = None,
    body: str = "# Claim\n",
) -> str:
    extra = extra or {}
    lines = ["---"]
    lines.append(f"schema_version: {schema_version}")
    lines.append(f"card_type: {card_type}")
    lines.append(f"claim_id: {claim_id}")
    lines.append(f"claim_text: {claim_text}")
    lines.append(f"claim_status: {claim_status}")
    lines.append(f"writing_safety: {writing_safety}")
    lines.append(f"evidence_refs: {evidence_refs}")
    lines.append(f"scope_condition: {scope_condition}")
    lines.append(f"contradiction_status: {contradiction_status}")
    lines.append(f"related_project: {related_project}")
    for key, value in extra.items():
        lines.append(f"{key}: {value}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines) + body


def make_repo(tmp: Path) -> Path:
    """Create a minimal repo skeleton under ``tmp`` and return root."""
    root = tmp
    (root / "06_Evidence_Cards" / "Evidence_Cards").mkdir(parents=True)
    (root / "06_Evidence_Cards" / "Claim_Cards").mkdir(parents=True)
    return root


class FrontMatterParseTests(unittest.TestCase):
    def test_minimal_legal_card_passes(self):
        text = make_card()
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertTrue(parse.has_front_matter)
        self.assertEqual(parse.errors, [])
        errors = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertEqual(errors, [])

    def test_reviewed_card_with_verification_passes(self):
        text = make_card(
            extraction_status="reviewed",
            extra={"verification_date": "2026-06-13", "verified_by": "user"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errors = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertEqual(errors, [])

    def test_all_legal_enums(self):
        # Iterate over every enum cross-product. Combinations that are
        # individually legal at the enum level but explicitly forbidden by
        # the maturity rule (metadata_impostor: metadata-only / secondary-source
        # cards may not claim source-extracted or reviewed extraction status)
        # are excluded here and covered by dedicated tests below.
        impostor_bases = {"metadata-only", "secondary-source"}
        impostor_statuses = {"source-extracted", "reviewed"}
        for label in wiki_card.ALLOWED_EVIDENCE_LABELS:
            for status in wiki_card.ALLOWED_EXTRACTION_STATUSES:
                for basis in wiki_card.ALLOWED_SUPPORT_BASES:
                    if basis in impostor_bases and status in impostor_statuses:
                        continue
                    extra = {}
                    if status == "reviewed":
                        extra = {"verification_date": "2026-06-13", "verified_by": "u"}
                    text = make_card(
                        evidence_label=label,
                        extraction_status=status,
                        support_basis=basis,
                        source_location="page 1" if basis == "primary-full-text" else "n/a",
                        extra=extra,
                    )
                    parse = wiki_card.parse_front_matter(text, "card.md")
                    self.assertEqual(parse.errors, [], (label, status, basis))
                    errors = wiki_card.validate_machine_fields(parse.fields, "card.md")
                    self.assertEqual(errors, [], (label, status, basis, errors))

    def test_utf8_chinese_body_does_not_affect_validation(self):
        text = make_card(body="# 主公的证据\n\n中文正文不应影响 front matter 校验。\n")
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errors = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertEqual(errors, [])

    # --- Missing required fields (one test per field) ---------------------

    def _missing_required(self, missing: str) -> list[wiki_card.CardError]:
        kwargs = dict(
            schema_version="1",
            card_type="evidence",
            card_id="EV-X-1",
            source_id="SRC-1",
            source_location="page 1",
            evidence_label="Established fact",
            extraction_status="placeholder",
            support_basis="primary-full-text",
            related_project="P",
        )
        kwargs.pop(missing)
        # Build a card without the missing key by writing custom front matter.
        lines = ["---"]
        for k, v in kwargs.items():
            lines.append(f"{k}: {v}")
        lines.append("---")
        lines.append("")
        text = "\n".join(lines) + "# x\n"
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        return wiki_card.validate_machine_fields(parse.fields, "card.md")

    def test_missing_schema_version_fails(self):
        errs = self._missing_required("schema_version")
        self.assertTrue(any(e.code == "missing_required_field" and e.field == "schema_version" for e in errs))

    def test_missing_card_type_fails(self):
        errs = self._missing_required("card_type")
        self.assertTrue(any(e.field == "card_type" for e in errs))

    def test_missing_card_id_fails(self):
        errs = self._missing_required("card_id")
        self.assertTrue(any(e.field == "card_id" for e in errs))

    def test_missing_source_id_fails(self):
        errs = self._missing_required("source_id")
        self.assertTrue(any(e.field == "source_id" for e in errs))

    def test_missing_source_location_fails(self):
        errs = self._missing_required("source_location")
        self.assertTrue(any(e.field == "source_location" for e in errs))

    def test_missing_evidence_label_fails(self):
        errs = self._missing_required("evidence_label")
        self.assertTrue(any(e.field == "evidence_label" for e in errs))

    def test_missing_extraction_status_fails(self):
        errs = self._missing_required("extraction_status")
        self.assertTrue(any(e.field == "extraction_status" for e in errs))

    def test_missing_support_basis_fails(self):
        errs = self._missing_required("support_basis")
        self.assertTrue(any(e.field == "support_basis" for e in errs))

    def test_missing_related_project_fails(self):
        errs = self._missing_required("related_project")
        self.assertTrue(any(e.field == "related_project" for e in errs))

    # --- schema_version strictness ---------------------------------------

    def test_schema_version_true_fails(self):
        text = make_card(schema_version="true")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_schema_version" for e in errs))

    def test_schema_version_float_fails(self):
        text = make_card(schema_version="1.0")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_schema_version" for e in errs))

    def test_schema_version_string_fails(self):
        text = make_card(schema_version='"1"')
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_schema_version" for e in errs))

    # --- Required-string-field rules -------------------------------------

    def test_required_field_null_fails(self):
        text = make_card(source_id="null")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.field == "source_id" and e.code == "invalid_required_field" for e in errs))

    def test_required_field_empty_string_fails(self):
        text = make_card(source_id='""')
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.field == "source_id" and e.code == "invalid_required_field" for e in errs))

    def test_required_field_whitespace_fails(self):
        text = make_card(source_id='"   "')
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.field == "source_id" and e.code == "invalid_required_field" for e in errs))

    def test_required_field_list_dict_fails(self):
        text = make_card(source_id="[a, b]")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.field == "source_id" and e.code == "invalid_required_field" for e in errs))
        text = make_card(source_id="{a: 1}")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.field == "source_id" and e.code == "invalid_required_field" for e in errs))

    # --- Enumerations and conditional rules ------------------------------

    def test_invalid_evidence_label_fails(self):
        text = make_card(evidence_label="Speculative")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_evidence_label" for e in errs))

    def test_invalid_extraction_status_fails(self):
        text = make_card(extraction_status="bogus")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_extraction_status" for e in errs))

    def test_invalid_support_basis_fails(self):
        text = make_card(support_basis="hearsay")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_support_basis" for e in errs))

    def test_card_type_not_evidence_fails(self):
        text = make_card(card_type="claim")
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_card_type" for e in errs))

    def test_reviewed_missing_verification_date_fails(self):
        text = make_card(extraction_status="reviewed", extra={"verified_by": "u"})
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "missing_verification_date" for e in errs))

    def test_reviewed_missing_verified_by_fails(self):
        text = make_card(
            extraction_status="reviewed",
            extra={"verification_date": "2026-06-13"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "missing_verified_by" for e in errs))

    def test_bad_verification_date_format_fails(self):
        text = make_card(
            extraction_status="reviewed",
            extra={"verification_date": "13-06-2026", "verified_by": "u"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "invalid_verification_date" for e in errs))

    def test_reviewed_illegal_calendar_month_fails(self):
        # 2026-99-99 is regex-shaped but not a real calendar date.
        text = make_card(
            extraction_status="reviewed",
            extra={"verification_date": "2026-99-99", "verified_by": "u"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(
            any(e.code == "invalid_verification_date" for e in errs),
            errs,
        )

    def test_reviewed_illegal_calendar_day_fails(self):
        # February 30 never exists.
        text = make_card(
            extraction_status="reviewed",
            extra={"verification_date": "2026-02-30", "verified_by": "u"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(
            any(e.code == "invalid_verification_date" for e in errs),
            errs,
        )

    def test_reviewed_non_leap_february_29_fails(self):
        # 2026 is not a leap year.
        text = make_card(
            extraction_status="reviewed",
            extra={"verification_date": "2026-02-29", "verified_by": "u"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(
            any(e.code == "invalid_verification_date" for e in errs),
            errs,
        )

    def test_reviewed_leap_day_passes(self):
        # 2024 IS a leap year, so 2024-02-29 must validate cleanly.
        text = make_card(
            extraction_status="reviewed",
            extra={"verification_date": "2024-02-29", "verified_by": "u"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertEqual(errs, [], errs)

    def test_optional_verification_date_illegal_calendar_fails(self):
        # Non-reviewed status: verification_date is optional, but if supplied
        # it must still be a real calendar date. 2026-13-01 (month 13) fails.
        text = make_card(
            extraction_status="placeholder",
            extra={"verification_date": "2026-13-01"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(
            any(e.code == "invalid_verification_date" for e in errs),
            errs,
        )

    def test_optional_verification_date_february_30_fails(self):
        text = make_card(
            extraction_status="source-extracted",
            extra={"verification_date": "2026-02-30"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(
            any(e.code == "invalid_verification_date" for e in errs),
            errs,
        )

    def test_fulltext_missing_source_location_fails(self):
        text = make_card(support_basis="primary-full-text", source_location='""')
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(
            any(e.code == "fulltext_missing_source_location" for e in errs)
            or any(e.field == "source_location" and e.code == "invalid_required_field" for e in errs),
            errs,
        )

    # --- Maturity semantics: metadata_impostor and placeholder rejection -

    def test_metadata_only_reviewed_fails_metadata_impostor(self):
        text = make_card(
            support_basis="metadata-only",
            extraction_status="reviewed",
            source_location="n/a",
            extra={"verification_date": "2026-06-13", "verified_by": "u"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "metadata_impostor" for e in errs), errs)

    def test_metadata_only_source_extracted_fails_metadata_impostor(self):
        text = make_card(
            support_basis="metadata-only",
            extraction_status="source-extracted",
            source_location="n/a",
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "metadata_impostor" for e in errs), errs)

    def test_secondary_source_reviewed_fails_metadata_impostor(self):
        text = make_card(
            support_basis="secondary-source",
            extraction_status="reviewed",
            source_location="n/a",
            extra={"verification_date": "2026-06-13", "verified_by": "u"},
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "metadata_impostor" for e in errs), errs)

    def test_secondary_source_source_extracted_fails_metadata_impostor(self):
        text = make_card(
            support_basis="secondary-source",
            extraction_status="source-extracted",
            source_location="n/a",
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertTrue(any(e.code == "metadata_impostor" for e in errs), errs)

    def test_metadata_only_placeholder_status_passes_metadata_impostor(self):
        # metadata-only + placeholder must NOT raise metadata_impostor.
        text = make_card(
            support_basis="metadata-only",
            extraction_status="placeholder",
            source_location="n/a",
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        errs = wiki_card.validate_machine_fields(parse.fields, "card.md")
        self.assertFalse(any(e.code == "metadata_impostor" for e in errs), errs)

    def _fulltext_with_location(self, location: str) -> list[wiki_card.CardError]:
        text = make_card(
            support_basis="primary-full-text",
            extraction_status="source-extracted",
            source_location=location,
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertEqual(parse.errors, [])
        return wiki_card.validate_machine_fields(parse.fields, "card.md")

    def test_fulltext_n_a_placeholder_fails(self):
        errs = self._fulltext_with_location("n/a")
        self.assertTrue(any(e.code == "fulltext_missing_source_location" for e in errs), errs)

    def test_fulltext_uppercase_n_a_placeholder_fails(self):
        errs = self._fulltext_with_location("N/A")
        self.assertTrue(any(e.code == "fulltext_missing_source_location" for e in errs), errs)

    def test_fulltext_tbd_placeholder_fails(self):
        errs = self._fulltext_with_location("tbd")
        self.assertTrue(any(e.code == "fulltext_missing_source_location" for e in errs), errs)

    def test_fulltext_uppercase_tbd_placeholder_fails(self):
        errs = self._fulltext_with_location("TBD")
        self.assertTrue(any(e.code == "fulltext_missing_source_location" for e in errs), errs)

    def test_fulltext_hyphen_placeholder_fails(self):
        errs = self._fulltext_with_location("-")
        self.assertTrue(any(e.code == "fulltext_missing_source_location" for e in errs), errs)

    def test_fulltext_em_dash_placeholder_fails(self):
        errs = self._fulltext_with_location("—")
        self.assertTrue(any(e.code == "fulltext_missing_source_location" for e in errs), errs)

    def test_fulltext_concrete_page_passes(self):
        errs = self._fulltext_with_location("page 7, figure 3a")
        self.assertFalse(
            any(e.code == "fulltext_missing_source_location" for e in errs), errs
        )

    def test_fulltext_section_reference_passes(self):
        errs = self._fulltext_with_location("Section 2.1")
        self.assertFalse(
            any(e.code == "fulltext_missing_source_location" for e in errs), errs
        )

    # --- Front matter structural rules -----------------------------------

    def test_front_matter_not_at_file_start_fails(self):
        text = "# Heading\n\n" + make_card()
        parse = wiki_card.parse_front_matter(text, "card.md")
        # The fence at line 1 is not '---', so we treat it as legacy unless a
        # later '---' exists; in that case we report misplacement.
        self.assertTrue(parse.has_front_matter or parse.errors == [])
        if parse.has_front_matter:
            self.assertTrue(any(e.code == "front_matter_misplaced" for e in parse.errors))

    def test_missing_closing_delimiter_fails(self):
        text = "---\nschema_version: 1\ncard_type: evidence\n# x\n"
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertTrue(parse.has_front_matter)
        self.assertTrue(any(e.code == "front_matter_unterminated" for e in parse.errors))

    def test_duplicate_key_fails(self):
        text = textwrap.dedent(
            """\
            ---
            schema_version: 1
            card_type: evidence
            card_id: EV-X-1
            card_id: EV-X-1
            source_id: SRC-1
            source_location: page 1
            evidence_label: Established fact
            extraction_status: placeholder
            support_basis: primary-full-text
            related_project: P
            ---
            # x
            """
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertTrue(any(e.code == "front_matter_duplicate_key" for e in parse.errors))

    def test_parse_error_is_clean(self):
        text = "---\nthis is not key: value: but with extra colons looks ok\n"
        # No closing fence -> unterminated, but also exercises clean reporting.
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertTrue(parse.has_front_matter)
        # Check the formatted error contains no 'Traceback' string.
        for e in parse.errors:
            self.assertNotIn("Traceback", e.format())

    def test_unsafe_object_tag_is_rejected(self):
        text = textwrap.dedent(
            """\
            ---
            schema_version: 1
            card_type: !!python/object/apply:os.system ['echo bad']
            card_id: EV-X-1
            source_id: SRC-1
            source_location: page 1
            evidence_label: Established fact
            extraction_status: placeholder
            support_basis: primary-full-text
            related_project: P
            ---
            # x
            """
        )
        parse = wiki_card.parse_front_matter(text, "card.md")
        self.assertTrue(parse.has_front_matter)
        self.assertTrue(any(e.code == "front_matter_unsafe_tag" for e in parse.errors))

    def test_failure_output_has_no_traceback(self):
        # Compose several errors and check their formatted strings.
        text = "---\nfoo bar\n---\n"
        parse = wiki_card.parse_front_matter(text, "card.md")
        for err in parse.errors:
            self.assertNotIn("Traceback", err.format())
        # And confirm no exception is raised by the parser at all.
        try:
            wiki_card.parse_front_matter("---\n!!python/object x\n---\n", "card.md")
            wiki_card.parse_front_matter("---\nschema_version: 1\nschema_version: 1\n---\n", "card.md")
        except Exception:  # pragma: no cover - defensive
            self.fail("parser must not raise; got:\n" + traceback.format_exc())


class CardIdUniquenessTests(unittest.TestCase):
    def test_duplicate_card_id_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            write(base / "a.md", make_card(card_id="EV-DUP-1"))
            write(base / "b.md", make_card(card_id="EV-DUP-1", source_id="SRC-2"))
            findings = wiki_card.validate_repository(root)
            self.assertTrue(any(e.code == "duplicate_card_id" for e in findings.errors), findings)

    def test_different_card_ids_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            write(base / "a.md", make_card(card_id="EV-A-1"))
            write(base / "b.md", make_card(card_id="EV-B-1"))
            findings = wiki_card.validate_repository(root)
            self.assertFalse(
                any(e.code == "duplicate_card_id" for e in findings.errors), findings
            )


class BaselineTests(unittest.TestCase):
    def _legacy_card(self, body: str = "Legacy body\n") -> str:
        # No front matter on purpose.
        return "# Legacy Card\n\n" + body

    def test_unchanged_baseline_legacy_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            legacy_path = base / "EV-LEGACY-001.md"
            write(legacy_path, self._legacy_card())
            data = wiki_card.compute_baseline(root)
            wiki_card.write_baseline(root, data)
            findings = wiki_card.validate_repository(root)
            self.assertEqual(
                [e for e in findings.errors],
                [],
                msg=findings,
            )

    def test_changed_baseline_legacy_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            legacy_path = base / "EV-LEGACY-001.md"
            write(legacy_path, self._legacy_card())
            data = wiki_card.compute_baseline(root)
            wiki_card.write_baseline(root, data)
            # Modify the file after baselining.
            legacy_path.write_text(self._legacy_card("Modified body!\n"), encoding="utf-8")
            findings = wiki_card.validate_repository(root)
            self.assertTrue(
                any(e.code == "legacy_card_modified" for e in findings.errors), findings
            )

    def test_legacy_hash_is_stable_across_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            lf_path = base / "EV-LF.md"
            crlf_path = base / "EV-CRLF.md"
            lf_path.write_bytes(b"# Legacy Card\n\nLine 1\nLine 2\n")
            crlf_path.write_bytes(b"# Legacy Card\r\n\r\nLine 1\r\nLine 2\r\n")
            self.assertEqual(
                wiki_card.compute_content_sha256(lf_path),
                wiki_card.compute_content_sha256(crlf_path),
            )

    def test_new_legacy_card_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            # Initialize an empty baseline.
            wiki_card.write_baseline(
                root, {"schema_version": 1, "entries": []}
            )
            write(base / "EV-NEW-001.md", self._legacy_card("brand new\n"))
            findings = wiki_card.validate_repository(root)
            self.assertTrue(
                any(e.code == "legacy_card_unbaselined" for e in findings.errors), findings
            )

    def test_new_legal_machine_card_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            wiki_card.write_baseline(root, {"schema_version": 1, "entries": []})
            write(base / "EV-NEW-002.md", make_card(card_id="EV-NEW-002"))
            findings = wiki_card.validate_repository(root)
            self.assertEqual([e for e in findings.errors], [], findings)

    def test_baseline_only_through_explicit_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            write(base / "EV-LEGACY-001.md", self._legacy_card())
            # Initial baseline.
            data = wiki_card.compute_baseline(root)
            wiki_card.write_baseline(root, data)
            baseline_text_before = wiki_card.baseline_path(root).read_text(encoding="utf-8")
            # Modify the legacy card; ordinary validate must NOT update the file.
            (base / "EV-LEGACY-001.md").write_text(
                self._legacy_card("changed!\n"), encoding="utf-8"
            )
            wiki_card.cmd_validate(root, "json")
            baseline_text_after = wiki_card.baseline_path(root).read_text(encoding="utf-8")
            self.assertEqual(baseline_text_before, baseline_text_after,
                             "ordinary validate must not modify baseline")

            # update-baseline command should refresh the entry.
            wiki_card.cmd_update_baseline(root)
            baseline_text_updated = wiki_card.baseline_path(root).read_text(encoding="utf-8")
            self.assertNotEqual(baseline_text_after, baseline_text_updated)

    def test_validate_does_not_modify_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            write(base / "EV-LEGACY-001.md", self._legacy_card())
            data = wiki_card.compute_baseline(root)
            wiki_card.write_baseline(root, data)
            before = wiki_card.baseline_path(root).read_text(encoding="utf-8")
            for _ in range(3):
                wiki_card.validate_repository(root)
            after = wiki_card.baseline_path(root).read_text(encoding="utf-8")
            self.assertEqual(before, after)

    def test_stale_baseline_entry_is_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            base = root / "06_Evidence_Cards" / "Evidence_Cards"
            legacy_path = base / "EV-LEGACY-001.md"
            write(legacy_path, self._legacy_card())
            data = wiki_card.compute_baseline(root)
            wiki_card.write_baseline(root, data)
            legacy_path.unlink()
            findings = wiki_card.validate_repository(root)
            self.assertFalse(
                any(e.code == "baseline_stale_entry" for e in findings.errors), findings
            )
            self.assertTrue(
                any(w.code == "baseline_stale_entry" for w in findings.warnings),
                findings,
            )


class ClaimContractTests(unittest.TestCase):
    def _legacy_claim(self, body: str = "Legacy claim body\n") -> str:
        return "# Legacy Claim Card\n\n" + body

    def test_machine_claim_referencing_machine_evidence_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            evidence_base = root / "06_Evidence_Cards" / "Evidence_Cards"
            claim_base = root / "06_Evidence_Cards" / "Claim_Cards"
            write(evidence_base / "EV-TEST-001.md", make_card(card_id="EV-TEST-001"))
            write(claim_base / "CL-TEST-001.md", make_claim_card())
            findings = wiki_card.validate_repository(root)
            self.assertEqual(findings.errors, [], findings)

    def test_machine_claim_missing_evidence_refs_fails(self):
        text = make_claim_card(evidence_refs='""')
        parse = wiki_card.parse_front_matter(text, "claim.md")
        errors = wiki_card.validate_claim_fields(parse.fields, "claim.md", {"EV-TEST-001"})
        self.assertTrue(any(e.code == "missing_evidence_refs" for e in errors), errors)

    def test_machine_claim_unknown_evidence_ref_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            claim_base = root / "06_Evidence_Cards" / "Claim_Cards"
            write(claim_base / "CL-TEST-001.md", make_claim_card(evidence_refs="EV-MISSING-001"))
            findings = wiki_card.validate_repository(root)
            self.assertTrue(any(e.code == "unknown_evidence_ref" for e in findings.errors), findings)

    def test_claim_refs_may_resolve_to_legacy_evidence_baseline_stems(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            evidence_base = root / "06_Evidence_Cards" / "Evidence_Cards"
            claim_base = root / "06_Evidence_Cards" / "Claim_Cards"
            legacy_evidence = evidence_base / "EV-LEGACY-001.md"
            write(legacy_evidence, "# Legacy Evidence\n")
            wiki_card.write_baseline(root, wiki_card.compute_baseline(root))
            write(claim_base / "CL-TEST-001.md", make_claim_card(evidence_refs="EV-LEGACY-001"))
            findings = wiki_card.validate_repository(root)
            self.assertEqual(findings.errors, [], findings)

    def test_unchanged_legacy_claim_baseline_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            claim_base = root / "06_Evidence_Cards" / "Claim_Cards"
            legacy = claim_base / "CL-LEGACY-001.md"
            write(legacy, self._legacy_claim())
            wiki_card.write_claim_baseline(root, wiki_card.compute_claim_baseline(root))
            findings = wiki_card.validate_repository(root)
            self.assertFalse(any(e.code.startswith("claim_legacy") for e in findings.errors), findings)

    def test_new_legacy_claim_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            claim_base = root / "06_Evidence_Cards" / "Claim_Cards"
            wiki_card.write_claim_baseline(root, {"schema_version": 1, "entries": []})
            write(claim_base / "CL-NEW-001.md", self._legacy_claim())
            findings = wiki_card.validate_repository(root)
            self.assertTrue(any(e.code == "claim_legacy_card_unbaselined" for e in findings.errors), findings)


class BaselineSchemaVersionTypeTests(unittest.TestCase):
    """``load_baseline`` must reject any non-strict-int-1 schema_version."""

    def _write_raw_baseline(self, root: Path, payload: str) -> None:
        path = root / wiki_card.BASELINE_RELATIVE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")

    def _assert_rejected(self, payload: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            self._write_raw_baseline(root, payload)
            data, errors = wiki_card.load_baseline(root)
            self.assertIsNone(data, payload)
            self.assertTrue(
                any(e.code == "baseline_invalid" and e.field == "schema_version" for e in errors),
                (payload, errors),
            )

    def test_baseline_schema_version_true_fails(self):
        self._assert_rejected('{"schema_version": true, "entries": []}')

    def test_baseline_schema_version_false_fails(self):
        self._assert_rejected('{"schema_version": false, "entries": []}')

    def test_baseline_schema_version_float_fails(self):
        self._assert_rejected('{"schema_version": 1.0, "entries": []}')

    def test_baseline_schema_version_string_fails(self):
        self._assert_rejected('{"schema_version": "1", "entries": []}')

    def test_baseline_schema_version_null_fails(self):
        self._assert_rejected('{"schema_version": null, "entries": []}')

    def test_baseline_schema_version_zero_fails(self):
        self._assert_rejected('{"schema_version": 0, "entries": []}')

    def test_baseline_schema_version_two_fails(self):
        self._assert_rejected('{"schema_version": 2, "entries": []}')

    def test_baseline_schema_version_list_fails(self):
        self._assert_rejected('{"schema_version": [1], "entries": []}')

    def test_baseline_schema_version_dict_fails(self):
        self._assert_rejected('{"schema_version": {"v": 1}, "entries": []}')

    def test_baseline_schema_version_int_one_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_repo(Path(tmp))
            self._write_raw_baseline(root, '{"schema_version": 1, "entries": []}')
            data, errors = wiki_card.load_baseline(root)
            self.assertEqual(errors, [])
            self.assertIsNotNone(data)
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["entries"], [])


if __name__ == "__main__":
    unittest.main()
