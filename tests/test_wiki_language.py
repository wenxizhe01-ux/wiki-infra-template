"""Tests for Scientific Language Safety validation."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "tools" / "wiki_language.py"

sys.path.insert(0, str(REPO_ROOT))
from tools import wiki_language  # noqa: E402


def _write_support_files(root: Path) -> None:
    (root / "06_Evidence_Cards" / "Evidence_Cards").mkdir(parents=True)
    (root / "06_Evidence_Cards" / "Evidence_Cards" / "EV-LANG-001.md").write_text(
        "---\ncard_id: EV-LANG-001\n---\n", encoding="utf-8"
    )


def _statement(statement_id: str, category: str, text: str) -> dict:
    return {
        "statement_id": statement_id,
        "text": text,
        "category": category,
        "evidence_refs": ["EV-LANG-001"],
        "support_level": "direct",
        "confidence": "high",
        "writing_safety": "paper_safe",
        "required_hedges": [],
        "prohibited_strengthening": ["proves", "definitively"],
        "human_confirmation_required": False,
    }


def _valid_assessment() -> dict:
    assessment = {
        "schema_version": 1,
        "assessment_id": "LANG-001",
        "created_at_utc": "2026-06-20T14:40:00Z",
        "reviewer": "chatgpt",
        "rubric_version": "scientific-language-safety-v1",
        "target": {
            "artifact_type": "claim",
            "artifact_path": "06_Evidence_Cards/Evidence_Cards/EV-LANG-001.md",
            "summary": "Language safety assessment fixture.",
        },
        "statements": [
            _statement(
                "S-OBS-001",
                "observation_fact",
                "The synthetic spectrum reports a peak near 235 cm^-1.",
            ),
            _statement(
                "S-ANALYSIS-001",
                "analysis_result",
                "The fitted peak width is larger after treatment.",
            ),
            {
                **_statement(
                    "S-INTERP-001",
                    "possible_interpretation",
                    "This change may be consistent with increased disorder.",
                ),
                "support_level": "indirect",
                "confidence": "moderate",
                "writing_safety": "wiki_candidate",
                "required_hedges": ["may", "consistent with"],
            },
            {
                **_statement(
                    "S-WEAK-001",
                    "weak_conclusion",
                    "The data support a cautious disorder-related interpretation.",
                ),
                "confidence": "moderate",
                "writing_safety": "wiki_candidate",
                "required_hedges": ["cautious"],
            },
            _statement(
                "S-STRONG-001",
                "strong_conclusion",
                "The source directly supports the reported measurement condition.",
            ),
            _statement(
                "S-PAPER-001",
                "paper_safe_statement",
                "The measurement condition was reported in the source.",
            ),
            {
                **_statement(
                    "S-HUMAN-001",
                    "needs_human_confirmation",
                    "The phase assignment requires human confirmation.",
                ),
                "support_level": "insufficient",
                "confidence": "low",
                "writing_safety": "requires_human_confirmation",
                "required_hedges": ["requires confirmation"],
                "human_confirmation_required": True,
            },
        ],
        "audit": {
            "source_files_read": [
                "06_Evidence_Cards/Evidence_Cards/EV-LANG-001.md"
            ],
            "assessment_sha256": None,
        },
    }
    assessment["audit"]["assessment_sha256"] = wiki_language.assessment_digest(assessment)
    return assessment


class ScientificLanguageValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        _write_support_files(self.root)

    def test_valid_assessment_passes(self) -> None:
        result = wiki_language.validate_assessment_data(_valid_assessment(), root=self.root)
        self.assertEqual(result.errors, [])

    def test_all_required_categories_present(self) -> None:
        result = wiki_language.validate_assessment_data(_valid_assessment(), root=self.root)
        categories = {entry.category for entry in wiki_language.extract_statement_summaries(_valid_assessment())}

        self.assertEqual(result.errors, [])
        self.assertTrue(wiki_language.REQUIRED_CATEGORIES.issubset(categories))

    def test_strong_conclusion_with_indirect_support_is_not_paper_safe(self) -> None:
        assessment = _valid_assessment()
        assessment["statements"][4]["support_level"] = "indirect"
        assessment["audit"]["assessment_sha256"] = wiki_language.assessment_digest(assessment)

        result = wiki_language.validate_assessment_data(assessment, root=self.root)

        self.assertIn(
            "language_strong_conclusion_not_direct",
            [finding.code for finding in result.errors],
        )

    def test_human_confirmation_cannot_be_paper_safe(self) -> None:
        assessment = _valid_assessment()
        assessment["statements"][6]["writing_safety"] = "paper_safe"
        assessment["audit"]["assessment_sha256"] = wiki_language.assessment_digest(assessment)

        result = wiki_language.validate_assessment_data(assessment, root=self.root)

        self.assertIn(
            "language_human_confirmation_paper_safe",
            [finding.code for finding in result.errors],
        )

    def test_possible_interpretation_requires_hedge(self) -> None:
        assessment = _valid_assessment()
        assessment["statements"][2]["required_hedges"] = []
        assessment["audit"]["assessment_sha256"] = wiki_language.assessment_digest(assessment)

        result = wiki_language.validate_assessment_data(assessment, root=self.root)

        self.assertIn(
            "language_interpretation_missing_hedge",
            [finding.code for finding in result.errors],
        )

    def test_overconfident_phrase_rejected_for_candidate_language(self) -> None:
        assessment = _valid_assessment()
        assessment["statements"][3]["text"] = "The synthetic data definitively proves the mechanism."
        assessment["audit"]["assessment_sha256"] = wiki_language.assessment_digest(assessment)

        result = wiki_language.validate_assessment_data(assessment, root=self.root)

        self.assertIn(
            "language_overconfident_phrase",
            [finding.code for finding in result.errors],
        )

    def test_digest_mismatch_fails(self) -> None:
        assessment = _valid_assessment()
        assessment["statements"][0]["text"] = "mutated"

        result = wiki_language.validate_assessment_data(assessment, root=self.root)

        self.assertIn(
            "language_digest_mismatch",
            [finding.code for finding in result.errors],
        )

    def test_cli_validate_json_output(self) -> None:
        assessment_path = self.root / "language.json"
        assessment_path.write_text(
            json.dumps(_valid_assessment(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "validate",
                str(assessment_path),
                "--root",
                str(self.root),
                "--format",
                "json",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["errors"], [])
        self.assertRegex(payload["assessment_digest"], r"^[0-9a-f]{64}$")


class ScientificLanguageDigestTests(unittest.TestCase):
    def test_digest_ignores_stored_assessment_sha256_field(self) -> None:
        assessment = _valid_assessment()
        digest = wiki_language.assessment_digest(assessment)
        altered = copy.deepcopy(assessment)
        altered["audit"]["assessment_sha256"] = "0" * 64

        self.assertEqual(wiki_language.assessment_digest(altered), digest)


if __name__ == "__main__":
    unittest.main()
