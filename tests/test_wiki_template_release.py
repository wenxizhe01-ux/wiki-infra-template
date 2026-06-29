"""Unit tests for tools.wiki_template_release.

Covers:
- CLI parsing (required flags, defaults, choices).
- Refusal modes: license != MIT; version not in schema enum; dest inside repo;
  dest non-empty; audit errors.
- Receipt schema validation (released form).
- Default receipt-out path derived from version + created_at_utc.
- --dry-run: writes receipt but does not copy files or git init.
- LICENSE content includes "MIT License", year, and holder string.
- End-to-end happy path against an isolated tmp source repo.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))  # so wiki_template_release can import wiki_public_profile

from tools import wiki_template_release  # noqa: E402


# ---------------------------------------------------------------------------
# Tmp source-repo fixture


def _build_fixture_repo(workdir: Path) -> Path:
    """Construct a minimal source repo whose public profile resolves cleanly.

    Mirrors the real repo's allowlist surface just enough to satisfy
    wiki_public_profile.build_report (which calls `git ls-files`):

        05_Index/public_template_profile.json     (profile)
        schemas/template_maintenance_receipt.schema.json (real schema, copied)
        template/README.md                         (one allowed text file)
        tools/wiki_public_profile.py               (real, copied)
        tools/wiki_template_release.py             (real, copied)
        tests/schema_contract.py                   (real, copied — needed for validation)

    Then `git init` and stage everything so `git ls-files` reports them.
    """
    repo = workdir / "src"
    repo.mkdir()

    # Copy the real receipt schema and contract helper so receipt validation
    # exercises the actual schema.
    (repo / "schemas").mkdir()
    shutil.copy2(
        ROOT / "schemas" / "template_maintenance_receipt.schema.json",
        repo / "schemas" / "template_maintenance_receipt.schema.json",
    )

    (repo / "tests").mkdir()
    shutil.copy2(ROOT / "tests" / "schema_contract.py", repo / "tests" / "schema_contract.py")

    (repo / "tools").mkdir()
    shutil.copy2(ROOT / "tools" / "wiki_public_profile.py", repo / "tools" / "wiki_public_profile.py")
    shutil.copy2(ROOT / "tools" / "wiki_template_release.py", repo / "tools" / "wiki_template_release.py")

    (repo / "template").mkdir()
    (repo / "template" / "README.md").write_text("# Public template\n", encoding="utf-8")

    (repo / "05_Index").mkdir()
    profile = {
        "schema_version": 1,
        "profile_id": "public-template-v1",
        "allow": [
            "schemas/**",
            "template/**",
            "tools/wiki_public_profile.py",
            "tools/wiki_template_release.py",
            "tests/schema_contract.py",
        ],
        "reject": [
            "01_Raw_Sources/**",
            "99_Audit_Logs/**",
        ],
        "private_tokens": [],
        "token_exemptions": [],
    }
    (repo / "05_Index" / "public_template_profile.json").write_text(
        json.dumps(profile, indent=2) + "\n", encoding="utf-8"
    )

    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "fixture",
            "GIT_AUTHOR_EMAIL": "f@local",
            "GIT_COMMITTER_NAME": "fixture",
            "GIT_COMMITTER_EMAIL": "f@local",
        }
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(
        ["git", "commit", "-m", "fixture"], cwd=repo, check=True, capture_output=True, env=env
    )
    return repo


def _run(argv: list[str]) -> tuple[int, dict | None, str]:
    """Invoke main(argv), capturing stdout. Returns (code, json_payload, raw)."""
    buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(err_buf):
        try:
            code = wiki_template_release.main(argv)
        except SystemExit as exc:
            code = int(exc.code) if exc.code is not None else 0
    raw = buf.getvalue()
    payload: dict | None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    return code, payload, raw


# ---------------------------------------------------------------------------
# CLI parsing


class CliParsingTests(unittest.TestCase):
    def test_parser_requires_version_and_dest(self) -> None:
        parser = wiki_template_release.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])  # nothing provided

    def test_parser_defaults_match_documented_v0_1_release(self) -> None:
        parser = wiki_template_release.build_parser()
        args = parser.parse_args(["--version", "v0.1", "--dest", "/tmp/x"])
        self.assertEqual(args.license, "MIT")
        self.assertEqual(args.copyright_holder, "wenxizhe01-ux")
        self.assertEqual(args.copyright_year, 2026)
        self.assertEqual(args.format, "text")
        self.assertFalse(args.dry_run)

    def test_parser_rejects_unsupported_license_via_choices(self) -> None:
        parser = wiki_template_release.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--version", "v0.1", "--dest", "/tmp/x", "--license", "Apache-2.0"])


# ---------------------------------------------------------------------------
# Refusal modes (no actual export performed)


class RefusalModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self._tmp.name)
        self.repo = _build_fixture_repo(self.workdir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_refuses_version_not_in_schema_enum(self) -> None:
        dest = self.workdir / "out"
        code, payload, _ = _run(
            [
                "--root",
                str(self.repo),
                "--version",
                "v9.9",
                "--dest",
                str(dest),
                "--format",
                "json",
                "--dry-run",
            ]
        )
        self.assertEqual(code, 1)
        self.assertIsNotNone(payload)
        codes = {e["code"] for e in payload["errors"]}
        self.assertIn("wiki_template_release_version_unknown", codes)
        self.assertFalse(dest.exists(), "dest must not be created on version refusal")

    def test_refuses_dest_inside_source_repo(self) -> None:
        dest = self.repo / "out"  # inside repo
        code, payload, _ = _run(
            [
                "--root",
                str(self.repo),
                "--version",
                "v0.1",
                "--dest",
                str(dest),
                "--format",
                "json",
                "--dry-run",  # still refuses
            ]
        )
        # Dry-run path: dest is still validated; refusal expected.
        # If you change behavior so --dry-run skips dest validation, update this test.
        self.assertEqual(code, 1)
        codes = {e["code"] for e in (payload or {}).get("errors", [])}
        self.assertIn("public_profile_dest_inside_root", codes)

    def test_refuses_dest_non_empty(self) -> None:
        dest = self.workdir / "out"
        dest.mkdir()
        (dest / "stale.txt").write_text("x", encoding="utf-8")
        code, payload, _ = _run(
            [
                "--root",
                str(self.repo),
                "--version",
                "v0.1",
                "--dest",
                str(dest),
                "--format",
                "json",
            ]
        )
        self.assertEqual(code, 1)
        codes = {e["code"] for e in (payload or {}).get("errors", [])}
        self.assertIn("public_profile_dest_not_empty", codes)

    def test_refuses_when_audit_reports_errors(self) -> None:
        # Inject a private token into an allowlisted file to force errors.
        offender = self.repo / "template" / "README.md"
        offender.write_text("# Public template — contains MoTe2 secret\n", encoding="utf-8")
        # Update profile to declare 'MoTe2' as private token so audit flags it.
        profile_path = self.repo / "05_Index" / "public_template_profile.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        profile["private_tokens"] = ["MoTe2"]
        profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.update({"GIT_AUTHOR_NAME": "f", "GIT_AUTHOR_EMAIL": "f@l", "GIT_COMMITTER_NAME": "f", "GIT_COMMITTER_EMAIL": "f@l"})
        subprocess.run(["git", "add", "-A"], cwd=self.repo, check=True, capture_output=True, env=env)
        subprocess.run(["git", "commit", "-m", "poison"], cwd=self.repo, check=True, capture_output=True, env=env)

        dest = self.workdir / "out"
        code, payload, _ = _run(
            [
                "--root",
                str(self.repo),
                "--version",
                "v0.1",
                "--dest",
                str(dest),
                "--format",
                "json",
            ]
        )
        self.assertEqual(code, 1)
        self.assertEqual(payload["summary"]["stage"], "audit")
        self.assertGreaterEqual(payload["summary"]["errors"], 1)
        self.assertFalse(dest.exists())


# ---------------------------------------------------------------------------
# Receipt validation


class ReceiptValidationTests(unittest.TestCase):
    def test_compose_receipt_validates_against_real_schema(self) -> None:
        # Use the real in-tree schema (not the fixture's), so this test catches
        # any drift between the tool and the real schema.
        receipt = wiki_template_release._compose_receipt(
            version="v0.1",
            receipt_id="template-maintenance-receipt-released-test",
            created_at_utc="2026-06-28T00:00:00Z",
            description="Test receipt.",
            source_commit_sha="deadbeef",
            prepared_by="test",
            reviewer_role="governance",
            sync_receipt_summary="Test sync receipt.",
        )
        errors = wiki_template_release._validate_receipt(ROOT, receipt)
        self.assertEqual(errors, [], f"receipt failed validation: {errors}")
        self.assertEqual(receipt["status"], "released")
        self.assertEqual(receipt["template_version"], "v0.1")
        self.assertEqual(len(receipt["sync_receipts"]), 1)
        self.assertEqual(receipt["sync_receipts"][0]["status"], "released")

    def test_compose_receipt_without_source_sha_omits_audit_notes(self) -> None:
        receipt = wiki_template_release._compose_receipt(
            version="v0.1",
            receipt_id="r",
            created_at_utc="2026-06-28T00:00:00Z",
            description="d",
            source_commit_sha=None,
            prepared_by="p",
            reviewer_role="governance",
            sync_receipt_summary="s",
        )
        self.assertNotIn("notes", receipt["audit"])


# ---------------------------------------------------------------------------
# License materialization


class LicenseRenderingTests(unittest.TestCase):
    def test_render_license_substitutes_year_and_holder(self) -> None:
        text = wiki_template_release._render_license(
            wiki_template_release.MIT_LICENSE_TEMPLATE, 2026, "Alice Example"
        )
        self.assertIn("MIT License", text)
        self.assertIn("Copyright (c) 2026 Alice Example", text)
        self.assertIn("THE SOFTWARE IS PROVIDED", text)


# ---------------------------------------------------------------------------
# Dry-run semantics


class DryRunSemanticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self._tmp.name)
        self.repo = _build_fixture_repo(self.workdir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_writes_receipt_but_does_not_copy_or_git_init(self) -> None:
        dest = self.workdir / "out"
        receipt_out = self.workdir / "receipt.json"
        code, payload, _ = _run(
            [
                "--root",
                str(self.repo),
                "--version",
                "v0.1",
                "--dest",
                str(dest),
                "--receipt-out",
                str(receipt_out),
                "--format",
                "json",
                "--dry-run",
            ]
        )
        self.assertEqual(code, 0, payload)
        self.assertTrue(receipt_out.exists(), "receipt must be written even in dry-run")
        self.assertFalse(dest.exists(), "dest must not be created in dry-run")
        receipt = json.loads(receipt_out.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "released")
        self.assertEqual(receipt["template_version"], "v0.1")
        self.assertEqual(payload["summary"]["stage"], "dry_run_completed")


# ---------------------------------------------------------------------------
# Default receipt path


class DefaultReceiptPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self._tmp.name)
        self.repo = _build_fixture_repo(self.workdir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_default_receipt_path_uses_date_and_version_slug(self) -> None:
        dest = self.workdir / "out"
        code, payload, _ = _run(
            [
                "--root",
                str(self.repo),
                "--version",
                "v0.1",
                "--dest",
                str(dest),
                "--created-at-utc",
                "2026-06-28T00:00:00Z",
                "--format",
                "json",
                "--dry-run",
            ]
        )
        self.assertEqual(code, 0, payload)
        expected = (
            self.repo / "05_Index" / "sync_receipts" / "2026-06-28_v0_1_export.json"
        )
        self.assertEqual(Path(payload["summary"]["receipt_path"]), expected)
        self.assertTrue(expected.exists())


# ---------------------------------------------------------------------------
# End-to-end happy path


class EndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self._tmp.name)
        self.repo = _build_fixture_repo(self.workdir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_full_release_copies_files_writes_license_and_inits_dest_git(self) -> None:
        dest = self.workdir / "out"
        receipt_out = self.workdir / "release-receipt.json"
        code, payload, raw = _run(
            [
                "--root",
                str(self.repo),
                "--version",
                "v0.1",
                "--dest",
                str(dest),
                "--receipt-out",
                str(receipt_out),
                "--copyright-holder",
                "Alice Example",
                "--copyright-year",
                "2026",
                "--format",
                "json",
            ]
        )
        self.assertEqual(code, 0, raw)

        # 1. Allowlisted files copied.
        self.assertTrue((dest / "template" / "README.md").is_file())
        self.assertTrue((dest / "tools" / "wiki_public_profile.py").is_file())
        self.assertTrue((dest / "schemas" / "template_maintenance_receipt.schema.json").is_file())

        # 2. LICENSE materialized with substitutions.
        license_path = dest / "LICENSE"
        self.assertTrue(license_path.is_file())
        license_text = license_path.read_text(encoding="utf-8")
        self.assertIn("MIT License", license_text)
        self.assertIn("Copyright (c) 2026 Alice Example", license_text)

        # 3. Receipt validates against schema and is the released form.
        receipt = json.loads(receipt_out.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "released")
        self.assertEqual(receipt["template_version"], "v0.1")

        # 4. Dest is a git repo with a single commit on main.
        head_sha = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        self.assertEqual(head_sha.returncode, 0)
        self.assertTrue(head_sha.stdout.strip())

        log_count = subprocess.run(
            ["git", "-C", str(dest), "rev-list", "--count", "HEAD"], capture_output=True, text=True
        )
        self.assertEqual(log_count.stdout.strip(), "1")

        # 5. Stdout payload exposes dest_commit_sha and instructions block.
        self.assertEqual(payload["summary"]["stage"], "release_prepared")
        self.assertTrue(payload["summary"].get("dest_commit_sha"))
        self.assertTrue(any("git tag -a v0.1" in line for line in payload["instructions"]))

        # 6. No private leakage in dest: receipt is only in source repo.
        self.assertFalse((dest / "05_Index").exists())


if __name__ == "__main__":
    unittest.main()
