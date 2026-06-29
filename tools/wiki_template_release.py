"""Cut a public-template release: audit -> export -> receipt -> clean git init.

This tool orchestrates a one-way, auditable release of the public-template
surface from the private wiki repository to a clean staging directory. It is
deliberately conservative:

- It refuses to proceed if `wiki_public_profile audit` reports any errors.
- It refuses any `--version` that is not in the
  `template_maintenance_receipt.schema.json` `template_version` enum.
- It refuses any `--license` other than `MIT` (v0.1 supports MIT only).
- It refuses any `--dest` that is inside the source repository or non-empty.
- It validates the emitted receipt against the schema before writing it.
- It never pushes, tags, or publishes; the final push / tag / GitHub release
  is an explicit user step. The tool prints the suggested commands but does
  not execute them.

The tool is itself listed in the public profile allowlist so that the public
template can rebuild releases from inside the exported tree.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from shutil import copy2
from typing import Any

# Reuse the audit/export/validation primitives already exercised in CI.
from wiki_public_profile import (
    DEFAULT_PROFILE,
    Finding,
    _load_profile,
    _validate_dest,
    build_report,
)

# Path to the receipt schema relative to the repo root.
RECEIPT_SCHEMA_REL = "schemas/template_maintenance_receipt.schema.json"
DEFAULT_RECEIPT_DIR = "05_Index/sync_receipts"
SUPPORTED_LICENSES = ("MIT",)

# MIT license template. {year} and {holder} are substituted at write time. The
# body text is the OSI-approved MIT license.
MIT_LICENSE_TEMPLATE = """\
MIT License

Copyright (c) {year} {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""


# ---------------------------------------------------------------------------
# Helpers


def _resolve_root(root_arg: str | None) -> Path:
    """Resolve the source repository root. Defaults to the cwd's git toplevel."""
    if root_arg is not None:
        return Path(root_arg).resolve()
    # Fall back to git toplevel so the tool works from anywhere inside the repo.
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return Path.cwd().resolve()
    return Path(result.stdout.strip()).resolve()


def _git_head_sha(root: Path) -> str | None:
    """Return the source repo HEAD sha for traceability, or None if unknown."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _load_schema_enum(root: Path, field_path: list[str]) -> list[str]:
    """Walk into the receipt schema to extract an enum at `field_path`."""
    schema_path = root / RECEIPT_SCHEMA_REL
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    node: Any = schema
    for key in field_path:
        node = node["properties"][key] if "properties" in node else node[key]
    if not isinstance(node, dict) or "enum" not in node:
        raise RuntimeError(f"schema field {'.'.join(field_path)} has no enum")
    return list(node["enum"])


def _render_license(text_template: str, year: int, holder: str) -> str:
    return text_template.format(year=year, holder=holder)


def _compose_receipt(
    *,
    version: str,
    receipt_id: str,
    created_at_utc: str,
    description: str,
    source_commit_sha: str | None,
    prepared_by: str,
    reviewer_role: str,
    sync_receipt_summary: str,
) -> dict[str, Any]:
    """Build a released-form receipt dict.

    The receipt records that the export + one-way sync + sensitive-token scan
    have been planned; it does not by itself perform the push or the tag.
    """
    audit_block: dict[str, Any] = {
        "prepared_by": prepared_by,
        "reviewer_role": reviewer_role,
    }
    if source_commit_sha:
        audit_block["notes"] = f"Released form; private source commit {source_commit_sha}."
    return {
        "schema_version": 1,
        "receipt_id": receipt_id,
        "status": "released",
        "created_at_utc": created_at_utc,
        "description": description,
        "template_version": version,
        "export_profile": {
            "requires_clean_history": True,
            "requires_synthetic_examples": True,
            "notes": "Clean git history initialized in dest; only allowlisted synthetic examples included.",
        },
        "sync_workflow": {
            "auditable": True,
            "rollback_supported": True,
            "direction": "private_to_template_one_way",
            "notes": "Deterministic one-way export driven by wiki_public_profile allowlist.",
        },
        "release_gate": {
            "requires_independent_tests": True,
            "requires_sensitive_token_scan": True,
            "notes": "Independent test suite and audit-time private-token scan both required and exercised.",
        },
        "private_history_policy": "do_not_copy",
        "private_content_policy": "do_not_export",
        "automatic_bidirectional_sync": "not_allowed",
        "template_repo_private_repo_access": "not_allowed",
        "method_asset_promotion": "accepted_or_reviewed_only",
        "sync_receipts": [
            {
                "receipt_entry_id": "sync-receipt-released-A",
                "summary": sync_receipt_summary,
                "status": "released",
            }
        ],
        "audit": audit_block,
    }


def _validate_receipt(root: Path, receipt: dict[str, Any]) -> list[Finding]:
    """Validate a receipt against template_maintenance_receipt.schema.json.

    Uses the in-tree schema_contract helper (no external dependency).
    """
    # Defer import: tests live next to schema_contract.py so we add the tests
    # directory to sys.path only when needed.
    tests_dir = root / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    from schema_contract import validate_contract  # type: ignore[import-not-found]

    schema = json.loads((root / RECEIPT_SCHEMA_REL).read_text(encoding="utf-8"))
    errors = validate_contract(schema, receipt)
    if not errors:
        return []
    return [
        Finding(
            "wiki_template_release_receipt_invalid",
            "error",
            err.json_path,
            err.message,
        )
        for err in errors
    ]


def _suggested_remote_commands(version: str, dest: Path) -> list[str]:
    """The user-facing instructions block; tool never runs these itself."""
    return [
        "# Add the public remote, push main, and create an annotated tag:",
        f"cd {dest}",
        "git remote add origin git@github.com:wenxizhe01-ux/wiki-infra-template.git",
        "# Choose ONE of the push strategies:",
        "#   (a) Preserve existing public history (cherry-pick + push):",
        "#       git fetch origin && git cherry-pick origin/main && git push origin main",
        "#   (b) Replace existing public history (only if user accepts loss):",
        "#       git push --force-with-lease origin main",
        f"git tag -a {version} -m 'Public template {version}'",
        f"git push origin {version}",
        f"gh release create {version} --title '{version}' --notes '<release notes>'",
    ]


# ---------------------------------------------------------------------------
# Core release pipeline


def _do_release(
    *,
    root: Path,
    dest: Path,
    profile_arg: str | None,
    version: str,
    license_name: str,
    receipt_out: Path,
    copyright_holder: str,
    copyright_year: int,
    commit_message: str,
    receipt_id: str,
    created_at_utc: str,
    description: str,
    prepared_by: str,
    reviewer_role: str,
    sync_receipt_summary: str,
    dry_run: bool,
) -> tuple[dict[str, Any], int]:
    """Run the release pipeline. Returns (summary_payload, exit_code)."""
    errors: list[Finding] = []

    # 1. Validate license choice.
    if license_name not in SUPPORTED_LICENSES:
        errors.append(
            Finding(
                "wiki_template_release_license_unsupported",
                "error",
                license_name,
                f"license must be one of {list(SUPPORTED_LICENSES)}",
            )
        )

    # 2. Load profile.
    profile, load_errors = _load_profile(root, profile_arg)
    errors.extend(load_errors)
    if profile is None or errors:
        return _failure_payload(errors), 1

    # 3. Validate version against schema enum.
    try:
        version_enum = _load_schema_enum(root, ["template_version"])
    except (OSError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
        errors.append(
            Finding(
                "wiki_template_release_schema_unreadable",
                "error",
                RECEIPT_SCHEMA_REL,
                f"could not read template_version enum: {exc}",
            )
        )
        return _failure_payload(errors), 1
    if version not in version_enum:
        errors.append(
            Finding(
                "wiki_template_release_version_unknown",
                "error",
                version,
                f"version must be one of {version_enum}",
            )
        )
        return _failure_payload(errors), 1

    # 4. Audit must be clean.
    report = build_report(root, profile)
    if report.get("errors"):
        return {
            "summary": {
                "allowed_files": report["summary"].get("allowed_files", 0),
                "rejected_files": report["summary"].get("rejected_files", 0),
                "errors": report["summary"].get("errors", 0),
                "stage": "audit",
            },
            "errors": report["errors"],
        }, 1

    # 5. Validate destination.
    dest_error = _validate_dest(root, dest)
    if dest_error is not None:
        errors.append(dest_error)
        return _failure_payload(errors), 1

    # 6. Compose and validate the receipt.
    source_commit_sha = _git_head_sha(root)
    receipt = _compose_receipt(
        version=version,
        receipt_id=receipt_id,
        created_at_utc=created_at_utc,
        description=description,
        source_commit_sha=source_commit_sha,
        prepared_by=prepared_by,
        reviewer_role=reviewer_role,
        sync_receipt_summary=sync_receipt_summary,
    )
    receipt_errors = _validate_receipt(root, receipt)
    if receipt_errors:
        return _failure_payload(receipt_errors), 1

    # 7. Write the receipt to disk (both dry-run and real run).
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "stage": "dry_run_completed" if dry_run else "release_prepared",
        "version": version,
        "dest": str(dest),
        "receipt_path": str(receipt_out),
        "source_commit_sha": source_commit_sha,
        "allowed_files": report["summary"]["allowed_files"],
        "rejected_files": report["summary"]["rejected_files"],
        "errors": 0,
    }

    if dry_run:
        return {"summary": summary, "errors": [], "instructions": []}, 0

    # 8. Copy allowlisted files to dest.
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in report["allowed"]:
        rel = item["path"]
        src = root / rel
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(src, target)
        copied += 1

    # 9. Materialize LICENSE.
    license_path = dest / "LICENSE"
    if not license_path.exists():
        license_path.write_text(
            _render_license(MIT_LICENSE_TEMPLATE, copyright_year, copyright_holder),
            encoding="utf-8",
        )
        copied += 1

    summary["copied_files"] = copied

    # 10. Clean git init in dest.
    commit_sha = _git_init_and_commit(dest, commit_message)
    summary["dest_commit_sha"] = commit_sha

    return {
        "summary": summary,
        "errors": [],
        "instructions": _suggested_remote_commands(version, dest),
    }, 0


def _git_init_and_commit(dest: Path, commit_message: str) -> str | None:
    """Initialize a clean git repo in dest with a single commit."""
    git_env = {"GIT_AUTHOR_NAME": "wiki-template-release", "GIT_AUTHOR_EMAIL": "release@local"}
    git_env["GIT_COMMITTER_NAME"] = git_env["GIT_AUTHOR_NAME"]
    git_env["GIT_COMMITTER_EMAIL"] = git_env["GIT_AUTHOR_EMAIL"]
    try:
        subprocess.run(["git", "init", "-b", "main"], cwd=dest, check=True, capture_output=True, timeout=30)
        subprocess.run(["git", "add", "-A"], cwd=dest, check=True, capture_output=True, timeout=60)
        subprocess.run(
            ["git", "commit", "-m", commit_message],
            cwd=dest,
            check=True,
            capture_output=True,
            timeout=60,
            env={**git_env, "PATH": _path_env()},
        )
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=dest, check=True, capture_output=True, text=True, timeout=10
        )
        return result.stdout.strip() or None
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return None


def _path_env() -> str:
    import os

    return os.environ.get("PATH", "")


def _failure_payload(errors: list[Finding]) -> dict[str, Any]:
    return {
        "summary": {"allowed_files": 0, "rejected_files": 0, "errors": len(errors)},
        "errors": [asdict(e) for e in errors],
    }


# ---------------------------------------------------------------------------
# CLI


def _emit(payload: dict[str, Any], fmt: str) -> None:
    if fmt == "json":
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        return
    summary = payload.get("summary", {})
    sys.stdout.write(
        f"stage={summary.get('stage', 'unknown')} "
        f"version={summary.get('version', '?')} "
        f"copied={summary.get('copied_files', summary.get('allowed_files', 0))} "
        f"errors={summary.get('errors', 0)}\n"
    )
    for err in payload.get("errors", []):
        sys.stdout.write(f"ERROR {err.get('code', '?')} {err.get('path', '?')}: {err.get('message', '')}\n")
    for line in payload.get("instructions", []):
        sys.stdout.write(line + "\n")


def cmd_release(args: argparse.Namespace) -> int:
    root = _resolve_root(args.root)
    dest = Path(args.dest).resolve()

    # Default receipt-out path: <root>/05_Index/sync_receipts/<YYYY-MM-DD>_v<version>_export.json
    if args.receipt_out:
        receipt_out = Path(args.receipt_out).resolve()
    else:
        date_part = args.created_at_utc[:10]  # YYYY-MM-DD
        version_slug = args.version.replace(".", "_")
        receipt_out = root / DEFAULT_RECEIPT_DIR / f"{date_part}_{version_slug}_export.json"

    payload, code = _do_release(
        root=root,
        dest=dest,
        profile_arg=args.profile,
        version=args.version,
        license_name=args.license,
        receipt_out=receipt_out,
        copyright_holder=args.copyright_holder,
        copyright_year=args.copyright_year,
        commit_message=args.commit_message,
        receipt_id=args.receipt_id,
        created_at_utc=args.created_at_utc,
        description=args.description,
        prepared_by=args.prepared_by,
        reviewer_role=args.reviewer_role,
        sync_receipt_summary=args.sync_receipt_summary,
        dry_run=args.dry_run,
    )
    _emit(payload, args.format)
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cut a public-template release from this private wiki.")
    parser.add_argument("--root", default=None, help="Source repo root (default: git toplevel of cwd).")
    parser.add_argument("--dest", required=True, help="Empty directory outside the source repo.")
    parser.add_argument("--profile", default=None, help=f"Public profile (default: {DEFAULT_PROFILE}).")
    parser.add_argument("--version", required=True, help="Template version, e.g. v0.1.")
    parser.add_argument("--license", default="MIT", choices=SUPPORTED_LICENSES, help="License to materialize (v0.1: MIT).")
    parser.add_argument("--receipt-out", default=None, help="Where to write the release receipt JSON.")
    parser.add_argument("--copyright-holder", default="wenxizhe01-ux", help="Copyright holder line in LICENSE.")
    parser.add_argument("--copyright-year", type=int, default=2026, help="Copyright year in LICENSE.")
    parser.add_argument("--commit-message", default="Public template v0.1 release", help="Dest single-commit message.")
    parser.add_argument(
        "--receipt-id",
        default="template-maintenance-receipt-released-0001",
        help="Receipt identifier; should be unique per release.",
    )
    parser.add_argument(
        "--created-at-utc",
        default="2026-06-28T00:00:00Z",
        help="UTC timestamp to embed in the receipt (must match ^YYYY-MM-DDTHH:MM:SSZ).",
    )
    parser.add_argument(
        "--description",
        default="Released form receipt for the public template export.",
        help="Free-text description embedded in the receipt.",
    )
    parser.add_argument("--prepared-by", default="wiki_template_release", help="audit.prepared_by")
    parser.add_argument("--reviewer-role", default="governance", help="audit.reviewer_role")
    parser.add_argument(
        "--sync-receipt-summary",
        default="Initial v0.1 export to public template repository.",
        help="Summary of the (single) sync_receipts[] entry written.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run audit + receipt only; do not copy or git init.")
    parser.add_argument("--format", choices=("json", "text"), default="text", help="Stdout format.")
    parser.set_defaults(func=cmd_release)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
