"""Audit and export the public-template profile for this private wiki.

The audit is intentionally usable inside the private repository: rejected
private files are reported, not treated as errors. Errors mean that an
allowlisted public/template file contains private material, or that the
profile/export request is malformed.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copy2
from typing import Any


DEFAULT_PROFILE = "05_Index/public_template_profile.json"
TEXT_SUFFIXES = {
    ".css",
    ".html",
    ".js",
    ".json",
    ".jsonl",
    ".md",
    ".ps1",
    ".py",
    ".txt",
    ".yml",
    ".yaml",
}


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    path: str
    message: str


def _normalize(path: str) -> str:
    return path.replace("\\", "/").strip("/")


def _is_absolute_or_escape(path: str) -> bool:
    norm = _normalize(path)
    if not norm or norm.startswith("/"):
        return True
    if len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha():
        return True
    return ".." in norm.split("/")


def _matches(path: str, pattern: str) -> bool:
    path = _normalize(path)
    pattern = _normalize(pattern)
    if pattern.endswith("/**"):
        prefix = pattern[:-3].rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    return fnmatch.fnmatchcase(path, pattern)


def _load_profile(root: Path, profile_path: str | None) -> tuple[dict[str, Any] | None, list[Finding]]:
    rel = profile_path or DEFAULT_PROFILE
    path = root / rel
    findings: list[Finding] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, [Finding("public_profile_missing", "error", rel, "profile file is missing")]
    except json.JSONDecodeError as exc:
        return None, [
            Finding(
                "public_profile_invalid_json",
                "error",
                rel,
                f"profile JSON is invalid: {exc.msg} at line {exc.lineno}",
            )
        ]
    if not isinstance(data, dict):
        return None, [Finding("public_profile_not_object", "error", rel, "profile must be a JSON object")]

    required = {"schema_version", "profile_id", "allow", "reject", "private_tokens", "token_exemptions"}
    for key in sorted(required - set(data)):
        findings.append(Finding("public_profile_missing_key", "error", rel, f"missing key {key!r}"))
    for key in sorted(set(data) - required):
        findings.append(Finding("public_profile_unknown_key", "error", rel, f"unknown key {key!r}"))
    if findings:
        return None, findings
    if data.get("schema_version") != 1:
        findings.append(Finding("public_profile_bad_schema", "error", rel, "schema_version must be 1"))
    for field in ("allow", "reject", "private_tokens", "token_exemptions"):
        value = data.get(field)
        if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
            findings.append(
                Finding("public_profile_bad_field", "error", rel, f"{field} must be a list of non-empty strings")
            )
    for field in ("allow", "reject", "token_exemptions"):
        value = data.get(field)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and _is_absolute_or_escape(item):
                    findings.append(
                        Finding("public_profile_bad_path", "error", rel, f"{field} entry is not repo-relative: {item!r}")
                    )
    return (data if not findings else None), findings


def _list_tracked_files(root: Path) -> tuple[list[str] | None, Finding | None]:
    """Enumerate tracked files via ``git ls-files --cached``.

    Audit and export must fail closed when tracked-file enumeration cannot be
    trusted. A returned ``Finding`` is treated as a hard error by callers; the
    rglob fallback is intentionally gone so that a missing git, a non-worktree
    root, a timed-out call, or a non-zero ``git`` exit can never publish
    arbitrary local files under a broad allowlist glob.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached"],
            cwd=str(root),
            capture_output=True,
            timeout=20,
        )
    except FileNotFoundError:
        return None, Finding(
            "public_profile_git_files_unavailable",
            "error",
            str(root),
            "git executable not found; cannot enumerate tracked files for public audit/export",
        )
    except subprocess.TimeoutExpired:
        return None, Finding(
            "public_profile_git_files_unavailable",
            "error",
            str(root),
            "git ls-files timed out; cannot enumerate tracked files for public audit/export",
        )
    except OSError as exc:
        return None, Finding(
            "public_profile_git_files_unavailable",
            "error",
            str(root),
            f"git ls-files invocation failed: {exc}",
        )
    if result.returncode != 0:
        stderr_text = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        detail = stderr_text[-1] if stderr_text else f"exit code {result.returncode}"
        return None, Finding(
            "public_profile_git_files_unavailable",
            "error",
            str(root),
            f"git ls-files failed ({detail}); root may not be a git worktree",
        )
    out: list[str] = []
    for raw in result.stdout.split(b"\x00"):
        if raw:
            out.append(_normalize(raw.decode("utf-8", errors="replace")))
    return sorted(out), None


def _classify(path: str, profile: dict[str, Any]) -> tuple[str, str]:
    rejects: list[str] = profile["reject"]
    allows: list[str] = profile["allow"]
    for pattern in rejects:
        if _matches(path, pattern):
            return "rejected", f"matches reject pattern {pattern!r}"
    for pattern in allows:
        if _matches(path, pattern):
            return "allowed", f"matches allow pattern {pattern!r}"
    return "rejected", "not allowlisted for public template export"


def _symlink_escape_finding(root: Path, rel: str) -> Finding | None:
    """Fail closed when an allowlisted path is a symlink or escapes the root.

    A symlink anywhere along the relative path, or a target that resolves
    outside the source repository, could smuggle private content into a public
    export. Either condition is treated as a hard error rather than silently
    following the link.
    """
    root_real = root.resolve()
    current = root
    for part in Path(rel).parts:
        current = current / part
        if current.is_symlink():
            return Finding(
                "public_profile_symlink_path",
                "error",
                rel,
                "allowlisted path traverses a symlink, which is not allowed for public export",
            )
    target = (root / rel).resolve()
    try:
        target.relative_to(root_real)
    except ValueError:
        return Finding(
            "public_profile_path_escape",
            "error",
            rel,
            "allowlisted path resolves outside the source repository root",
        )
    return None


def _scan_allowed_file(root: Path, rel: str, profile: dict[str, Any]) -> list[Finding]:
    path = root / rel
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return []
    if any(_matches(rel, pattern) for pattern in profile["token_exemptions"]):
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return [Finding("public_profile_non_utf8_allowed", "error", rel, "allowlisted text file is not UTF-8")]
    except OSError as exc:
        return [Finding("public_profile_unreadable", "error", rel, f"could not read allowlisted file: {exc}")]
    findings: list[Finding] = []
    for token in profile["private_tokens"]:
        if token and token in text:
            findings.append(
                Finding(
                    "public_profile_private_token",
                    "error",
                    rel,
                    f"allowlisted file contains private token {token!r}",
                )
            )
    return findings


def build_report(root: Path, profile: dict[str, Any]) -> dict[str, Any]:
    allowed: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []
    errors: list[Finding] = []
    files, git_error = _list_tracked_files(root)
    if git_error is not None:
        return {
            "profile_id": profile["profile_id"],
            "summary": {"allowed_files": 0, "rejected_files": 0, "errors": 1},
            "allowed": [],
            "rejected": [],
            "errors": [asdict(git_error)],
        }
    for rel in files or []:
        status, reason = _classify(rel, profile)
        item = {"path": rel, "reason": reason}
        if status == "allowed":
            allowed.append(item)
            escape = _symlink_escape_finding(root, rel)
            if escape is not None:
                errors.append(escape)
            else:
                errors.extend(_scan_allowed_file(root, rel, profile))
        else:
            rejected.append(item)
    return {
        "profile_id": profile["profile_id"],
        "summary": {
            "allowed_files": len(allowed),
            "rejected_files": len(rejected),
            "errors": len(errors),
        },
        "allowed": allowed,
        "rejected": rejected,
        "errors": [asdict(error) for error in errors],
    }


def _emit(payload: dict[str, Any], fmt: str) -> None:
    if fmt == "json":
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        return
    for error in payload.get("errors", []):
        sys.stdout.write(f"ERROR {error['code']} {error['path']}: {error['message']}\n")
    summary = payload.get("summary", {})
    sys.stdout.write(
        f"allowed={summary.get('allowed_files', 0)} "
        f"rejected={summary.get('rejected_files', 0)} "
        f"errors={summary.get('errors', 0)}\n"
    )


def cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    profile, load_errors = _load_profile(root, args.profile)
    if profile is None:
        payload = {"summary": {"allowed_files": 0, "rejected_files": 0, "errors": len(load_errors)}, "errors": [asdict(e) for e in load_errors], "allowed": [], "rejected": []}
        _emit(payload, args.format)
        return 1
    payload = build_report(root, profile)
    _emit(payload, args.format)
    return 1 if payload["errors"] else 0


def _validate_dest(root: Path, dest: Path) -> Finding | None:
    root_real = root.resolve()
    dest_real = dest.resolve()
    try:
        dest_real.relative_to(root_real)
        return Finding(
            "public_profile_dest_inside_root",
            "error",
            str(dest),
            "export destination must be outside the source repository root",
        )
    except ValueError:
        pass
    if not dest.exists():
        return None
    if not dest.is_dir():
        return Finding(
            "public_profile_dest_not_directory",
            "error",
            str(dest),
            "export destination already exists and is not a directory",
        )
    try:
        next(dest.iterdir())
    except StopIteration:
        return None
    except OSError as exc:
        return Finding(
            "public_profile_dest_unreadable",
            "error",
            str(dest),
            f"could not inspect export destination: {exc}",
        )
    return Finding(
        "public_profile_dest_not_empty",
        "error",
        str(dest),
        "export destination already exists and is not empty",
    )


def cmd_export(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    dest = Path(args.dest).resolve()
    profile, load_errors = _load_profile(root, args.profile)
    errors = list(load_errors)
    dest_error = _validate_dest(root, dest)
    if dest_error is not None:
        errors.append(dest_error)
    if profile is None or errors:
        payload = {"summary": {"allowed_files": 0, "rejected_files": 0, "errors": len(errors)}, "errors": [asdict(e) for e in errors], "allowed": [], "rejected": []}
        _emit(payload, args.format)
        return 1

    report = build_report(root, profile)
    if report["errors"]:
        _emit(report, args.format)
        return 1

    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in report["allowed"]:
        rel = item["path"]
        src = root / rel
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(src, target)
        copied += 1
    report["summary"]["copied_files"] = copied
    _emit(report, args.format)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit/export the public template profile.")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="Audit allowlisted public-template files for leakage.")
    audit.add_argument("--root", default=".")
    audit.add_argument("--profile", default=None)
    audit.add_argument("--format", choices=("json", "text"), default="text")
    audit.set_defaults(func=cmd_audit)

    export = sub.add_parser("export", help="Export allowlisted files to a clean staging tree.")
    export.add_argument("--root", default=".")
    export.add_argument("--profile", default=None)
    export.add_argument("--dest", required=True)
    export.add_argument("--format", choices=("json", "text"), default="text")
    export.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
