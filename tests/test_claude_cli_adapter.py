"""Tests for the Claude CLI Adapter v1 (Phase B1).

Phase B1 acceptance gate: no subprocess launches a task model. These
tests therefore inject fakes for the runner and worktree-lister hooks
so the adapter's preflight and command-construction logic can be
exercised end-to-end without touching the real Claude CLI.

Each test pins one bullet of the §11 required-tests list:

* executable missing
* auth exit 1
* malformed auth JSON
* version capture
* manifest digest deterministic
* task packet digest deterministic
* UUID validation
* worktree identity validation
* allowed-path normalization
* caller override rejection
* exact command vector snapshot
* command vector contains no secret
* schema v1 compatibility behavior is explicit and tested
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.executor_adapters import (  # noqa: E402
    ADAPTER_PROTOCOL_VERSION,
    AdapterError,
    COMMAND_ARTIFACT_FILENAME,
    ClaudeCliAdapter,
    ClaudeCommandSpec,
    EVENTS_FILENAME,
    GIT_OBSERVATION_STATUSES,
    INTERRUPT_RESULT_SUBTYPES,
    INVOCATION_IDENTITY_FIELDS,
    PROCESS_ARTIFACT_FILENAME,
    PreflightRecord,
    ProcessOutcome,
    REQUIRED_RESULT_KEYS,
    STDERR_FILENAME,
    TERMINATION_REASONS,
    TURN_LIMIT_RESULT_SUBTYPES,
    assert_attempt_dir_clean,
    build_command_vector,
    build_invocation_identity,
    classify_scope_violations,
    compute_file_sha256,
    compute_identity_digest,
    compute_observed_files,
    git_capture_base_commit,
    hint_failure_class_from_outcome,
    observed_paths_only,
    read_command_artifact,
    redact_command_vector,
    run_claude_subprocess,
    validate_structured_result,
    verify_identity_match,
    write_command_artifact,
    write_process_artifact,
)
from tools.executor_adapters.claude_cli import (  # noqa: E402
    FROZEN_DISALLOWED_TOOLS,
    FROZEN_PERMISSION_PROFILE,
    FROZEN_TOOLS_PROFILE,
    _RunnerResult,
    _extract_structured_payload,
)


VALID_UUID = "12345678-1234-4abc-89ab-1234567890ab"
DEFAULT_MAX_TURNS = 8
DEFAULT_BUDGET_USD = 4.0


# ---------------------------------------------------------------------------
# Helpers — build a minimal but valid Run Manifest / Task Packet on disk.
# ---------------------------------------------------------------------------


def _write_manifest(
    path: Path,
    *,
    schema_version: int = 2,
    allowed: Iterable[str] = ("tools/executor_adapters/claude_cli.py",),
    extra: Mapping[str, object] | None = None,
) -> None:
    body: dict[str, object] = {
        "schema_version": schema_version,
        "run_id": "RUN-TEST-B1-PREFLIGHT",
        "task_type": "governance",
        "stage": "implementation",
        "executor": "claude_cli",
        "objective": "test",
        "base_commit": "0" * 40,
        "created_at_utc": "2026-06-16T00:00:00Z",
        "allowed_write_paths": list(allowed),
        "forbidden_write_paths": ["README.md"],
        "acceptance_criteria": ["pass"],
        "status": "in_progress",
        "primary_role": "governance",
        "validator": "chatgpt",
    }
    if extra:
        body.update(extra)
    path.write_text(
        json.dumps(body, indent=2) + "\n", encoding="utf-8",
    )


def _write_task_packet(path: Path, *, body: str = "# Packet\n") -> None:
    path.write_text(body, encoding="utf-8")


def _make_repo(tmp: Path) -> tuple[Path, Path]:
    """Create a fake Git repository + worktree under ``tmp``.

    Returns ``(repo_root, worktree)``. The ``.git`` entry is a plain
    file so the test does not need an actual ``git init`` call.
    """
    repo = tmp / "repo"
    repo.mkdir()
    # `.git` may be a directory (real repo) or a file (worktree marker).
    # We write a file so the adapter's existence check passes without
    # spawning a real `git init`.
    (repo / ".git").write_text("gitdir: .\n", encoding="utf-8")
    return repo, repo


@dataclass
class _StubRunner:
    """Replays canned ``_RunnerResult`` per command tuple.

    Tests build a mapping from ``(argv[0:N])`` to the desired result.
    A separate ``args_plan`` keys on ``argv[1:]`` so tests do not need
    to care whether the adapter resolved the executable through
    ``os.path.realpath`` (which may add Windows-style canonicalisation).
    The runner records every actual call so assertions can cross-check
    that the adapter never invoked the task model.
    """

    plan: dict[tuple[str, ...], _RunnerResult]
    calls: list[tuple[str, ...]]
    args_plan: dict[tuple[str, ...], _RunnerResult] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.args_plan is None:
            self.args_plan = {}

    def __call__(self, argv: Sequence[str]) -> _RunnerResult:
        key = tuple(argv)
        self.calls.append(key)
        for prefix_len in range(len(key), 0, -1):
            prefix = key[:prefix_len]
            if prefix in self.plan:
                return self.plan[prefix]
        # Fallback: match on argv[1:] so a realpath-resolved executable
        # path does not have to be predicted by the test.
        args_key = tuple(argv[1:])
        for prefix_len in range(len(args_key), 0, -1):
            prefix = args_key[:prefix_len]
            if prefix in self.args_plan:
                return self.args_plan[prefix]
        raise AssertionError(f"unexpected runner call: {key!r}")


def _ok_runner(executable: str) -> _StubRunner:
    return _StubRunner(
        plan={},
        calls=[],
        args_plan={
            ("--version",): _RunnerResult(
                exit_code=0, stdout="claude 1.2.3 (build abc)\n", stderr="",
            ),
            ("auth", "status"): _RunnerResult(
                exit_code=0,
                stdout=json.dumps({
                    "loggedIn": True,
                    "authMethod": "oauth_token",
                    "apiProvider": "firstParty",
                }) + "\n",
                stderr="",
            ),
        },
    )


def _full_preflight(
    tmp: Path,
    *,
    runner: _StubRunner | None = None,
    executable_path: str | None = None,
    overrides: Mapping[str, object] | None = None,
    manifest_extra: Mapping[str, object] | None = None,
) -> tuple[PreflightRecord, ClaudeCliAdapter, _StubRunner, dict[str, Path]]:
    repo, worktree = _make_repo(tmp)
    manifest = repo / ".wiki_runs" / "RUN-TEST-B1-PREFLIGHT" / "run.json"
    manifest.parent.mkdir(parents=True)
    _write_manifest(manifest, extra=manifest_extra)
    packet = manifest.parent / "task_packet.md"
    _write_task_packet(packet)

    exe = executable_path or str(tmp / "claude_fake.exe")
    # The adapter must verify the file exists; create it as a stub.
    Path(exe).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    runner = runner or _ok_runner(exe)
    adapter = ClaudeCliAdapter(
        executable_path=exe,
        runner=runner,
        worktree_lister=lambda root: [str(root)],
    )
    record = adapter.preflight(
        repository_root=repo,
        worktree_path=worktree,
        manifest_path=manifest,
        task_packet_path=packet,
        session_id=VALID_UUID,
        max_turns=DEFAULT_MAX_TURNS,
        max_budget_usd=DEFAULT_BUDGET_USD,
        overrides=overrides,
    )
    paths = {
        "repo": repo,
        "worktree": worktree,
        "manifest": manifest,
        "packet": packet,
        "exe": Path(exe),
    }
    return record, adapter, runner, paths


# ---------------------------------------------------------------------------
# Executable resolution / version capture
# ---------------------------------------------------------------------------


class ExecutableResolutionTests(unittest.TestCase):

    def test_executable_missing_raises_executable_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            adapter = ClaudeCliAdapter(
                executable_path=str(tmp_p / "does_not_exist.exe"),
                runner=lambda argv: _RunnerResult(0, "", ""),
                worktree_lister=lambda root: [str(root)],
            )
            repo, wt = _make_repo(tmp_p)
            mf = tmp_p / "run.json"
            _write_manifest(mf)
            pk = tmp_p / "task_packet.md"
            _write_task_packet(pk)
            with self.assertRaises(AdapterError) as cm:
                adapter.preflight(
                    repository_root=repo,
                    worktree_path=wt,
                    manifest_path=mf,
                    task_packet_path=pk,
                    session_id=VALID_UUID,
                    max_turns=DEFAULT_MAX_TURNS,
                    max_budget_usd=DEFAULT_BUDGET_USD,
                )
            self.assertEqual(cm.exception.code, "executable_missing")

    def test_version_capture_records_trimmed_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, *_ = _full_preflight(tmp_p)
            self.assertEqual(
                record.executable_version, "claude 1.2.3 (build abc)",
            )

    def test_version_capture_failure_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            runner = _StubRunner(
                plan={},
                calls=[],
                args_plan={
                    ("--version",): _RunnerResult(
                        exit_code=2, stdout="", stderr="boom\n",
                    ),
                },
            )
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(tmp_p, runner=runner, executable_path=exe)
            self.assertEqual(cm.exception.code, "version_capture_failed")


# ---------------------------------------------------------------------------
# Auth checks
# ---------------------------------------------------------------------------


class AuthTests(unittest.TestCase):

    def test_auth_exit_1_raises_auth_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            runner = _StubRunner(
                plan={},
                calls=[],
                args_plan={
                    ("--version",): _RunnerResult(0, "claude 1.0\n", ""),
                    ("auth", "status"): _RunnerResult(
                        exit_code=1, stdout="", stderr="not logged in\n",
                    ),
                },
            )
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(tmp_p, runner=runner, executable_path=exe)
            self.assertEqual(cm.exception.code, "auth_failed")

    def test_malformed_auth_json_raises_auth_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            runner = _StubRunner(
                plan={},
                calls=[],
                args_plan={
                    ("--version",): _RunnerResult(0, "claude 1.0\n", ""),
                    ("auth", "status"): _RunnerResult(
                        exit_code=0,
                        stdout='{"status": "authenticated"',  # missing }
                        stderr="",
                    ),
                },
            )
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(tmp_p, runner=runner, executable_path=exe)
            self.assertEqual(cm.exception.code, "auth_malformed")

    def test_auth_text_without_authenticated_keyword_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            runner = _StubRunner(
                plan={},
                calls=[],
                args_plan={
                    ("--version",): _RunnerResult(0, "claude 1.0\n", ""),
                    ("auth", "status"): _RunnerResult(
                        exit_code=0,
                        stdout="please run claude login\n",
                        stderr="",
                    ),
                },
            )
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(tmp_p, runner=runner, executable_path=exe)
            self.assertEqual(cm.exception.code, "auth_failed")

    def test_auth_local_logged_in_true_accepted(self):
        # The locally installed Claude CLI returns
        #   {"loggedIn": true, "authMethod": "oauth_token",
        #    "apiProvider": "firstParty"}
        # — the adapter must accept this exact shape.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            runner = _StubRunner(
                plan={},
                calls=[],
                args_plan={
                    ("--version",): _RunnerResult(0, "claude 1.0\n", ""),
                    ("auth", "status"): _RunnerResult(
                        exit_code=0,
                        stdout=json.dumps({
                            "loggedIn": True,
                            "authMethod": "oauth_token",
                            "apiProvider": "firstParty",
                        }) + "\n",
                        stderr="",
                    ),
                },
            )
            record, *_ = _full_preflight(
                tmp_p, runner=runner, executable_path=exe,
            )
            self.assertEqual(record.auth_status, "authenticated")
            self.assertEqual(record.auth_exit_code, 0)

    def test_auth_local_logged_in_false_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            runner = _StubRunner(
                plan={},
                calls=[],
                args_plan={
                    ("--version",): _RunnerResult(0, "claude 1.0\n", ""),
                    ("auth", "status"): _RunnerResult(
                        exit_code=0,
                        stdout=json.dumps({"loggedIn": False}) + "\n",
                        stderr="",
                    ),
                },
            )
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(tmp_p, runner=runner, executable_path=exe)
            self.assertEqual(cm.exception.code, "auth_failed")

    def test_auth_json_without_known_fields_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            runner = _StubRunner(
                plan={},
                calls=[],
                args_plan={
                    ("--version",): _RunnerResult(0, "claude 1.0\n", ""),
                    ("auth", "status"): _RunnerResult(
                        exit_code=0,
                        stdout=json.dumps({"foo": "bar"}) + "\n",
                        stderr="",
                    ),
                },
            )
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(tmp_p, runner=runner, executable_path=exe)
            self.assertEqual(cm.exception.code, "auth_malformed")


class DigestTests(unittest.TestCase):

    def test_manifest_digest_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mf = tmp_p / "run.json"
            _write_manifest(mf)
            d1 = compute_file_sha256(mf)
            d2 = compute_file_sha256(mf)
            self.assertEqual(d1, d2)
            # Direct hashlib equivalence — the digest must be byte-exact.
            self.assertEqual(
                d1, hashlib.sha256(mf.read_bytes()).hexdigest(),
            )

    def test_task_packet_digest_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pk = tmp_p / "task_packet.md"
            _write_task_packet(pk, body="# Packet body\nline\n")
            d1 = compute_file_sha256(pk)
            d2 = compute_file_sha256(pk)
            self.assertEqual(d1, d2)
            self.assertEqual(
                d1, hashlib.sha256(pk.read_bytes()).hexdigest(),
            )

    def test_preflight_records_both_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, _, _, paths = _full_preflight(tmp_p)
            self.assertEqual(
                record.manifest_sha256,
                hashlib.sha256(paths["manifest"].read_bytes()).hexdigest(),
            )
            self.assertEqual(
                record.task_packet_sha256,
                hashlib.sha256(paths["packet"].read_bytes()).hexdigest(),
            )


# ---------------------------------------------------------------------------
# UUID validation
# ---------------------------------------------------------------------------


class UuidValidationTests(unittest.TestCase):

    def test_invalid_uuid_rejected_in_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            repo, wt = _make_repo(tmp_p)
            mf = tmp_p / "run.json"
            _write_manifest(mf)
            pk = tmp_p / "task_packet.md"
            _write_task_packet(pk)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            adapter = ClaudeCliAdapter(
                executable_path=exe,
                runner=_ok_runner(exe),
                worktree_lister=lambda root: [str(root)],
            )
            for bad in (
                "",
                "not-a-uuid",
                "12345678-1234-4abc-89ab-1234567890",  # too short
                "12345678-1234-4ABC-89ab-1234567890ab",  # uppercase
                "12345678X1234-4abc-89ab-1234567890ab",  # bad sep
            ):
                with self.assertRaises(AdapterError, msg=bad) as cm:
                    adapter.preflight(
                        repository_root=repo,
                        worktree_path=wt,
                        manifest_path=mf,
                        task_packet_path=pk,
                        session_id=bad,
                        max_turns=DEFAULT_MAX_TURNS,
                        max_budget_usd=DEFAULT_BUDGET_USD,
                    )
                self.assertEqual(cm.exception.code, "session_id_invalid")

    def test_valid_uuid_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, *_ = _full_preflight(tmp_p)
            self.assertEqual(record.session_id, VALID_UUID)


# ---------------------------------------------------------------------------
# Worktree identity validation
# ---------------------------------------------------------------------------


class WorktreeIdentityTests(unittest.TestCase):

    def test_non_git_repo_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            repo = tmp_p / "norepo"
            repo.mkdir()
            mf = tmp_p / "run.json"
            _write_manifest(mf)
            pk = tmp_p / "task_packet.md"
            _write_task_packet(pk)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            adapter = ClaudeCliAdapter(
                executable_path=exe,
                runner=_ok_runner(exe),
                worktree_lister=lambda root: [str(root)],
            )
            with self.assertRaises(AdapterError) as cm:
                adapter.preflight(
                    repository_root=repo,
                    worktree_path=repo,
                    manifest_path=mf,
                    task_packet_path=pk,
                    session_id=VALID_UUID,
                    max_turns=DEFAULT_MAX_TURNS,
                    max_budget_usd=DEFAULT_BUDGET_USD,
                )
            self.assertEqual(cm.exception.code, "non_git_repository")

    def test_worktree_outside_set_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            repo, _ = _make_repo(tmp_p)
            stray = tmp_p / "stray"
            stray.mkdir()
            (stray / ".git").write_text("x", encoding="utf-8")
            mf = tmp_p / "run.json"
            _write_manifest(mf)
            pk = tmp_p / "task_packet.md"
            _write_task_packet(pk)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            adapter = ClaudeCliAdapter(
                executable_path=exe,
                runner=_ok_runner(exe),
                # repo's registered worktree is itself, NOT ``stray``.
                worktree_lister=lambda root: [str(root)],
            )
            with self.assertRaises(AdapterError) as cm:
                adapter.preflight(
                    repository_root=repo,
                    worktree_path=stray,
                    manifest_path=mf,
                    task_packet_path=pk,
                    session_id=VALID_UUID,
                    max_turns=DEFAULT_MAX_TURNS,
                    max_budget_usd=DEFAULT_BUDGET_USD,
                )
            self.assertEqual(cm.exception.code, "worktree_not_registered")


# ---------------------------------------------------------------------------
# Allowed-path normalisation
# ---------------------------------------------------------------------------


class AllowedPathNormalisationTests(unittest.TestCase):

    def test_normalises_backslash_and_dot_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, *_ = _full_preflight(
                tmp_p,
                manifest_extra={
                    "allowed_write_paths": [
                        ".\\tools\\executor_adapters\\claude_cli.py",
                        "tools/executor_adapters/claude_cli.py",
                        "tests\\test_claude_cli_adapter.py",
                    ],
                },
            )
            self.assertEqual(
                record.allowed_write_paths,
                (
                    "tools/executor_adapters/claude_cli.py",
                    "tests/test_claude_cli_adapter.py",
                ),
            )

    def test_absolute_path_in_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(
                    tmp_p,
                    manifest_extra={
                        "allowed_write_paths": ["/etc/passwd"],
                    },
                )
            # Re-raised AttemptStateError code is preserved by the adapter.
            self.assertEqual(cm.exception.code, "path_absolute")

    def test_parent_traversal_in_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(
                    tmp_p,
                    manifest_extra={
                        "allowed_write_paths": ["a/../etc"],
                    },
                )
            self.assertEqual(cm.exception.code, "path_parent_traversal")


# ---------------------------------------------------------------------------
# Manifest schema rejection
# ---------------------------------------------------------------------------


class ManifestSchemaTests(unittest.TestCase):

    def test_unsupported_schema_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(
                    tmp_p, manifest_extra={"schema_version": 1},
                )
            self.assertEqual(cm.exception.code, "manifest_schema_unsupported")

    def test_malformed_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            repo, wt = _make_repo(tmp_p)
            mf = tmp_p / "run.json"
            mf.write_text("{this is not json", encoding="utf-8")
            pk = tmp_p / "task_packet.md"
            _write_task_packet(pk)
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            adapter = ClaudeCliAdapter(
                executable_path=exe,
                runner=_ok_runner(exe),
                worktree_lister=lambda root: [str(root)],
            )
            with self.assertRaises(AdapterError) as cm:
                adapter.preflight(
                    repository_root=repo,
                    worktree_path=wt,
                    manifest_path=mf,
                    task_packet_path=pk,
                    session_id=VALID_UUID,
                    max_turns=DEFAULT_MAX_TURNS,
                    max_budget_usd=DEFAULT_BUDGET_USD,
                )
            self.assertEqual(cm.exception.code, "manifest_malformed")

    def test_missing_task_packet_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            repo, wt = _make_repo(tmp_p)
            mf = tmp_p / "run.json"
            _write_manifest(mf)
            pk = tmp_p / "task_packet.md"  # not created
            exe = str(tmp_p / "claude_fake.exe")
            Path(exe).write_text("x", encoding="utf-8")
            adapter = ClaudeCliAdapter(
                executable_path=exe,
                runner=_ok_runner(exe),
                worktree_lister=lambda root: [str(root)],
            )
            with self.assertRaises(AdapterError) as cm:
                adapter.preflight(
                    repository_root=repo,
                    worktree_path=wt,
                    manifest_path=mf,
                    task_packet_path=pk,
                    session_id=VALID_UUID,
                    max_turns=DEFAULT_MAX_TURNS,
                    max_budget_usd=DEFAULT_BUDGET_USD,
                )
            self.assertEqual(cm.exception.code, "task_packet_missing")


# ---------------------------------------------------------------------------
# Caller override rejection
# ---------------------------------------------------------------------------


class OverrideRejectionTests(unittest.TestCase):

    def test_caller_cannot_override_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(
                    tmp_p,
                    overrides={"tools": ["Bash", "Write"]},
                )
            self.assertEqual(cm.exception.code, "override_forbidden")

    def test_caller_cannot_override_session_or_worktree(self):
        # Each iteration gets a fresh TemporaryDirectory because
        # ``_full_preflight`` calls ``_make_repo`` which does
        # ``repo.mkdir()`` on a fixed subpath; reusing one tmp would
        # collide on the second iteration with FileExistsError.
        for key in (
            "session_id", "worktree", "permission_mode", "mcp",
            "output_format", "executable_path",
        ):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                with self.assertRaises(AdapterError, msg=key) as cm:
                    _full_preflight(tmp_p, overrides={key: "x"})
                self.assertEqual(cm.exception.code, "override_forbidden")

    def test_overrides_invalid_type_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(AdapterError) as cm:
                _full_preflight(tmp_p, overrides=["tools"])  # type: ignore
            self.assertEqual(cm.exception.code, "overrides_invalid")


# ---------------------------------------------------------------------------
# Exact command vector snapshot
# ---------------------------------------------------------------------------


class CommandVectorSnapshotTests(unittest.TestCase):

    def test_argv_exact_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, adapter, *_ = _full_preflight(tmp_p)
            spec = adapter.build_command_spec(
                preflight=record,
                prompt="hello",
                json_schema_path="schemas/x.json",
                resume=False,
            )
            argv = spec.argv()
            expected = [
                record.executable_path,
                "-p", "hello",
                "--output-format", "stream-json",
                "--verbose",
                "--max-turns", str(DEFAULT_MAX_TURNS),
                "--session-id", VALID_UUID,
                "--permission-mode", FROZEN_PERMISSION_PROFILE,
                "--strict-mcp-config",
                "--tools", "Read",
                "--tools", "Edit",
                "--tools", "Glob",
                "--tools", "Grep",
                "--disallowedTools", "Bash",
                "--json-schema", "schemas/x.json",
            ]
            self.assertEqual(argv, expected)
            # B4 real-acceptance regression: real Claude CLI 2.1.178 treats
            # ``--worktree <existing path>`` as a *new* worktree name and
            # exits non-zero. Existing-worktree selection is Controller-
            # owned cwd, NOT a Claude CLI argv flag.
            self.assertNotIn("--worktree", argv)
            # The verified worktree realpath must still survive on the
            # immutable invocation identity (see PreflightRecord), so a
            # resume can be rejected on worktree drift even though it
            # never appears in the launched argv.
            self.assertTrue(record.worktree_path)
            self.assertNotIn(record.worktree_path, argv)

    def test_argv_omits_worktree_flag_b4_regression(self):
        # Phase B4 real run 1 (Attempt ATT-B4-RUN1-CURRENT) exited 1 with
        # "Invalid worktree name ..." because the adapter passed
        # ``--worktree <existing-worktree-path>`` to Claude Code 2.1.178,
        # which interprets that as a request to create a new worktree
        # under that name. Existing disposable worktrees are selected by
        # the Controller via ``cwd`` on ``run_claude_subprocess``; the
        # immutable identity still records the verified worktree realpath
        # for resume / scope checks. This test pins the fix.
        argv = build_command_vector(
            executable_path="claude",
            session_id=VALID_UUID,
            worktree_path="<existing-worktree-path>",
            max_turns=2,
            prompt="hi",
        )
        self.assertNotIn("--worktree", argv)
        # No argv slot may carry the existing worktree path either, since
        # Claude CLI would reject that the same way.
        self.assertNotIn("<existing-worktree-path>", argv)
        # Session / resume / security flags are still preserved.
        self.assertIn("--session-id", argv)
        self.assertIn("--strict-mcp-config", argv)
        self.assertIn("--permission-mode", argv)
        self.assertIn("--disallowedTools", argv)
        self.assertIn("Bash", argv)
        for tool in FROZEN_TOOLS_PROFILE:
            self.assertIn(tool, argv)

    def test_argv_resume_omits_worktree_flag(self):
        # Resume mode also must not emit ``--worktree`` — the same real-CLI
        # incompatibility applies regardless of session vs. resume.
        argv_resume = build_command_vector(
            executable_path="claude",
            session_id=VALID_UUID,
            worktree_path="<existing-worktree-path>",
            max_turns=2,
            prompt="hi",
            resume=True,
        )
        self.assertIn("--resume", argv_resume)
        self.assertNotIn("--session-id", argv_resume)
        self.assertNotIn("--worktree", argv_resume)

    def test_argv_resume_uses_resume_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, adapter, *_ = _full_preflight(tmp_p)
            spec = adapter.build_command_spec(
                preflight=record, prompt="hi", resume=True,
            )
            argv = spec.argv()
            self.assertIn("--resume", argv)
            self.assertNotIn("--session-id", argv)
            # The UUID still appears, but only as the --resume target.
            idx = argv.index("--resume")
            self.assertEqual(argv[idx + 1], VALID_UUID)

    def test_build_command_vector_rejects_invalid_uuid(self):
        with self.assertRaises(AdapterError) as cm:
            build_command_vector(
                executable_path="claude",
                session_id="bogus",
                worktree_path="/tmp",
                max_turns=1,
                prompt="x",
            )
        self.assertEqual(cm.exception.code, "session_id_invalid")

    def test_build_command_vector_rejects_zero_max_turns(self):
        with self.assertRaises(AdapterError) as cm:
            build_command_vector(
                executable_path="claude",
                session_id=VALID_UUID,
                worktree_path="/tmp",
                max_turns=0,
                prompt="x",
            )
        self.assertEqual(cm.exception.code, "max_turns_invalid")


# ---------------------------------------------------------------------------
# Secret-leak guard for the command vector
# ---------------------------------------------------------------------------


class CommandVectorSecretTests(unittest.TestCase):

    def test_argv_contains_no_secret_marker(self):
        # The adapter never embeds an API key — auth lives in the CLI's
        # own credential store. We assert the literal command vector
        # contains nothing matching the obvious secret patterns.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, adapter, *_ = _full_preflight(tmp_p)
            spec = adapter.build_command_spec(
                preflight=record, prompt="hello",
            )
            argv = spec.argv()
            joined = " ".join(argv)
            for token in ("sk-ant-", "ANTHROPIC_API_KEY", "Bearer ",
                          "anthropic_"):
                self.assertNotIn(
                    token, joined, msg=f"argv leaked {token!r}: {argv}",
                )

    def test_redact_command_vector_replaces_obvious_secret(self):
        argv = ["claude", "-p", "hi", "--token", "sk-ant-" + "x" * 80]
        red = redact_command_vector(argv)
        self.assertEqual(red[:4], argv[:4])
        self.assertEqual(red[4], "<redacted>")

    def test_redact_command_vector_preserves_uuid_and_digest(self):
        sha = hashlib.sha256(b"x").hexdigest()
        argv = ["claude", "--session-id", VALID_UUID, "--manifest", sha]
        red = redact_command_vector(argv)
        self.assertEqual(red, argv)


# ---------------------------------------------------------------------------
# Schema v1 backward compatibility
# ---------------------------------------------------------------------------


class SchemaCompatibilityTests(unittest.TestCase):
    """Schema v1 attempt records remain valid; v2 is additive only."""

    def test_attempt_schema_accepts_versions_1_and_2(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_attempt.schema.json").read_text(
                encoding="utf-8",
            )
        )
        sv = schema["properties"]["schema_version"]
        self.assertEqual(sorted(sv.get("enum", [])), [1, 2])

    def test_result_schema_accepts_versions_1_and_2(self):
        # B2 widened the result-schema enum to [1, 2, 3] additively. The
        # legacy compatibility contract that v1 and v2 records remain
        # valid is preserved: the enum must still contain both, even
        # though new versions may also be present.
        schema = json.loads(
            (ROOT / "schemas" / "executor_result.schema.json").read_text(
                encoding="utf-8",
            )
        )
        sv = schema["properties"]["schema_version"]
        enum = sv.get("enum", [])
        self.assertIn(1, enum)
        self.assertIn(2, enum)

    def test_attempt_schema_v1_invocation_block_optional(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_attempt.schema.json").read_text(
                encoding="utf-8",
            )
        )
        # The new claude_adapter_invocation block is NOT in `required`.
        self.assertNotIn(
            "claude_adapter_invocation", schema["required"],
        )
        # And the property exists with adapter_protocol_version frozen.
        block = schema["properties"]["claude_adapter_invocation"]
        self.assertEqual(
            block["properties"]["adapter_protocol_version"]["const"], "v1",
        )

    def test_existing_fake_executor_record_remains_valid(self):
        # Re-run the fake-executor end-to-end as wiki_executor would, and
        # confirm the resulting on-disk attempt.json passes the schema's
        # additionalProperties=false check (the new optional invocation
        # block is absent on legacy records).
        from tools import wiki_executor

        with tempfile.TemporaryDirectory() as tmp:
            d = wiki_executor.create_attempt(
                root=tmp, run_id="RUN-COMPAT", attempt_id="A",
            )
            wiki_executor.run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=["x.py"],
                observed_modified_files=["x.py"],
            )
            text = (d / "attempt.json").read_text(encoding="utf-8")
            data = json.loads(text)
            self.assertIn(data["schema_version"], (1, 2))
            self.assertEqual(data["state"], "candidate_completed")
            self.assertNotIn("claude_adapter_invocation", data)


# ---------------------------------------------------------------------------
# B1 invariant — no task model is launched
# ---------------------------------------------------------------------------


class NoTaskModelLaunchTests(unittest.TestCase):

    def test_runner_only_called_for_version_and_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            _, _, runner, _ = _full_preflight(tmp_p)
            # The only legitimate calls are --version and auth status.
            kinds = {tuple(call[1:]) for call in runner.calls}
            self.assertTrue(
                kinds <= {("--version",), ("auth", "status")},
                f"unexpected runner calls: {runner.calls}",
            )

    def test_build_command_spec_does_not_run_anything(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, adapter, runner, _ = _full_preflight(tmp_p)
            calls_before = list(runner.calls)
            spec = adapter.build_command_spec(
                preflight=record, prompt="hello",
            )
            spec.argv()  # pure construction
            self.assertEqual(runner.calls, calls_before)

    def test_adapter_module_uses_no_shell_true(self):
        # Defence in depth: the source must not use shell=True.
        src = (
            ROOT / "tools" / "executor_adapters" / "claude_cli.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("shell=True", src)
        self.assertIn("shell=False", src)


# ---------------------------------------------------------------------------
# PreflightRecord.to_json shape — must match the schema block exactly.
# ---------------------------------------------------------------------------


class PreflightRecordSerializationTests(unittest.TestCase):

    def test_to_json_keys_match_schema_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            record, *_ = _full_preflight(tmp_p)
            payload = record.to_json()
            schema = json.loads(
                (ROOT / "schemas" / "executor_attempt.schema.json").read_text(
                    encoding="utf-8",
                )
            )
            block = schema["properties"]["claude_adapter_invocation"]
            self.assertEqual(
                set(payload.keys()), set(block["properties"].keys()),
            )
            for required in block["required"]:
                self.assertIn(required, payload)
            self.assertEqual(
                payload["adapter_protocol_version"],
                ADAPTER_PROTOCOL_VERSION,
            )
            self.assertEqual(payload["permission_profile"],
                             FROZEN_PERMISSION_PROFILE)
            self.assertEqual(
                tuple(payload["tools_profile"]), FROZEN_TOOLS_PROFILE,
            )


# ---------------------------------------------------------------------------
# Phase B2 — pure adapter helpers (validate_structured_result, redaction,
# write_command_artifact, write_process_artifact, assert_attempt_dir_clean).
# Process-launch end-to-end tests live in tests/test_wiki_executor.py because
# they exercise the full controller orchestration loop.
# ---------------------------------------------------------------------------


def _valid_structured_result(
    *,
    run_id: str = "RUN-X",
    attempt_id: str = "ATT-1",
    claimed: list[str] | None = None,
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor": "claude_cli",
        "status": "complete",
        "completed_items": ["step-1"],
        "pending_items": [],
        "claimed_modified_files": list(
            claimed if claimed is not None else ["tools/x.py"]
        ),
        "validations_attempted": ["unittest"],
        "unresolved_issues": [],
        "continuation_hint": "",
    }


class StructuredResultValidationTests(unittest.TestCase):
    """The minimum result shape per §12 of the Phase B Goal Execution Index."""

    def test_valid_payload_round_trips(self):
        payload = _valid_structured_result()
        out = validate_structured_result(payload)
        # Required keys must all be present.
        for key in REQUIRED_RESULT_KEYS:
            self.assertIn(key, out)
        # validate_structured_result returns a copy; mutation must not
        # bleed back into the input.
        out["status"] = "mutated"
        self.assertEqual(payload["status"], "complete")

    def test_missing_required_key_rejected(self):
        for missing in REQUIRED_RESULT_KEYS:
            payload = _valid_structured_result()
            del payload[missing]
            with self.assertRaises(AdapterError, msg=missing) as cm:
                validate_structured_result(payload)
            self.assertEqual(cm.exception.code, "structured_result_invalid")

    def test_executor_field_must_be_claude_cli(self):
        payload = _valid_structured_result()
        payload["executor"] = "codex"
        with self.assertRaises(AdapterError) as cm:
            validate_structured_result(payload)
        self.assertEqual(cm.exception.code, "structured_result_invalid")

    def test_array_fields_must_be_lists_of_strings(self):
        payload = _valid_structured_result()
        payload["completed_items"] = "not a list"
        with self.assertRaises(AdapterError) as cm:
            validate_structured_result(payload)
        self.assertEqual(cm.exception.code, "structured_result_invalid")

    def test_claimed_modified_files_path_safety_enforced(self):
        for bad in ("/etc/passwd", "../escape", "C:\\evil"):
            payload = _valid_structured_result(claimed=[bad])
            with self.assertRaises(AdapterError, msg=bad) as cm:
                validate_structured_result(payload)
            self.assertIn(
                cm.exception.code,
                {
                    "structured_result_invalid",
                    "path_absolute",
                    "path_parent_traversal",
                },
            )

    def test_non_object_payload_rejected(self):
        for bad in ("not an object", 1, [1, 2], None):
            with self.assertRaises(AdapterError, msg=bad) as cm:
                validate_structured_result(bad)
            self.assertEqual(cm.exception.code, "structured_result_invalid")

    # -- Phase B4 real-acceptance regression: the Claude CLI emits the
    # ``result`` event's structured final output as a JSON-encoded *string*
    # whose body is a JSON object (i.e. double-encoded). The extractor must
    # parse such strings into objects fail-closed; non-object strings and
    # malformed JSON strings must still surface as structured_result_invalid.

    def test_stringified_json_object_result_accepted_b4_regression(self):
        valid = _valid_structured_result()
        event = {"type": "result", "result": json.dumps(valid)}
        payload = _extract_structured_payload(event)
        # Extracted payload must be the decoded object, not the raw string.
        self.assertIsInstance(payload, dict)
        out = validate_structured_result(payload)
        self.assertEqual(out["executor"], "claude_cli")
        self.assertEqual(out["status"], "complete")
        # Same behaviour for the preferred ``final_result`` carrier.
        event2 = {"type": "result", "final_result": json.dumps(valid)}
        payload2 = _extract_structured_payload(event2)
        self.assertIsInstance(payload2, dict)
        validate_structured_result(payload2)

    def test_malformed_json_string_result_rejected_b4_regression(self):
        # Truncated JSON object — must NOT be promoted to a dict.
        event = {"type": "result", "result": '{"run_id": "RUN-X", '}
        payload = _extract_structured_payload(event)
        # Extractor returns the raw string verbatim so the validator can
        # fail closed with structured_result_invalid (got str).
        self.assertIsInstance(payload, str)
        with self.assertRaises(AdapterError) as cm:
            validate_structured_result(payload)
        self.assertEqual(cm.exception.code, "structured_result_invalid")
        # Plain natural-language text must remain rejected too.
        event2 = {"type": "result", "result": "I finished the task."}
        payload2 = _extract_structured_payload(event2)
        self.assertIsInstance(payload2, str)
        with self.assertRaises(AdapterError) as cm2:
            validate_structured_result(payload2)
        self.assertEqual(cm2.exception.code, "structured_result_invalid")

    def test_stringified_non_object_result_rejected_b4_regression(self):
        # A JSON-encoded array decodes successfully but is not an object;
        # validator must reject on type.
        event_arr = {"type": "result", "result": json.dumps(["a", "b"])}
        payload_arr = _extract_structured_payload(event_arr)
        self.assertIsInstance(payload_arr, list)
        with self.assertRaises(AdapterError) as cm:
            validate_structured_result(payload_arr)
        self.assertEqual(cm.exception.code, "structured_result_invalid")
        # A JSON-encoded scalar (number) — same outcome.
        event_num = {"type": "result", "result": json.dumps(42)}
        payload_num = _extract_structured_payload(event_num)
        self.assertEqual(payload_num, 42)
        with self.assertRaises(AdapterError) as cm2:
            validate_structured_result(payload_num)
        self.assertEqual(cm2.exception.code, "structured_result_invalid")
        # JSON null decodes to Python ``None`` and must still be rejected.
        event_null = {"type": "result", "result": "null"}
        payload_null = _extract_structured_payload(event_null)
        self.assertIsNone(payload_null)
        with self.assertRaises(AdapterError) as cm3:
            validate_structured_result(payload_null)
        self.assertEqual(cm3.exception.code, "structured_result_invalid")


class CommandArtifactTests(unittest.TestCase):

    def test_command_artifact_is_redacted_and_contains_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-Z" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            argv = [
                "claude", "-p", "do",
                "--token", "sk-ant-" + "X" * 80,
                "--session-id", VALID_UUID,
            ]
            target = write_command_artifact(
                attempt_dir,
                argv=argv,
                invocation_identity={
                    "run_id": "RUN-Z",
                    "attempt_id": "A",
                    "session_id": VALID_UUID,
                    "manifest_sha256": "0" * 64,
                    "task_packet_sha256": "f" * 64,
                },
            )
            self.assertEqual(target.name, COMMAND_ARTIFACT_FILENAME)
            doc = json.loads(target.read_text(encoding="utf-8"))
            # The redacted argv preserves UUIDs but masks obvious secrets.
            joined = " ".join(doc["argv"])
            self.assertNotIn("sk-ant-", joined)
            self.assertIn(VALID_UUID, joined)
            self.assertEqual(doc["invocation_identity"]["run_id"], "RUN-Z")
            self.assertEqual(doc["argv_length"], len(argv))

    def test_command_artifact_atomic_no_temp_debris(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-Z2" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            write_command_artifact(
                attempt_dir,
                argv=["claude", "-p", "x"],
                invocation_identity={"run_id": "RUN-Z2"},
            )
            tmps = list(attempt_dir.rglob("*.tmp"))
            self.assertEqual(tmps, [])


class ProcessArtifactTests(unittest.TestCase):

    def test_process_artifact_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-P" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            outcome = ProcessOutcome(
                pid=12345,
                exit_code=0,
                started_at_utc="2026-06-16T00:00:00Z",
                ended_at_utc="2026-06-16T00:00:01Z",
                event_count=4,
                result_event_count=1,
                malformed_event_count=0,
                last_event_at_utc="2026-06-16T00:00:01Z",
                final_result=_valid_structured_result(),
                final_result_error=None,
                stream_truncated=False,
                stderr_bytes=12,
                termination_reason="exited",
            )
            target = write_process_artifact(
                attempt_dir, outcome=outcome, session_id=VALID_UUID,
            )
            self.assertEqual(target.name, PROCESS_ARTIFACT_FILENAME)
            doc = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(doc["pid"], 12345)
            self.assertEqual(doc["exit_code"], 0)
            self.assertEqual(doc["event_count"], 4)
            self.assertEqual(doc["result_event_count"], 1)
            self.assertEqual(doc["termination_reason"], "exited")
            self.assertEqual(doc["session_id"], VALID_UUID)
            self.assertIn(doc["termination_reason"], TERMINATION_REASONS)

    def test_process_artifact_rejects_unknown_termination_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-P2" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            outcome = ProcessOutcome(
                pid=1,
                exit_code=0,
                started_at_utc="2026-06-16T00:00:00Z",
                ended_at_utc="2026-06-16T00:00:01Z",
                event_count=0,
                result_event_count=0,
                malformed_event_count=0,
                last_event_at_utc=None,
                final_result=None,
                final_result_error=None,
                stream_truncated=False,
                stderr_bytes=0,
                termination_reason="bogus",
            )
            with self.assertRaises(AdapterError) as cm:
                write_process_artifact(attempt_dir, outcome=outcome)
            self.assertEqual(cm.exception.code, "termination_reason_invalid")


class AttemptDirCleanlinessTests(unittest.TestCase):

    def test_clean_dir_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-C" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "attempt.json").write_text("{}", encoding="utf-8")
            assert_attempt_dir_clean(attempt_dir)

    def test_unrecognised_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-C2" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "attempt.json").write_text("{}", encoding="utf-8")
            (attempt_dir / "stranger.txt").write_text("hi", encoding="utf-8")
            with self.assertRaises(AdapterError) as cm:
                assert_attempt_dir_clean(attempt_dir)
            self.assertEqual(cm.exception.code, "attempt_dir_dirty")

    def test_unrecognised_subdir_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-C3" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "shadow").mkdir()
            with self.assertRaises(AdapterError) as cm:
                assert_attempt_dir_clean(attempt_dir)
            self.assertEqual(cm.exception.code, "attempt_dir_dirty")


class SchemaV3CompatibilityTests(unittest.TestCase):
    """Result schema accepts versions 1, 2, and 3; v1/v2 remain valid."""

    def test_result_schema_accepts_versions_1_2_and_3(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_result.schema.json").read_text(
                encoding="utf-8",
            )
        )
        sv = schema["properties"]["schema_version"]
        self.assertEqual(sorted(sv.get("enum", [])), [1, 2, 3])

    def test_result_schema_v3_blocks_optional(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_result.schema.json").read_text(
                encoding="utf-8",
            )
        )
        # The new optional blocks must not appear in `required`.
        self.assertNotIn("claude_structured_output", schema["required"])
        self.assertNotIn("claude_process_observation", schema["required"])
        # And they exist as defined property blocks.
        self.assertIn("claude_structured_output", schema["properties"])
        self.assertIn("claude_process_observation", schema["properties"])


# ---------------------------------------------------------------------------
# Phase B3 — invocation identity, Git observation, scope classification.
# ---------------------------------------------------------------------------


def _b3_identity(**overrides) -> dict[str, object]:
    base: dict[str, object] = {
        "run_id": "RUN-B3",
        "attempt_id": "ATT-1",
        "executor_id": "claude_cli",
        "session_id": VALID_UUID,
        "manifest_sha256": "0" * 64,
        "task_packet_sha256": "f" * 64,
        "worktree_realpath": "/tmp/wt",
        "repository_root_realpath": "/tmp/wt",
        "base_commit": "deadbeef" * 5,
        "allowed_write_paths": ["tools/x.py"],
        "max_turns": 4,
    }
    base.update(overrides)
    return base


class InvocationIdentityBuildTests(unittest.TestCase):

    def test_build_invocation_identity_round_trips(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        for k in INVOCATION_IDENTITY_FIELDS:
            self.assertIn(k, ident, msg=k)
        self.assertEqual(ident["session_id"], VALID_UUID)
        self.assertEqual(ident["allowed_write_paths"], ["tools/x.py"])
        # Unspecified strict_mcp_config defaults to True; tools/permission
        # profile fall back to the adapter's frozen choices.
        self.assertTrue(ident["strict_mcp_config"])
        self.assertEqual(tuple(ident["tools_profile"]),
                         FROZEN_TOOLS_PROFILE)

    def test_build_invocation_identity_rejects_bad_uuid(self):
        with self.assertRaises(AdapterError) as cm:
            build_invocation_identity(**{
                **_b3_identity(),
                "session_id": "not-a-uuid",
            })  # type: ignore[arg-type]
        self.assertEqual(cm.exception.code, "session_id_invalid")

    def test_build_invocation_identity_rejects_bad_digest(self):
        with self.assertRaises(AdapterError) as cm:
            build_invocation_identity(**{
                **_b3_identity(),
                "manifest_sha256": "abcd",
            })  # type: ignore[arg-type]
        self.assertEqual(cm.exception.code, "invocation_identity_invalid")

    def test_compute_identity_digest_deterministic(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        d1 = compute_identity_digest(ident)
        d2 = compute_identity_digest(ident)
        self.assertEqual(d1, d2)
        # Reordered key insertion must not affect the digest because
        # ``compute_identity_digest`` sorts keys.
        ident2 = dict(reversed(list(ident.items())))
        self.assertEqual(compute_identity_digest(ident2), d1)


class IdentityVerifyTests(unittest.TestCase):

    def test_matching_identity_passes(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        # Identical dict comparison must not raise.
        verify_identity_match(persisted=dict(ident), current=dict(ident))

    def test_session_id_drift_rejected(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        drifted = dict(ident)
        drifted["session_id"] = "fedcba98-7654-4abc-89ab-1234567890ab"
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=ident, current=drifted)
        self.assertEqual(cm.exception.code, "identity_drift")

    def test_manifest_digest_drift_rejected(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        drifted = dict(ident)
        drifted["manifest_sha256"] = "1" * 64
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=ident, current=drifted)
        self.assertEqual(cm.exception.code, "identity_drift")

    def test_task_packet_digest_drift_rejected(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        drifted = dict(ident)
        drifted["task_packet_sha256"] = "2" * 64
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=ident, current=drifted)
        self.assertEqual(cm.exception.code, "identity_drift")

    def test_worktree_drift_rejected(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        drifted = dict(ident)
        drifted["worktree_realpath"] = "/tmp/elsewhere"
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=ident, current=drifted)
        self.assertEqual(cm.exception.code, "identity_drift")

    def test_executor_drift_rejected(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        drifted = dict(ident)
        drifted["executor_id"] = "codex"
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=ident, current=drifted)
        self.assertEqual(cm.exception.code, "identity_drift")

    def test_allowed_path_drift_rejected(self):
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        drifted = dict(ident)
        drifted["allowed_write_paths"] = ["tools/y.py"]
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=ident, current=drifted)
        self.assertEqual(cm.exception.code, "identity_drift")

    def test_persisted_missing_field_rejected_as_drift(self):
        # B3 fail-closed (P1-Safety): a sparse persisted identity must NOT
        # bypass checks for worktree / executor / allowed-path drift. Even
        # when every field present on both sides matches, a field absent
        # from the persisted dict surfaces ``identity_drift`` so the
        # resume cannot proceed against a tampered or legacy command.json.
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        legacy = {
            "run_id": ident["run_id"],
            "attempt_id": ident["attempt_id"],
            "session_id": ident["session_id"],
            "manifest_sha256": ident["manifest_sha256"],
            "task_packet_sha256": ident["task_packet_sha256"],
        }
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=legacy, current=ident)
        self.assertEqual(cm.exception.code, "identity_drift")

    def test_current_missing_field_rejected_as_drift(self):
        # Symmetric guard: a sparse caller-supplied current identity is
        # also drift, so a careless resume call cannot quietly omit a
        # field whose mismatch would otherwise be detected.
        ident = build_invocation_identity(**_b3_identity())  # type: ignore[arg-type]
        sparse_current = {
            "run_id": ident["run_id"],
            "attempt_id": ident["attempt_id"],
            "session_id": ident["session_id"],
            "manifest_sha256": ident["manifest_sha256"],
            "task_packet_sha256": ident["task_packet_sha256"],
        }
        with self.assertRaises(AdapterError) as cm:
            verify_identity_match(persisted=ident, current=sparse_current)
        self.assertEqual(cm.exception.code, "identity_drift")


# ---------------------------------------------------------------------------
# Git observation — porcelain v1 -z parsing
# ---------------------------------------------------------------------------


def _stub_git_runner(plan: dict[tuple, _RunnerResult]):
    """Return a Git runner stub keyed on argv tuples (excl. ``-C <root>``)."""

    def runner(args, repo_root):
        key = tuple(args)
        if key in plan:
            return plan[key]
        raise AssertionError(f"unexpected git runner call: {key!r}")

    return runner


class GitObservationParseTests(unittest.TestCase):

    def test_tracked_modification_observed(self):
        stdout = " M tools/wiki_executor.py\0"
        runner = _stub_git_runner({
            ("status", "--porcelain=v1", "-z", "--untracked-files=all"):
                _RunnerResult(0, stdout, ""),
        })
        entries = compute_observed_files("/tmp/repo", git_runner=runner)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["path"], "tools/wiki_executor.py")
        self.assertEqual(entries[0]["status"], "modified")
        self.assertIn(entries[0]["status"], GIT_OBSERVATION_STATUSES)
        self.assertEqual(observed_paths_only(entries),
                         ["tools/wiki_executor.py"])

    def test_deletion_observed(self):
        stdout = " D tools/dropme.py\0"
        runner = _stub_git_runner({
            ("status", "--porcelain=v1", "-z", "--untracked-files=all"):
                _RunnerResult(0, stdout, ""),
        })
        entries = compute_observed_files("/tmp/repo", git_runner=runner)
        self.assertEqual(entries[0]["status"], "deleted")
        self.assertEqual(observed_paths_only(entries), ["tools/dropme.py"])

    def test_rename_observed_with_old_path(self):
        # Porcelain -z: rename emits the new path on the first record and
        # the old path on the next NUL-delimited record.
        stdout = "R  tools/new.py\0tools/old.py\0"
        runner = _stub_git_runner({
            ("status", "--porcelain=v1", "-z", "--untracked-files=all"):
                _RunnerResult(0, stdout, ""),
        })
        entries = compute_observed_files("/tmp/repo", git_runner=runner)
        self.assertEqual(entries[0]["status"], "renamed")
        self.assertEqual(entries[0]["path"], "tools/new.py")
        self.assertEqual(entries[0]["old_path"], "tools/old.py")
        # Both old and new contribute to the dedup'd path list so a
        # candidate cannot ``git mv`` a forbidden file out silently.
        self.assertEqual(
            observed_paths_only(entries),
            ["tools/new.py", "tools/old.py"],
        )

    def test_untracked_file_observed(self):
        stdout = "?? scratch.txt\0"
        runner = _stub_git_runner({
            ("status", "--porcelain=v1", "-z", "--untracked-files=all"):
                _RunnerResult(0, stdout, ""),
        })
        entries = compute_observed_files("/tmp/repo", git_runner=runner)
        self.assertEqual(entries[0]["status"], "untracked")
        self.assertEqual(entries[0]["path"], "scratch.txt")

    def test_staged_and_worktree_modification_combined(self):
        # XY = "MM" → staged change + worktree change on the same path;
        # the classifier reports the more informative state.
        stdout = "MM tools/both.py\0"
        runner = _stub_git_runner({
            ("status", "--porcelain=v1", "-z", "--untracked-files=all"):
                _RunnerResult(0, stdout, ""),
        })
        entries = compute_observed_files("/tmp/repo", git_runner=runner)
        self.assertEqual(entries[0]["status"], "modified")

    def test_git_failure_surfaces_adapter_error(self):
        runner = _stub_git_runner({
            ("status", "--porcelain=v1", "-z", "--untracked-files=all"):
                _RunnerResult(128, "", "fatal: not a git repository\n"),
        })
        with self.assertRaises(AdapterError) as cm:
            compute_observed_files("/tmp/repo", git_runner=runner)
        self.assertEqual(cm.exception.code, "git_state_unavailable")

    def test_base_commit_capture(self):
        runner = _stub_git_runner({
            ("rev-parse", "HEAD"): _RunnerResult(0, "abc123\n", ""),
        })
        head = git_capture_base_commit("/tmp/repo", git_runner=runner)
        self.assertEqual(head, "abc123")


class ScopeClassificationTests(unittest.TestCase):

    def test_path_inside_allowed_passes(self):
        violations = classify_scope_violations(
            observed_paths=["tools/wiki_executor.py"],
            allowed_write_paths=["tools/wiki_executor.py", "tests/"],
        )
        self.assertEqual(violations, [])

    def test_path_outside_allowed_marked_out_of_scope(self):
        violations = classify_scope_violations(
            observed_paths=["README.md"],
            allowed_write_paths=["tools/"],
        )
        self.assertEqual(violations, [
            {"path": "README.md", "reason": "out_of_scope"},
        ])

    def test_forbidden_takes_precedence_over_allowed(self):
        violations = classify_scope_violations(
            observed_paths=["05_Index/Global Handoff Registry.md"],
            allowed_write_paths=["05_Index/"],
            forbidden_write_paths=["05_Index/Global Handoff Registry.md"],
        )
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0]["reason"], "forbidden_path")

    def test_directory_prefix_match(self):
        violations = classify_scope_violations(
            observed_paths=["tools/sub/x.py"],
            allowed_write_paths=["tools/"],
        )
        self.assertEqual(violations, [])

    def test_directory_prefix_does_not_overmatch(self):
        # ``tools-2/x.py`` must NOT match ``tools/``.
        violations = classify_scope_violations(
            observed_paths=["tools-2/x.py"],
            allowed_write_paths=["tools/"],
        )
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0]["reason"], "out_of_scope")


class FailureClassHintTests(unittest.TestCase):

    # NOTE: do NOT name this helper ``_outcome`` — ``unittest.TestCase``
    # already binds ``self._outcome`` to its internal ``_Outcome``
    # bookkeeping object, and a same-named method would shadow it
    # silently and break the unittest runner ("'_Outcome' object is not
    # callable").
    def _make_outcome(self, **overrides) -> ProcessOutcome:
        base = dict(
            pid=1,
            exit_code=0,
            started_at_utc="2026-06-16T00:00:00Z",
            ended_at_utc="2026-06-16T00:00:01Z",
            event_count=1,
            result_event_count=1,
            malformed_event_count=0,
            last_event_at_utc="2026-06-16T00:00:01Z",
            final_result=None,
            final_result_error=None,
            stream_truncated=False,
            stderr_bytes=0,
            termination_reason="exited",
        )
        base.update(overrides)
        return ProcessOutcome(**base)

    def test_turn_limit_subtype_maps_to_turn_limit_reached(self):
        for sub in TURN_LIMIT_RESULT_SUBTYPES:
            outcome = self._make_outcome(
                final_result={"subtype": sub},
                termination_reason="exited",
            )
            self.assertEqual(
                hint_failure_class_from_outcome(outcome),
                "turn_limit_reached",
            )

    def test_interrupt_termination_maps_to_interrupted_resumable(self):
        outcome = self._make_outcome(termination_reason="interrupted")
        self.assertEqual(
            hint_failure_class_from_outcome(outcome),
            "interrupted_resumable",
        )

    def test_clean_outcome_returns_none(self):
        outcome = self._make_outcome(final_result={"status": "complete"})
        self.assertIsNone(hint_failure_class_from_outcome(outcome))

    def test_outer_subtype_recovered_from_final_result_error_b4_regression(self):
        # Phase B4 real-acceptance evidence (Run 2 first invocation): the
        # real Claude CLI emits ``result: null`` with the OUTER frame
        # carrying ``subtype="error_max_turns"``. The validator rejects
        # the null payload on type, so ``final_result is None``, but the
        # adapter preserves the outer subtype on ``final_result_error``
        # so the hint helper can still map it onto the resumable
        # ``turn_limit_reached`` class via its error-text branch.
        outcome = self._make_outcome(
            exit_code=1,
            final_result=None,
            final_result_error=(
                "structured_result_invalid: structured result must be a "
                "JSON object, got NoneType "
                "[result_event_subtype=error_max_turns]"
            ),
            termination_reason="non_zero_exit",
        )
        self.assertEqual(
            hint_failure_class_from_outcome(outcome),
            "turn_limit_reached",
        )

    def test_unknown_outer_subtype_does_not_promote_b4_regression(self):
        # Fail-closed: an outer subtype outside the documented vocabulary
        # must NOT receive a resumable failure class even though it was
        # preserved on ``final_result_error``.
        outcome = self._make_outcome(
            exit_code=1,
            final_result=None,
            final_result_error=(
                "structured_result_invalid: structured result must be a "
                "JSON object, got NoneType "
                "[result_event_subtype=error_unknown_future]"
            ),
            termination_reason="non_zero_exit",
        )
        self.assertIsNone(hint_failure_class_from_outcome(outcome))


class StreamOuterSubtypePreservationTests(unittest.TestCase):
    """Phase B4 — the outer ``result`` event subtype is preserved on
    ``final_result_error`` even when the structured payload is missing
    or invalid, so the controller's failure-class hint can still map
    ``error_max_turns`` onto ``turn_limit_reached`` fail-closed."""

    def _drive(
        self, *, outer_event: dict, exit_code: int,
    ) -> ProcessOutcome:
        # Build a fake Popen that yields exactly one stream-json line
        # (the outer result event) on stdout and exits non-zero, then
        # invoke ``run_claude_subprocess`` against an Attempt directory.
        from io import BytesIO

        class _FakeProc:
            def __init__(self, line: bytes, code: int) -> None:
                self.pid = 4242
                self.stdout = BytesIO(line)
                self.stderr = BytesIO(b"")
                self.returncode = code

            def wait(self, timeout: float | None = None) -> int:
                return self.returncode

            def kill(self) -> None:  # pragma: no cover - not used here
                pass

        line = (json.dumps(outer_event) + "\n").encode("utf-8")

        def factory(*args, **kwargs):  # noqa: ANN001
            return _FakeProc(line, exit_code)

        with tempfile.TemporaryDirectory() as tmp:
            attempt_dir = (
                Path(tmp) / ".wiki_runs" / "RUN-B4" / "executor" / "A"
            )
            attempt_dir.mkdir(parents=True)
            return run_claude_subprocess(
                argv=["fake-claude", "-p", "x"],
                attempt_dir=attempt_dir,
                popen_factory=factory,
            )

    def test_null_result_with_error_max_turns_preserves_subtype(self):
        # Real B4 Run 2 first-call shape: outer subtype carries the
        # failure signal; inner ``result`` is null.
        outer = {
            "type": "result",
            "subtype": "error_max_turns",
            "is_error": True,
            "result": None,
            "terminal_reason": "max_turns",
        }
        outcome = self._drive(outer_event=outer, exit_code=1)
        self.assertEqual(outcome.exit_code, 1)
        self.assertEqual(outcome.result_event_count, 1)
        self.assertIsNone(outcome.final_result)
        # The outer subtype must be visible on ``final_result_error`` so
        # the hint helper can map it via the documented error-text path.
        self.assertIsNotNone(outcome.final_result_error)
        self.assertIn("error_max_turns", outcome.final_result_error)
        # End-to-end: the hint helper still returns turn_limit_reached.
        self.assertEqual(
            hint_failure_class_from_outcome(outcome),
            "turn_limit_reached",
        )

    def test_unknown_outer_subtype_with_invalid_payload_stays_unmapped(self):
        # Fail-closed: an outer subtype outside the documented vocabulary
        # is preserved on the error string for audit but does NOT receive
        # a resumable failure class.
        outer = {
            "type": "result",
            "subtype": "error_unknown_future",
            "is_error": True,
            "result": None,
        }
        outcome = self._drive(outer_event=outer, exit_code=1)
        self.assertIsNone(outcome.final_result)
        self.assertIsNotNone(outcome.final_result_error)
        self.assertIn(
            "error_unknown_future", outcome.final_result_error,
        )
        self.assertIsNone(hint_failure_class_from_outcome(outcome))


class CommandArtifactDigestTests(unittest.TestCase):
    """``write_command_artifact`` records the canonical identity digest."""

    def test_command_artifact_carries_identity_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            attempt_dir = tmp_p / ".wiki_runs" / "RUN-D" / "executor" / "A"
            attempt_dir.mkdir(parents=True)
            ident = build_invocation_identity(
                **{**_b3_identity(), "run_id": "RUN-D"}
            )
            target = write_command_artifact(
                attempt_dir,
                argv=["claude", "-p", "x"],
                invocation_identity=ident,
            )
            doc = json.loads(target.read_text(encoding="utf-8"))
            self.assertIn("invocation_identity_digest", doc)
            self.assertEqual(
                doc["invocation_identity_digest"],
                compute_identity_digest(ident),
            )
            # Reading via the read helper round-trips the same identity.
            persisted = read_command_artifact(attempt_dir)
            self.assertEqual(persisted["invocation_identity"], ident)

    def test_read_command_artifact_missing_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / ".wiki_runs" / "RUN-NO" / "executor" / "A"
            d.mkdir(parents=True)
            with self.assertRaises(AdapterError) as cm:
                read_command_artifact(d)
            self.assertEqual(cm.exception.code, "command_artifact_missing")


class B3SchemaSurfaceTests(unittest.TestCase):
    """Schema additions for B3 are present and additive."""

    def test_attempt_schema_v1_v2_still_accepted(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_attempt.schema.json").read_text(
                encoding="utf-8",
            )
        )
        sv = schema["properties"]["schema_version"]
        self.assertEqual(sorted(sv["enum"]), [1, 2])

    def test_result_schema_carries_git_observation_block(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_result.schema.json").read_text(
                encoding="utf-8",
            )
        )
        self.assertIn("claude_git_observation", schema["properties"])
        self.assertIn("claude_scope_check", schema["properties"])
        # Both blocks remain optional.
        self.assertNotIn("claude_git_observation", schema["required"])
        self.assertNotIn("claude_scope_check", schema["required"])


# ---------------------------------------------------------------------------
# Phase B5 (PR #36) — control-plane fail-closed helpers.
# ---------------------------------------------------------------------------

from tools.executor_adapters import (  # noqa: E402
    INCIDENTS_SUBDIR_NAME,
    PRODUCTION_INVOCATION_IDENTITY_FIELDS,
    assert_production_identity_complete,
    compute_control_plane_snapshot,
    read_and_verify_task_packet,
    verify_clean_worktree,
    verify_control_plane_isolated,
    verify_control_plane_snapshot,
    verify_cwd_matches_worktree,
    verify_head_at_commit,
    verify_repository_root_realpath,
    write_run_level_incident_receipt,
)


def _b5_full_identity(**overrides: object) -> dict[str, object]:
    """Return a full Phase B5 identity dict (17 fields)."""
    base = {
        "run_id": "RUN-B5",
        "attempt_id": "A0",
        "executor_id": "claude_cli",
        "session_id": "00000000-0000-0000-0000-000000000001",
        "manifest_sha256": "0" * 64,
        "task_packet_sha256": "1" * 64,
        "worktree_realpath": "/tmp/wt",
        "repository_root_realpath": "/tmp/wt",
        "base_commit": "deadbeef" * 5,
        "allowed_write_paths": ["only/me.md"],
        "tools_profile": ["Read", "Edit", "Glob", "Grep"],
        "disallowed_tools": ["Bash"],
        "permission_profile": "acceptEdits",
        "strict_mcp_config": True,
        "model_selection": None,
        "max_turns": 8,
        "effective_prompt_sha256": "1" * 64,
    }
    base.update(overrides)
    return base


class _StubGitRunner:
    """Minimal Git runner shim that records calls and replays a plan."""

    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def __call__(self, args, repo_root):
        self.calls.append((tuple(args), str(repo_root)))
        from collections import namedtuple
        if not self.plan:
            return namedtuple("_R", ["exit_code", "stdout", "stderr"])(
                0, "", "",
            )
        head = self.plan[0]
        if len(self.plan) > 1:
            self.plan = self.plan[1:]
        return head


def _runner_result(exit_code=0, stdout="", stderr=""):
    from collections import namedtuple
    return namedtuple("_R", ["exit_code", "stdout", "stderr"])(
        exit_code, stdout, stderr,
    )


class B5IdentityCompletenessTests(unittest.TestCase):
    def test_production_fields_includes_effective_prompt(self):
        self.assertIn(
            "effective_prompt_sha256",
            PRODUCTION_INVOCATION_IDENTITY_FIELDS,
        )

    def test_complete_identity_passes(self):
        # Should not raise.
        assert_production_identity_complete(_b5_full_identity())

    def test_missing_effective_prompt_rejected(self):
        ident = _b5_full_identity()
        del ident["effective_prompt_sha256"]
        with self.assertRaises(AdapterError) as ctx:
            assert_production_identity_complete(ident)
        self.assertEqual(ctx.exception.code, "invocation_identity_incomplete")

    def test_missing_base_commit_rejected(self):
        ident = _b5_full_identity()
        del ident["base_commit"]
        with self.assertRaises(AdapterError) as ctx:
            assert_production_identity_complete(ident)
        self.assertEqual(ctx.exception.code, "invocation_identity_incomplete")

    def test_non_mapping_rejected(self):
        with self.assertRaises(AdapterError) as ctx:
            assert_production_identity_complete("not-a-dict")
        self.assertEqual(ctx.exception.code, "invocation_identity_incomplete")

    def test_build_invocation_identity_includes_effective_when_supplied(self):
        from tools.executor_adapters import build_invocation_identity
        ident = build_invocation_identity(
            run_id="r", attempt_id="a", executor_id="claude_cli",
            session_id="00000000-0000-0000-0000-000000000001",
            manifest_sha256="0" * 64,
            task_packet_sha256="1" * 64,
            worktree_realpath="/tmp/wt",
            repository_root_realpath="/tmp/wt",
            base_commit="d" * 40,
            allowed_write_paths=["a.md"],
            max_turns=5,
            effective_prompt_sha256="2" * 64,
        )
        self.assertEqual(ident["effective_prompt_sha256"], "2" * 64)

    def test_build_invocation_identity_omits_effective_when_none(self):
        from tools.executor_adapters import build_invocation_identity
        ident = build_invocation_identity(
            run_id="r", attempt_id="a", executor_id="claude_cli",
            session_id="00000000-0000-0000-0000-000000000001",
            manifest_sha256="0" * 64,
            task_packet_sha256="1" * 64,
            worktree_realpath="/tmp/wt",
            repository_root_realpath="/tmp/wt",
            base_commit="d" * 40,
            allowed_write_paths=["a.md"],
            max_turns=5,
        )
        self.assertNotIn("effective_prompt_sha256", ident)

    def test_build_invocation_identity_rejects_invalid_effective_digest(self):
        from tools.executor_adapters import build_invocation_identity
        with self.assertRaises(AdapterError) as ctx:
            build_invocation_identity(
                run_id="r", attempt_id="a", executor_id="claude_cli",
                session_id="00000000-0000-0000-0000-000000000001",
                manifest_sha256="0" * 64,
                task_packet_sha256="1" * 64,
                worktree_realpath="/tmp/wt",
                repository_root_realpath="/tmp/wt",
                base_commit="d" * 40,
                allowed_write_paths=["a.md"],
                max_turns=5,
                effective_prompt_sha256="not-a-sha",
            )
        self.assertEqual(ctx.exception.code, "invocation_identity_invalid")


class B5CwdAndRepoRootTests(unittest.TestCase):
    def test_cwd_matches_worktree_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            wt_real = os.path.realpath(str(wt)).replace("\\", "/")
            verify_cwd_matches_worktree(wt, wt_real)  # no raise

    def test_cwd_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp) / "a"
            other = Path(tmp) / "b"
            wt.mkdir()
            other.mkdir()
            other_real = os.path.realpath(str(other)).replace("\\", "/")
            with self.assertRaises(AdapterError) as ctx:
                verify_cwd_matches_worktree(wt, other_real)
            self.assertEqual(ctx.exception.code, "cwd_worktree_mismatch")

    def test_cwd_none_rejected(self):
        with self.assertRaises(AdapterError) as ctx:
            verify_cwd_matches_worktree(None, "/tmp/wt")
        self.assertEqual(ctx.exception.code, "cwd_worktree_mismatch")

    def test_repository_root_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            r1 = Path(tmp) / "r1"
            r2 = Path(tmp) / "r2"
            r1.mkdir()
            r2.mkdir()
            r2_real = os.path.realpath(str(r2)).replace("\\", "/")
            with self.assertRaises(AdapterError) as ctx:
                verify_repository_root_realpath(r1, r2_real)
            self.assertEqual(ctx.exception.code, "repository_root_drift")


class B5GitBaselineTests(unittest.TestCase):
    def test_head_at_commit_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = _StubGitRunner([_runner_result(0, "abc123\n", "")])
            verify_head_at_commit(tmp, "abc123", git_runner=stub)
            # Verify the call targeted the candidate dir.
            self.assertEqual(stub.calls[0][0][0], "rev-parse")

    def test_head_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = _StubGitRunner([_runner_result(0, "deadbeef\n", "")])
            with self.assertRaises(AdapterError) as ctx:
                verify_head_at_commit(tmp, "abc123", git_runner=stub)
            self.assertEqual(ctx.exception.code, "head_drift")

    def test_head_git_failure_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = _StubGitRunner([_runner_result(128, "", "fatal")])
            with self.assertRaises(AdapterError) as ctx:
                verify_head_at_commit(tmp, "abc", git_runner=stub)
            self.assertEqual(ctx.exception.code, "git_state_unavailable")

    def test_clean_worktree_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = _StubGitRunner([_runner_result(0, "", "")])
            entries = verify_clean_worktree(tmp, git_runner=stub)
            self.assertEqual(entries, [])

    def test_dirty_worktree_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            # `git status --porcelain=v1 -z`: " M file.md\0"
            stub = _StubGitRunner(
                [_runner_result(0, " M file.md\0", "")],
            )
            with self.assertRaises(AdapterError) as ctx:
                verify_clean_worktree(tmp, git_runner=stub)
            self.assertEqual(ctx.exception.code, "worktree_dirty")

    def test_status_failure_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = _StubGitRunner([_runner_result(128, "", "fatal")])
            with self.assertRaises(AdapterError) as ctx:
                verify_clean_worktree(tmp, git_runner=stub)
            self.assertEqual(ctx.exception.code, "git_state_unavailable")


class B5ControlPlaneIsolationTests(unittest.TestCase):
    def test_isolated_paths_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp) / "wt"
            ctrl = Path(tmp) / "ctrl"
            wt.mkdir()
            ctrl.mkdir()
            wt_real = os.path.realpath(str(wt)).replace("\\", "/")
            resolved = verify_control_plane_isolated(
                candidate_worktree_realpath=wt_real,
                paths={
                    "manifest_path": ctrl / "run.json",
                    "task_packet_path": ctrl / "task_packet.md",
                    "attempt_dir": ctrl / "exec" / "A0",
                },
            )
            self.assertEqual(set(resolved.keys()), {
                "manifest_path", "task_packet_path", "attempt_dir",
            })

    def test_path_inside_worktree_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp) / "wt"
            wt.mkdir()
            wt_real = os.path.realpath(str(wt)).replace("\\", "/")
            with self.assertRaises(AdapterError) as ctx:
                verify_control_plane_isolated(
                    candidate_worktree_realpath=wt_real,
                    paths={
                        "manifest_path": wt / "run.json",
                    },
                )
            self.assertEqual(
                ctx.exception.code, "control_plane_not_isolated",
            )

    def test_symlink_into_worktree_rejected(self):
        # Create a control-plane file that is a symlink whose target lives
        # inside the candidate worktree. Realpath collapses the link, so
        # the isolation check still rejects it.
        if sys.platform.startswith("win"):
            self.skipTest("symlink creation often unprivileged on Windows CI")
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp) / "wt"
            wt.mkdir()
            outside = Path(tmp) / "ctrl"
            outside.mkdir()
            target_inside_wt = wt / "secret.txt"
            target_inside_wt.write_text("x")
            link_outside = outside / "manifest.json"
            os.symlink(str(target_inside_wt), str(link_outside))
            wt_real = os.path.realpath(str(wt)).replace("\\", "/")
            with self.assertRaises(AdapterError) as ctx:
                verify_control_plane_isolated(
                    candidate_worktree_realpath=wt_real,
                    paths={"manifest_path": link_outside},
                )
            self.assertEqual(
                ctx.exception.code, "control_plane_not_isolated",
            )

    def test_none_path_rejected(self):
        with self.assertRaises(AdapterError) as ctx:
            verify_control_plane_isolated(
                candidate_worktree_realpath="/tmp/wt",
                paths={"manifest_path": None},
            )
        self.assertEqual(ctx.exception.code, "control_plane_not_isolated")


class B5ControlPlaneSnapshotTests(unittest.TestCase):
    def test_snapshot_records_present_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "manifest.json"
            f.write_bytes(b"hello")
            snap = compute_control_plane_snapshot({"manifest_path": f})
            entry = snap["manifest_path"]
            self.assertTrue(entry["present"])
            self.assertEqual(
                entry["sha256"], hashlib.sha256(b"hello").hexdigest(),
            )
            self.assertEqual(entry["size"], 5)

    def test_snapshot_records_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "process.json"
            snap = compute_control_plane_snapshot({"process_artifact": f})
            self.assertFalse(snap["process_artifact"]["present"])
            self.assertIsNone(snap["process_artifact"]["sha256"])

    def test_snapshot_drift_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "manifest.json"
            f.write_bytes(b"v1")
            pre = compute_control_plane_snapshot({"manifest": f})
            f.write_bytes(b"v2")
            drift = verify_control_plane_snapshot(
                pre, paths={"manifest": f},
            )
            self.assertIn("manifest", drift)
            self.assertEqual(drift["manifest"]["reason"], "digest")

    def test_snapshot_drift_appeared(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "process.json"
            pre = compute_control_plane_snapshot({"p": f})
            f.write_bytes(b"x")
            drift = verify_control_plane_snapshot(pre, paths={"p": f})
            self.assertEqual(drift["p"]["reason"], "appeared")

    def test_snapshot_drift_disappeared(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "manifest.json"
            f.write_bytes(b"x")
            pre = compute_control_plane_snapshot({"m": f})
            f.unlink()
            drift = verify_control_plane_snapshot(pre, paths={"m": f})
            self.assertEqual(drift["m"]["reason"], "disappeared")

    def test_snapshot_no_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "manifest.json"
            f.write_bytes(b"v1")
            pre = compute_control_plane_snapshot({"m": f})
            drift = verify_control_plane_snapshot(pre, paths={"m": f})
            self.assertEqual(drift, {})


class B5TaskPacketBindingTests(unittest.TestCase):
    def test_packet_digest_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "task_packet.md"
            f.write_bytes(b"hello world\n")
            digest = hashlib.sha256(b"hello world\n").hexdigest()
            data = read_and_verify_task_packet(f, digest)
            self.assertEqual(data, b"hello world\n")

    def test_packet_digest_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "task_packet.md"
            f.write_bytes(b"hello world\n")
            with self.assertRaises(AdapterError) as ctx:
                read_and_verify_task_packet(f, "0" * 64)
            self.assertEqual(
                ctx.exception.code, "task_packet_digest_mismatch",
            )

    def test_packet_missing_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "missing.md"
            with self.assertRaises(AdapterError) as ctx:
                read_and_verify_task_packet(f, "0" * 64)
            self.assertEqual(ctx.exception.code, "task_packet_unreadable")

    def test_packet_invalid_expected_digest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "task_packet.md"
            f.write_bytes(b"x")
            with self.assertRaises(AdapterError) as ctx:
                read_and_verify_task_packet(f, "not-a-sha")
            self.assertEqual(
                ctx.exception.code, "task_packet_digest_mismatch",
            )


class B5IncidentReceiptTests(unittest.TestCase):
    """Phase B5 (PR #36, ChatGPT-review-fix): receipts live at the Run level."""

    def test_receipt_written_at_run_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / ".wiki_runs" / "RUN-X"
            run_dir.mkdir(parents=True)
            drift = {
                "manifest_path": {
                    "pre": {"present": True, "sha256": "a" * 64},
                    "post": {"present": True, "sha256": "b" * 64},
                    "reason": "digest",
                }
            }
            path = write_run_level_incident_receipt(
                run_dir=run_dir, attempt_id="A0", drift=drift,
                attempt_state_drifted=False,
            )
            # Receipt path must be <run_dir>/executor_incidents/A0.json.
            self.assertEqual(path.parent.name, INCIDENTS_SUBDIR_NAME)
            self.assertEqual(path.name, "A0.json")
            self.assertEqual(path.parent.parent, run_dir)
            body = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                body["failure_class"], "control_plane_violation",
            )
            self.assertEqual(body["attempt_id"], "A0")
            self.assertFalse(body["attempt_state_drifted"])
            self.assertIn("manifest_path", body["drift"])

    def test_receipt_records_attempt_state_drift_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / ".wiki_runs" / "RUN-X"
            run_dir.mkdir(parents=True)
            drift = {
                "attempt_state": {
                    "pre": {"present": True, "sha256": "a" * 64},
                    "post": {"present": True, "sha256": "b" * 64},
                    "reason": "digest",
                }
            }
            path = write_run_level_incident_receipt(
                run_dir=run_dir, attempt_id="A0", drift=drift,
                attempt_state_drifted=True,
            )
            body = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(body["attempt_state_drifted"])

    def test_receipt_rejects_other_failure_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / ".wiki_runs" / "RUN-X"
            run_dir.mkdir(parents=True)
            with self.assertRaises(AdapterError):
                write_run_level_incident_receipt(
                    run_dir=run_dir, attempt_id="A0",
                    drift={}, failure_class="protocol_failure",
                )

    def test_receipt_does_not_record_secret_fields(self):
        # The receipt body MUST not carry file bodies, env values,
        # auth tokens, prompts, or stderr — only digests + sizes.
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / ".wiki_runs" / "RUN-X"
            run_dir.mkdir(parents=True)
            drift = {
                "task_packet_path": {
                    "pre": {"present": True, "sha256": "1" * 64,
                             "size": 100},
                    "post": {"present": True, "sha256": "2" * 64,
                             "size": 200},
                    "reason": "digest",
                }
            }
            path = write_run_level_incident_receipt(
                run_dir=run_dir, attempt_id="A0", drift=drift,
            )
            text = path.read_text(encoding="utf-8")
            # Defensive: ensure no obvious secret-shape strings leak.
            for forbidden in (
                "ANTHROPIC_API_KEY", "sk-ant-", "Bearer ",
                "/home/", "/Users/", "C:\\\\LocalUser\\\\",
            ):
                self.assertNotIn(forbidden, text, forbidden)


class B5PermittedFilesTests(unittest.TestCase):
    """B5 ChatGPT-review-fix: receipt is NOT in PERMITTED_ATTEMPT_FILES."""

    def test_attempt_dir_permitted_files_unchanged(self):
        from tools.executor_adapters import PERMITTED_ATTEMPT_FILES
        # The B5 receipt MUST NOT be added to PERMITTED_ATTEMPT_FILES;
        # tampered Attempt directories cannot regain "clean" status by
        # carrying an incident receipt.
        self.assertNotIn(
            "control_violation.json", PERMITTED_ATTEMPT_FILES,
        )
        # The original B2 set is preserved.
        self.assertEqual(
            PERMITTED_ATTEMPT_FILES,
            frozenset({
                "attempt.json", "command.json", "process.json",
                "events.jsonl", "stderr.log",
            }),
        )


class B5SchemaSurfaceTests(unittest.TestCase):
    def test_attempt_failure_class_enum_includes_b5(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_attempt.schema.json").read_text(
                encoding="utf-8",
            )
        )
        enum = schema["properties"]["failure_class"]["enum"]
        self.assertIn("git_observation_failed", enum)
        self.assertIn("control_plane_violation", enum)

    def test_result_git_observation_has_observation_complete(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_result.schema.json").read_text(
                encoding="utf-8",
            )
        )
        props = schema["properties"]["claude_git_observation"]["properties"]
        self.assertIn("observation_complete", props)
        self.assertEqual(props["observation_complete"]["type"], "boolean")
        self.assertIn("observation_target", props)

    def test_result_scope_check_has_scope_status_enum(self):
        schema = json.loads(
            (ROOT / "schemas" / "executor_result.schema.json").read_text(
                encoding="utf-8",
            )
        )
        props = schema["properties"]["claude_scope_check"]["properties"]
        self.assertIn("scope_status", props)
        self.assertEqual(
            sorted(props["scope_status"]["enum"]),
            ["indeterminate", "pass", "violation"],
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
