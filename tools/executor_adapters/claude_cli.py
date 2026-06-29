"""Claude CLI Adapter v1 — pure contract, deterministic preflight, and B2 stream capture.

Phase B1 scope (frozen):

* Define the Claude CLI Adapter as a *pure*, *testable* contract layer.
* Resolve and check the local Claude executable, capture its version,
  validate authentication, and digest the Run Manifest / Task Packet.
* Construct a deterministic ``subprocess`` argument vector
  WITHOUT actually launching it. B1 never spawns a task model.
* Enforce that caller-supplied parameters cannot override the
  adapter-owned security profile (tools, MCP, permission mode, session
  ID, worktree).
* Surface every rejection as an :class:`AdapterError` with a structured
  ``code`` so the eventual Controller integration in B2 can fail closed
  with the same error vocabulary used elsewhere in this repository.

Phase B2 additions (this PR):

* :func:`run_claude_subprocess` — launch the Claude-compatible argv
  with ``shell=False``, copy stdout JSONL byte-for-byte to a target
  ``events.jsonl`` while parsing every line independently, copy stderr
  byte-for-byte to ``stderr.log`` (never mixed into the JSONL), and
  return a frozen :class:`ProcessOutcome`.
* :func:`validate_structured_result` — verify the candidate's final
  ``stream-json`` ``result`` event carries the minimal Executor Result
  shape required by §12 of the Phase B Goal Execution Index.
* :func:`write_command_artifact` / :func:`write_process_artifact` —
  persist ``command.json`` and ``process.json`` next to the Attempt
  state with redacted argv / immutable invocation identity / observed
  process metadata. Both helpers reuse the controller's atomic write +
  containment-check primitives so a malicious symlink or junction
  cannot redirect a write outside the Attempt directory.
* :func:`classify_termination_reason` — map (exit_code, parse counts)
  onto the controller-observed termination_reason vocabulary used by
  the Attempt state machine.

This module is intentionally dependency-free. It imports only the Python
standard library and :mod:`tools.wiki_executor`'s pure path-normalisation
helpers, so it works under CPython 3.11+ without third-party packages.

Phase B2 *intentionally* keeps the following out of this module:

* Resume identity binding, immutable invocation persistence beyond the
  command.json snapshot, and Git-observed scope checking — those land
  in B3.
* Real Claude acceptance audits — those land in B4.

The fake executor backend in :mod:`tools.wiki_executor` is unaffected
by this module. Existing schema-v1 Attempt records and v1/v2 Result
records remain valid forever; the schema upgrade to v3 is additive
(an optional ``claude_structured_output`` and ``claude_process_observation``
block) and never silently rewrites old records.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# Re-use the path-normalisation helpers and error code style from
# wiki_executor — they are pure and dependency-free, so importing them
# does not pull a real-model backend into this module.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - import-time path
    sys.path.insert(0, str(ROOT))

from tools.wiki_executor import (  # noqa: E402  (path-fixed import)
    _assert_path_under,
    _atomic_write_text,
    _serialize_state,
    normalize_relative_path,
    normalize_relative_path_list,
)


# ---------------------------------------------------------------------------
# Constants — adapter-owned, NOT caller-overridable
# ---------------------------------------------------------------------------

ADAPTER_PROTOCOL_VERSION: str = "v1"

# Frozen edit-only tool profile per §10 of the Phase B index. Bash is
# explicitly disallowed so the model cannot commit, push, switch
# branches, install dependencies, or invoke network tools. The Bash-out
# guarantee comes from FROZEN_TOOLS_PROFILE / FROZEN_DISALLOWED_TOOLS,
# NOT from the permission-mode value: real `claude --help` only
# enumerates {acceptEdits, auto, bypassPermissions, default, dontAsk,
# plan}, so the persisted/argv permission_profile is the most
# conservative locally-supported mode that still lets the model write
# allowed files. Caller cannot override either.
FROZEN_TOOLS_PROFILE: tuple[str, ...] = ("Read", "Edit", "Glob", "Grep")
FROZEN_DISALLOWED_TOOLS: tuple[str, ...] = ("Bash",)
FROZEN_PERMISSION_PROFILE: str = "acceptEdits"
FROZEN_OUTPUT_FORMAT: str = "stream-json"
FROZEN_AUTH_STATUS: str = "authenticated"

# Acceptable Run Manifest schema versions for B1. v2 and v3 are the
# current generator outputs; v1 is rejected because it predates the
# governance lifecycle Phase B depends on.
ACCEPTED_MANIFEST_SCHEMA_VERSIONS: frozenset[int] = frozenset({2, 3})

# Lowercase RFC 4122 UUID. The adapter never mints session IDs on the
# caller's behalf; the Controller hands one in and the adapter validates
# its shape.
UUID_RE: re.Pattern[str] = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")

# Caller cannot override any of these; supplying them surfaces a
# fail-closed AdapterError so a misconfigured Task Packet cannot widen
# the security profile silently.
FORBIDDEN_OVERRIDE_KEYS: frozenset[str] = frozenset({
    "tools",
    "tools_profile",
    "mcp",
    "mcp_config",
    "strict_mcp_config",
    "permission_mode",
    "permission_profile",
    "session_id",
    "worktree",
    "worktree_path",
    "output_format",
    "executable_path",
})


class AdapterError(Exception):
    """Raised by the Claude CLI Adapter on any deterministic rejection.

    Mirrors the structured-code style of
    :class:`tools.wiki_executor.AttemptStateError`: the CLI surface (when
    plumbed in by B2) emits a single ``Error: <code>: <message>`` line
    without leaking a traceback. Tests assert on ``code`` rather than on
    free-form messages.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Pure helpers — file digests, command vector, redaction
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path | str) -> str:
    """Return the lowercase hex SHA-256 of the file at ``path``.

    Reads the bytes verbatim, in 64 KiB chunks, so the digest is
    deterministic across platforms regardless of newline policy. The
    Run Manifest and Task Packet are both small enough that this is
    effectively constant-time.
    """
    p = Path(path)
    if not p.is_file():
        raise AdapterError(
            "file_not_found", f"file does not exist: {p}"
        )
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def redact_command_vector(argv: Sequence[str]) -> list[str]:
    """Return a list-copy of ``argv`` suitable for audit logging.

    By construction the adapter never embeds an authentication token or
    secret env value in the argv (auth is handled out-of-band by the
    Claude CLI itself). This helper still walks the list and replaces
    any element matching a high-entropy hex/JWT-shaped substring with a
    fixed redaction marker, so future B2/B3 code that may inadvertently
    pass extra context cannot regress the invariant. For B1, the output
    is identical to a plain copy of ``argv``.
    """
    redacted: list[str] = []
    for token in argv:
        if not isinstance(token, str):
            raise AdapterError(
                "command_vector_invalid",
                f"command vector must contain only str entries, got "
                f"{type(token).__name__}",
            )
        if _looks_like_secret(token):
            redacted.append("<redacted>")
        else:
            redacted.append(token)
    return redacted


def _looks_like_secret(token: str) -> bool:
    """Heuristic: is ``token`` plausibly a credential we must redact?

    Conservative on purpose — the adapter never *emits* such tokens, so
    this is purely a defence in depth for future code. Long hex strings
    that are not SHA-256 manifest digests, JWT-shaped triplets, and
    common Anthropic key prefixes count as secrets. UUIDs and SHA-256
    digests do not.
    """
    if SHA256_HEX_RE.match(token):
        return False
    if UUID_RE.match(token):
        return False
    if token.startswith("sk-ant-") or token.startswith("anthropic_"):
        return True
    # JWT-shaped (three dot-separated base64 segments).
    if token.count(".") == 2 and re.fullmatch(
        r"[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+", token,
    ):
        # Avoid false positives on short module-style strings.
        if len(token) >= 64:
            return True
    return False


# ---------------------------------------------------------------------------
# Preflight record and command spec — both immutable
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreflightRecord:
    """Deterministic result of a successful Claude CLI Adapter preflight.

    All fields are populated by :meth:`ClaudeCliAdapter.preflight` after
    every check has passed. The record is hashable and JSON-serialisable
    via :meth:`to_json` so B2 can persist it under
    ``.wiki_runs/<RUN-ID>/executor/<ATTEMPT-ID>/`` as part of the
    invocation identity.
    """

    adapter_protocol_version: str
    executable_path: str
    executable_version: str
    auth_status: str
    auth_exit_code: int
    repository_root: str
    worktree_path: str
    manifest_path: str
    manifest_sha256: str
    task_packet_path: str
    task_packet_sha256: str
    allowed_write_paths: tuple[str, ...]
    session_id: str
    tools_profile: tuple[str, ...]
    permission_profile: str
    max_turns: int
    max_budget_usd: float

    def to_json(self) -> dict[str, Any]:
        """Return a deterministic JSON-serialisable dict for persistence.

        The shape matches the ``claude_adapter_invocation`` block in
        ``schemas/executor_attempt.schema.json``.
        """
        return {
            "adapter_protocol_version": self.adapter_protocol_version,
            "executable_path": self.executable_path,
            "executable_version": self.executable_version,
            "auth_status": self.auth_status,
            "auth_exit_code": self.auth_exit_code,
            "repository_root": self.repository_root,
            "worktree_path": self.worktree_path,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "task_packet_path": self.task_packet_path,
            "task_packet_sha256": self.task_packet_sha256,
            "allowed_write_paths": list(self.allowed_write_paths),
            "session_id": self.session_id,
            "tools_profile": list(self.tools_profile),
            "permission_profile": self.permission_profile,
            "max_turns": self.max_turns,
            "max_budget_usd": self.max_budget_usd,
        }


@dataclass(frozen=True)
class ClaudeCommandSpec:
    """Pure command specification — no process launch in B1.

    The :meth:`argv` method returns the deterministic argument vector
    that the Controller (in B2) will hand to ``subprocess.Popen`` with
    ``shell=False``. The vector is reproducible byte-for-byte from the
    same :class:`PreflightRecord` plus prompt text, which is what the
    "exact command vector snapshot" test pins.
    """

    preflight: PreflightRecord
    prompt: str
    json_schema_path: str | None = None
    resume: bool = False
    extra_env: Mapping[str, str] = field(default_factory=dict)

    def argv(self) -> list[str]:
        return build_command_vector(
            executable_path=self.preflight.executable_path,
            session_id=self.preflight.session_id,
            worktree_path=self.preflight.worktree_path,
            max_turns=self.preflight.max_turns,
            prompt=self.prompt,
            json_schema_path=self.json_schema_path,
            resume=self.resume,
        )

    def env(self) -> dict[str, str]:
        """Return the controller-owned environment for the subprocess.

        ``GIT_TERMINAL_PROMPT=0`` per §10 prevents a hung Git prompt
        from blocking the run. ``extra_env`` is permitted but cannot
        override controller-owned keys.
        """
        out: dict[str, str] = dict(os.environ)
        out["GIT_TERMINAL_PROMPT"] = "0"
        for k, v in self.extra_env.items():
            if k in {"GIT_TERMINAL_PROMPT"}:
                raise AdapterError(
                    "env_override_forbidden",
                    f"environment override of {k!r} is not permitted",
                )
            if not isinstance(k, str) or not isinstance(v, str):
                raise AdapterError(
                    "env_override_invalid",
                    "extra_env keys and values must both be str",
                )
            out[k] = v
        return out


def build_command_vector(
    *,
    executable_path: str,
    session_id: str,
    worktree_path: str,
    max_turns: int,
    prompt: str,
    json_schema_path: str | None = None,
    resume: bool = False,
) -> list[str]:
    """Build the Claude CLI argv deterministically.

    The vector ordering is fixed so the snapshot test in
    ``tests/test_claude_cli_adapter.py`` can pin it. New flags must be
    added in a way that does not change the relative order of existing
    flags, otherwise the snapshot test will catch the drift.

    ``shell=False`` is the only supported invocation mode for the
    Controller in B2 — the vector contains no metacharacters that need
    escaping, and ``-p <prompt>`` is passed as a single argv slot so a
    multi-line prompt cannot be split by the shell.
    """
    if not isinstance(executable_path, str) or not executable_path:
        raise AdapterError(
            "executable_path_invalid",
            "executable_path must be a non-empty string",
        )
    if not UUID_RE.match(session_id):
        raise AdapterError(
            "session_id_invalid",
            f"session_id must be a lowercase RFC 4122 UUID, got "
            f"{session_id!r}",
        )
    if not isinstance(worktree_path, str) or not worktree_path:
        raise AdapterError(
            "worktree_path_invalid",
            "worktree_path must be a non-empty string",
        )
    if (
        isinstance(max_turns, bool)
        or not isinstance(max_turns, int)
        or max_turns < 1
    ):
        raise AdapterError(
            "max_turns_invalid",
            f"max_turns must be a positive int, got {max_turns!r}",
        )
    if not isinstance(prompt, str) or not prompt:
        raise AdapterError(
            "prompt_invalid", "prompt must be a non-empty string",
        )
    argv: list[str] = [
        executable_path,
        "-p", prompt,
        "--output-format", FROZEN_OUTPUT_FORMAT,
        "--verbose",
        "--max-turns", str(max_turns),
    ]
    if resume:
        argv += ["--resume", session_id]
    else:
        argv += ["--session-id", session_id]
    # NOTE — Phase B4 real-acceptance evidence: Claude Code 2.1.178 treats
    # ``--worktree <existing path>`` as a request to *create a new* worktree
    # under that name and exits non-zero with ``Invalid worktree name``.
    # Existing-worktree selection is therefore a Controller-owned concern:
    # ``run_claude_subprocess`` launches the subprocess with ``cwd`` set to
    # the verified worktree realpath, and the immutable invocation identity
    # (recorded via :func:`build_invocation_identity` and persisted inside
    # ``command.json``) still carries the worktree realpath for resume /
    # scope checks. ``worktree_path`` therefore stays a required, validated
    # argument here — the adapter keeps caller override rejection for
    # ``worktree`` / ``worktree_path`` — but it MUST NOT be emitted as an
    # argv flag for the supported CLI in v1.
    argv += [
        "--permission-mode", FROZEN_PERMISSION_PROFILE,
        "--strict-mcp-config",
    ]
    for tool in FROZEN_TOOLS_PROFILE:
        argv += ["--tools", tool]
    for tool in FROZEN_DISALLOWED_TOOLS:
        argv += ["--disallowedTools", tool]
    if json_schema_path is not None:
        if not isinstance(json_schema_path, str) or not json_schema_path:
            raise AdapterError(
                "json_schema_path_invalid",
                "json_schema_path must be a non-empty string",
            )
        argv += ["--json-schema", json_schema_path]
    return argv


# ---------------------------------------------------------------------------
# Default runner / worktree-lister hooks (overridable for testing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RunnerResult:
    """Subset of ``subprocess.CompletedProcess`` the adapter needs.

    Tests inject fakes that produce this shape; the default runner
    converts the real ``subprocess`` result into one of these so the
    adapter never depends on anything else from ``subprocess``.
    """

    exit_code: int
    stdout: str
    stderr: str


Runner = Callable[[Sequence[str]], _RunnerResult]
WorktreeLister = Callable[[Path], list[str]]


def _default_runner(argv: Sequence[str]) -> _RunnerResult:
    """Run ``argv`` with ``shell=False`` and capture text output.

    Used only for preflight subcommands (``--version`` and
    ``auth status``); the task model is never launched here.
    """
    try:
        completed = subprocess.run(
            list(argv),
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise AdapterError(
            "executable_missing",
            f"executable not found while running {argv[0]!r}: {exc}",
        ) from exc
    return _RunnerResult(
        exit_code=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def _default_worktree_lister(repository_root: Path) -> list[str]:
    """Return the realpaths of every Git worktree of ``repository_root``.

    Uses ``git -C <root> worktree list --porcelain`` to enumerate the
    worktree set. Adapter then verifies the candidate worktree path is
    a member of this set.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository_root), "worktree", "list",
             "--porcelain"],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise AdapterError(
            "git_missing", f"git executable not found: {exc}",
        ) from exc
    if completed.returncode != 0:
        raise AdapterError(
            "worktree_query_failed",
            f"git worktree list exited {completed.returncode}: "
            f"{(completed.stderr or '').strip()}",
        )
    paths: list[str] = []
    for line in (completed.stdout or "").splitlines():
        if line.startswith("worktree "):
            paths.append(line[len("worktree "):].strip())
    return paths


# ---------------------------------------------------------------------------
# ClaudeCliAdapter — public class
# ---------------------------------------------------------------------------


class ClaudeCliAdapter:
    """Pure preflight + command construction for the Claude CLI.

    Phase B1 surface:

    * :meth:`preflight` — validate every input and return a
      :class:`PreflightRecord`.
    * :meth:`build_command_spec` — turn a :class:`PreflightRecord` plus
      a prompt into a :class:`ClaudeCommandSpec`. The spec's ``argv``
      is what B2 will eventually launch with ``shell=False``.

    No method on this class spawns a task model. Preflight subprocesses
    are limited to ``<executable> --version`` and
    ``<executable> auth status``; both have deterministic, bounded
    output and never produce model tokens.

    The runner / worktree-lister hooks are dependency-injected so the
    test suite never has to call a real Claude binary.
    """

    def __init__(
        self,
        *,
        executable_path: str | None = None,
        runner: Runner | None = None,
        worktree_lister: WorktreeLister | None = None,
    ) -> None:
        self._explicit_executable = executable_path
        self._runner: Runner = runner or _default_runner
        self._worktree_lister: WorktreeLister = (
            worktree_lister or _default_worktree_lister
        )

    # -- executable resolution ------------------------------------------------

    def _resolve_executable(self) -> str:
        if self._explicit_executable:
            p = self._explicit_executable
            if not Path(p).exists():
                raise AdapterError(
                    "executable_missing",
                    f"executable does not exist at {p!r}",
                )
            return os.path.realpath(p)
        which = shutil.which("claude")
        if which is None:
            raise AdapterError(
                "executable_missing",
                "could not locate 'claude' on PATH; supply executable_path",
            )
        return os.path.realpath(which)

    # -- preflight subcommands ------------------------------------------------

    def _capture_version(self, executable_path: str) -> str:
        result = self._runner([executable_path, "--version"])
        if result.exit_code != 0:
            raise AdapterError(
                "version_capture_failed",
                f"`{executable_path} --version` exited "
                f"{result.exit_code}: {result.stderr.strip()}",
            )
        version = (result.stdout or "").strip()
        if not version:
            raise AdapterError(
                "version_capture_empty",
                f"`{executable_path} --version` produced empty output",
            )
        return version

    def _check_auth(self, executable_path: str) -> tuple[str, int]:
        result = self._runner([executable_path, "auth", "status"])
        if result.exit_code != 0:
            raise AdapterError(
                "auth_failed",
                f"`{executable_path} auth status` exited "
                f"{result.exit_code}: {result.stderr.strip()}",
            )
        body = (result.stdout or "").strip()
        if not body:
            raise AdapterError(
                "auth_malformed",
                "auth status produced empty stdout",
            )
        # auth output may be JSON or a fixed text line; the adapter
        # accepts either as long as the JSON is well-formed when it
        # claims to be JSON. Local `claude auth status` returns a
        # shape like
        #   {"loggedIn": true, "authMethod": "oauth_token", ...}
        # so ``loggedIn: true`` counts as authenticated. Older CLI
        # builds use ``status`` / ``auth_status`` instead, which we
        # also accept for forward/backward compatibility.
        if body.startswith("{") or body.startswith("["):
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as exc:
                raise AdapterError(
                    "auth_malformed",
                    f"auth status JSON is malformed: {exc.msg} "
                    f"(line {exc.lineno})",
                ) from exc
            if not isinstance(payload, dict):
                raise AdapterError(
                    "auth_malformed",
                    "auth status JSON top-level must be an object",
                )
            logged_in = payload.get("loggedIn")
            status = payload.get("status") or payload.get("auth_status")
            if logged_in is True:
                pass  # authenticated per current local CLI shape
            elif logged_in is False:
                raise AdapterError(
                    "auth_failed",
                    "auth status JSON reports loggedIn=false",
                )
            elif status in {"authenticated", "ok", "logged_in"}:
                pass  # authenticated per legacy CLI shape
            elif status is not None:
                raise AdapterError(
                    "auth_failed",
                    f"auth status JSON reports non-authenticated state: "
                    f"{status!r}",
                )
            else:
                raise AdapterError(
                    "auth_malformed",
                    "auth status JSON has neither 'loggedIn' nor "
                    "'status'/'auth_status' field",
                )
        else:
            # Text path: require the literal substring 'authenticated' to
            # avoid false positives on unrelated CLI banners.
            if "authenticated" not in body.lower():
                raise AdapterError(
                    "auth_failed",
                    f"auth status text does not confirm authentication: "
                    f"{body!r}",
                )
        return FROZEN_AUTH_STATUS, result.exit_code

    # -- manifest / packet validation ----------------------------------------

    def _validate_manifest(self, manifest_path: Path) -> dict[str, Any]:
        if not manifest_path.is_file():
            raise AdapterError(
                "manifest_missing",
                f"Run Manifest not found: {manifest_path}",
            )
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise AdapterError(
                "manifest_malformed",
                f"Run Manifest is not valid JSON: {exc.msg} "
                f"(line {exc.lineno})",
            ) from exc
        except UnicodeError as exc:
            raise AdapterError(
                "manifest_malformed",
                f"Run Manifest is not valid UTF-8: {exc}",
            ) from exc
        if not isinstance(data, dict):
            raise AdapterError(
                "manifest_malformed",
                "Run Manifest top-level must be a JSON object",
            )
        sv = data.get("schema_version")
        if (
            isinstance(sv, bool)
            or not isinstance(sv, int)
            or sv not in ACCEPTED_MANIFEST_SCHEMA_VERSIONS
        ):
            raise AdapterError(
                "manifest_schema_unsupported",
                f"Run Manifest schema_version must be one of "
                f"{sorted(ACCEPTED_MANIFEST_SCHEMA_VERSIONS)}, got {sv!r}",
            )
        if "allowed_write_paths" not in data or not isinstance(
            data["allowed_write_paths"], list
        ):
            raise AdapterError(
                "manifest_malformed",
                "Run Manifest is missing 'allowed_write_paths' list",
            )
        return data

    def _validate_task_packet(self, task_packet_path: Path) -> bytes:
        if not task_packet_path.is_file():
            raise AdapterError(
                "task_packet_missing",
                f"Task Packet not found: {task_packet_path}",
            )
        try:
            return task_packet_path.read_bytes()
        except OSError as exc:
            raise AdapterError(
                "task_packet_unreadable",
                f"Task Packet is unreadable: {exc}",
            ) from exc

    # -- worktree identity ----------------------------------------------------

    def _validate_worktree(
        self, repository_root: Path, worktree_path: Path,
    ) -> tuple[str, str]:
        repo_real = Path(os.path.realpath(str(repository_root)))
        wt_real = Path(os.path.realpath(str(worktree_path)))
        if not repo_real.is_dir():
            raise AdapterError(
                "repository_root_invalid",
                f"repository_root is not a directory: {repository_root}",
            )
        if not wt_real.is_dir():
            raise AdapterError(
                "worktree_path_invalid",
                f"worktree_path is not a directory: {worktree_path}",
            )
        # Must be a Git checkout.
        if not (repo_real / ".git").exists():
            raise AdapterError(
                "non_git_repository",
                f"repository_root has no .git entry: {repo_real}",
            )
        registered_raw = self._worktree_lister(repo_real)
        registered = {
            os.path.realpath(p) for p in registered_raw if p
        }
        if str(wt_real) not in registered:
            raise AdapterError(
                "worktree_not_registered",
                f"worktree {wt_real} is not in the repository's worktree "
                f"set: {sorted(registered)}",
            )
        return str(repo_real), str(wt_real)

    # -- override rejection ---------------------------------------------------

    @staticmethod
    def _reject_overrides(overrides: Mapping[str, Any] | None) -> None:
        if overrides is None:
            return
        if not isinstance(overrides, Mapping):
            raise AdapterError(
                "overrides_invalid",
                "overrides must be a mapping if supplied",
            )
        bad = sorted(
            k for k in overrides.keys() if k in FORBIDDEN_OVERRIDE_KEYS
        )
        if bad:
            raise AdapterError(
                "override_forbidden",
                f"caller cannot override adapter-owned keys: {bad}",
            )

    # -- public API -----------------------------------------------------------

    def preflight(
        self,
        *,
        repository_root: Path | str,
        worktree_path: Path | str,
        manifest_path: Path | str,
        task_packet_path: Path | str,
        session_id: str,
        max_turns: int,
        max_budget_usd: float,
        overrides: Mapping[str, Any] | None = None,
    ) -> PreflightRecord:
        """Run every B1 preflight check; return a :class:`PreflightRecord`.

        Order of checks is deliberate: the cheapest, purest validations
        run first so an obviously bad input fails before any subprocess
        is spawned.
        """
        self._reject_overrides(overrides)

        if not UUID_RE.match(session_id or ""):
            raise AdapterError(
                "session_id_invalid",
                f"session_id must be a lowercase RFC 4122 UUID, got "
                f"{session_id!r}",
            )
        if (
            isinstance(max_turns, bool)
            or not isinstance(max_turns, int)
            or max_turns < 1
        ):
            raise AdapterError(
                "max_turns_invalid",
                f"max_turns must be a positive int, got {max_turns!r}",
            )
        if (
            isinstance(max_budget_usd, bool)
            or not isinstance(max_budget_usd, (int, float))
            or max_budget_usd < 0
        ):
            raise AdapterError(
                "max_budget_invalid",
                f"max_budget_usd must be a non-negative number, got "
                f"{max_budget_usd!r}",
            )

        repository_root_p = Path(repository_root)
        worktree_path_p = Path(worktree_path)
        manifest_path_p = Path(manifest_path)
        task_packet_path_p = Path(task_packet_path)

        # Manifest first, because schema/digest is the cheapest reject.
        manifest_data = self._validate_manifest(manifest_path_p)
        manifest_digest = compute_file_sha256(manifest_path_p)

        # Task Packet — read bytes, digest. We do not parse the markdown
        # body in B1; B2/B3 may add structural checks.
        self._validate_task_packet(task_packet_path_p)
        task_packet_digest = compute_file_sha256(task_packet_path_p)

        # Allowed-write paths must normalise cleanly.
        try:
            allowed = normalize_relative_path_list(
                manifest_data["allowed_write_paths"],
                label="manifest.allowed_write_paths",
            )
        except Exception as exc:  # AttemptStateError -> AdapterError
            code = getattr(exc, "code", "allowed_paths_invalid")
            raise AdapterError(
                code, str(getattr(exc, "message", exc)),
            ) from exc

        # Worktree identity — must be a Git checkout under the repo's
        # worktree set. Real subprocess (git worktree list) lives behind
        # the injectable hook.
        repo_root_real, worktree_real = self._validate_worktree(
            repository_root_p, worktree_path_p,
        )

        # Executable resolution and preflight subprocesses last; cheap
        # checks above must pass first so a missing CLI does not mask a
        # broken Manifest.
        executable_path = self._resolve_executable()
        version = self._capture_version(executable_path)
        auth_status, auth_exit = self._check_auth(executable_path)

        return PreflightRecord(
            adapter_protocol_version=ADAPTER_PROTOCOL_VERSION,
            executable_path=executable_path,
            executable_version=version,
            auth_status=auth_status,
            auth_exit_code=auth_exit,
            repository_root=repo_root_real,
            worktree_path=worktree_real,
            manifest_path=str(Path(os.path.realpath(str(manifest_path_p)))),
            manifest_sha256=manifest_digest,
            task_packet_path=str(
                Path(os.path.realpath(str(task_packet_path_p)))
            ),
            task_packet_sha256=task_packet_digest,
            allowed_write_paths=tuple(allowed),
            session_id=session_id,
            tools_profile=tuple(FROZEN_TOOLS_PROFILE),
            permission_profile=FROZEN_PERMISSION_PROFILE,
            max_turns=int(max_turns),
            max_budget_usd=float(max_budget_usd),
        )

    def build_command_spec(
        self,
        *,
        preflight: PreflightRecord,
        prompt: str,
        json_schema_path: str | None = None,
        resume: bool = False,
        extra_env: Mapping[str, str] | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> ClaudeCommandSpec:
        """Construct a :class:`ClaudeCommandSpec` from a preflight record.

        The spec's ``argv()`` is the deterministic argument vector B2
        will hand to ``subprocess.Popen(..., shell=False)``. B1 itself
        never launches anything.
        """
        self._reject_overrides(overrides)
        if not isinstance(preflight, PreflightRecord):
            raise AdapterError(
                "preflight_invalid",
                "preflight must be a PreflightRecord instance",
            )
        return ClaudeCommandSpec(
            preflight=preflight,
            prompt=prompt,
            json_schema_path=json_schema_path,
            resume=resume,
            extra_env=dict(extra_env or {}),
        )


# ---------------------------------------------------------------------------
# Phase B2 — process launch, stream capture, structured-result validation
# ---------------------------------------------------------------------------
#
# The B2 helpers are intentionally written as free functions on top of the
# Adapter / Controller boundary. ``ClaudeCliAdapter`` itself stays pure
# (preflight + command construction); the controller in
# :mod:`tools.wiki_executor` calls these helpers directly so that
# orchestration logic and process I/O live next to each other and the
# Attempt state machine never accidentally pulls a real subprocess.
#
# All artefact writes flow through ``_atomic_write_text`` with the
# Attempt directory as containment root, mirroring §8 of the Executor
# Protocol. A pre-existing or swapped-in symlink/junction inside the
# Attempt directory will raise ``AttemptStateError(code='path_escape')``
# from :mod:`tools.wiki_executor`; the helpers here surface that as
# :class:`AdapterError(code='path_escape')` so the outer error
# vocabulary stays consistent.

# Required top-level keys on the candidate's structured final output.
# Mirrors §12 of the Phase B Goal Execution Index.
REQUIRED_RESULT_KEYS: tuple[str, ...] = (
    "run_id",
    "attempt_id",
    "executor",
    "status",
    "completed_items",
    "pending_items",
    "claimed_modified_files",
    "validations_attempted",
    "unresolved_issues",
    "continuation_hint",
)

# Keys the candidate's structured output must expose as JSON arrays of
# strings. Empty arrays are accepted; ``None`` and other types are not.
RESULT_LIST_KEYS: tuple[str, ...] = (
    "completed_items",
    "pending_items",
    "claimed_modified_files",
    "validations_attempted",
    "unresolved_issues",
)

# Termination-reason vocabulary. Kept in sync with the matching enum in
# ``schemas/executor_result.schema.json``.
TERMINATION_REASONS: frozenset[str] = frozenset({
    "exited",
    "launch_failed",
    "missing_result",
    "malformed_result",
    "schema_invalid_result",
    "duplicate_result",
    "non_zero_exit",
    "interrupted",
})

# Stream-json frame type that carries the candidate's structured final
# output. The convention matches Claude CLI's documented stream-json
# shape: every line is a JSON object with a ``type`` discriminator;
# the final-result object carries ``"type": "result"`` and embeds the
# structured payload under ``"final_result"`` (or, for forward
# compatibility, under ``"result"``).
RESULT_EVENT_TYPE: str = "result"

# Output artefact filenames inside the Attempt directory. Kept as
# constants so the controller and tests reference one source of truth.
EVENTS_FILENAME: str = "events.jsonl"
STDERR_FILENAME: str = "stderr.log"
COMMAND_ARTIFACT_FILENAME: str = "command.json"
PROCESS_ARTIFACT_FILENAME: str = "process.json"

# Phase B5 (PR #36, with ChatGPT review-requested fix): control-plane
# violation receipts live OUTSIDE the Attempt directory. When
# ``attempt.json`` itself has drifted the on-disk Attempt JSON is
# untrusted; writing a receipt next to it would simultaneously trust
# and distrust the Attempt directory. Receipts therefore go to the
# Run-level Controller-owned directory:
#
#   <run_dir>/executor_incidents/<ATTEMPT-ID>.json
#
# The receipt records only the drifted labels plus pre/post SHA-256
# digests / sizes / present flags / failure class / timestamp — never
# file bodies, prompts, env values, auth tokens, or stderr. The Run
# directory itself is never the candidate worktree (Gate 1D enforces
# isolation), so a receipt sitting under ``<run_dir>/`` is by
# construction outside the candidate worktree.
INCIDENTS_SUBDIR_NAME: str = "executor_incidents"

# Files the controller permits inside an Attempt directory. Anything
# else (other than the ``results/`` subdirectory) trips
# :func:`assert_attempt_dir_clean` so a stray write or a pre-existing
# unrecognised file fails the Attempt closed before any subprocess is
# launched. The B5 control-violation receipt is NOT in this set —
# tampered Attempt directories MUST NOT carry receipts that re-grant
# them trust.
PERMITTED_ATTEMPT_FILES: frozenset[str] = frozenset({
    "attempt.json",
    COMMAND_ARTIFACT_FILENAME,
    PROCESS_ARTIFACT_FILENAME,
    EVENTS_FILENAME,
    STDERR_FILENAME,
})
PERMITTED_ATTEMPT_DIRS: frozenset[str] = frozenset({"results"})


@dataclass(frozen=True)
class ParsedEvent:
    """One parsed line from the Claude stdout JSONL stream.

    ``raw`` carries the verbatim line bytes (without the trailing newline)
    so byte-for-byte preservation in ``events.jsonl`` can be cross-checked
    by the test suite. ``payload`` is ``None`` when the line failed to
    parse as JSON; in that case ``error`` carries a short description and
    the stream is treated as malformed by :func:`run_claude_subprocess`.
    """

    index: int
    raw: bytes
    payload: dict[str, Any] | None
    error: str | None


@dataclass(frozen=True)
class ProcessOutcome:
    """Frozen outcome of a single Claude subprocess invocation.

    All counts are derived strictly from observed stdout/stderr; nothing
    here trusts the candidate's natural-language summary. The
    ``final_result`` field is populated only when exactly one well-formed
    ``stream-json`` ``result`` event was seen AND its payload validated
    against :func:`validate_structured_result`.

    ``stream_truncated`` records whether the stdout reader saw a
    non-empty trailing fragment without a terminating newline — that
    line is preserved byte-for-byte in ``events.jsonl`` but NOT counted
    as a parsed event.
    """

    pid: int | None
    exit_code: int
    started_at_utc: str
    ended_at_utc: str
    event_count: int
    result_event_count: int
    malformed_event_count: int
    last_event_at_utc: str | None
    final_result: dict[str, Any] | None
    final_result_error: str | None
    stream_truncated: bool
    stderr_bytes: int
    termination_reason: str
    launch_error: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_structured_payload(event: Mapping[str, Any]) -> Any:
    """Return the structured payload carried by a ``result`` event.

    Accepts ``final_result`` (preferred) or ``result`` for forward
    compatibility with alternative stream-json shapes.

    Phase B4 real-acceptance evidence: Claude Code 2.1.178 emits the
    ``result`` event's structured final output as a *JSON-encoded
    string* whose body is a JSON object (i.e. the candidate's structured
    payload is double-encoded inside the stream-json frame). When the
    extracted value is a string, this helper attempts a single JSON
    decode and returns the decoded object so the downstream validator
    can apply the §12 schema. The decode is fail-closed:

    * malformed JSON strings are returned verbatim as ``str`` so the
      validator rejects them with ``structured_result_invalid``;
    * JSON strings that decode to anything other than an object
      (array, scalar, ``null``) are returned as-is so the validator
      still rejects them on type;
    * arbitrary natural-language strings remain rejected — only a
      string that *parses* as a JSON object is promoted.
    """
    for key in ("final_result", "result"):
        if key in event:
            value = event[key]
            if isinstance(value, str):
                try:
                    decoded = json.loads(value)
                except (ValueError, json.JSONDecodeError):
                    # Malformed JSON / plain natural-language text: hand
                    # the raw string to the validator so it fails closed
                    # with structured_result_invalid (got str).
                    return value
                # decoded may be a dict (the documented B4 shape), a
                # list, a scalar, or None. Return it verbatim — the
                # validator enforces "must be a JSON object".
                return decoded
            return value
    return None


def validate_structured_result(payload: Any) -> dict[str, Any]:
    """Verify ``payload`` carries the minimal Executor Result shape.

    Raises :class:`AdapterError` with ``code='structured_result_invalid'``
    when any required field is missing or wrongly typed. The check is
    intentionally strict: the controller treats anything other than a
    successful return here as malformed and refuses to mark the Attempt
    ``candidate_completed`` regardless of the process exit code.
    """
    if not isinstance(payload, dict):
        raise AdapterError(
            "structured_result_invalid",
            "structured result must be a JSON object, got "
            f"{type(payload).__name__}",
        )
    missing = [k for k in REQUIRED_RESULT_KEYS if k not in payload]
    if missing:
        raise AdapterError(
            "structured_result_invalid",
            f"structured result is missing required keys: {missing}",
        )
    for k in ("run_id", "attempt_id", "executor", "status",
              "continuation_hint"):
        v = payload[k]
        if not isinstance(v, str):
            raise AdapterError(
                "structured_result_invalid",
                f"structured result {k!r} must be a string, got "
                f"{type(v).__name__}",
            )
    if payload["executor"] != "claude_cli":
        raise AdapterError(
            "structured_result_invalid",
            f"structured result 'executor' must be 'claude_cli', got "
            f"{payload['executor']!r}",
        )
    for k in RESULT_LIST_KEYS:
        v = payload[k]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise AdapterError(
                "structured_result_invalid",
                f"structured result {k!r} must be a list of strings",
            )
    # claimed_modified_files must obey the same POSIX-relative rules as
    # the controller's normaliser; surface a structured error when one
    # of the entries is absolute or contains parent traversal.
    try:
        normalize_relative_path_list(
            payload["claimed_modified_files"],
            label="claude_structured_output.claimed_modified_files",
        )
    except Exception as exc:  # AttemptStateError -> AdapterError
        code = getattr(exc, "code", "structured_result_invalid")
        raise AdapterError(
            code, str(getattr(exc, "message", exc)),
        ) from exc
    return dict(payload)


def assert_attempt_dir_clean(attempt_dir: Path) -> None:
    """Refuse to launch when the Attempt directory carries unrecognised files.

    The controller permits a fixed set of names (``attempt.json``,
    ``command.json``, ``process.json``, ``events.jsonl``, ``stderr.log``)
    plus the ``results/`` subdirectory. Anything else — a stray file, a
    swapped-in symlink, or an unrelated directory — surfaces as
    :class:`AdapterError(code='attempt_dir_dirty')` so a polluted Attempt
    cannot quietly accumulate evidence from a previous failed run.

    Symlinks and junctions inside the Attempt directory are rejected
    with code ``path_escape`` because :func:`_assert_path_under` follows
    them and demands containment under the Attempt root.
    """
    if not attempt_dir.is_dir():
        raise AdapterError(
            "attempt_dir_invalid",
            f"attempt directory does not exist: {attempt_dir}",
        )
    base_real = Path(os.path.realpath(str(attempt_dir)))
    for entry in attempt_dir.iterdir():
        # ``_assert_path_under`` follows the entry via ``os.path.realpath``
        # which transparently resolves both symlinks and Windows
        # directory junctions. Any entry whose resolved target lives
        # outside the Attempt root surfaces as ``path_escape``.
        try:
            _assert_path_under(entry, base_real)
        except Exception as exc:
            code = getattr(exc, "code", "path_escape")
            raise AdapterError(
                code,
                f"refusing to operate on attempt directory containing a "
                f"symlink/junction: {entry.name}",
            ) from exc
        # Symlinks that DO resolve under the Attempt root are still
        # refused — the controller never creates them, so any link
        # entry is a tampering signal.
        if entry.is_symlink():
            raise AdapterError(
                "path_escape",
                f"unexpected symlink inside attempt directory: "
                f"{entry.name}",
            )
        if entry.is_dir():
            if entry.name not in PERMITTED_ATTEMPT_DIRS:
                raise AdapterError(
                    "attempt_dir_dirty",
                    f"unrecognised directory in attempt directory: "
                    f"{entry.name}",
                )
            continue
        if entry.is_file():
            if entry.name not in PERMITTED_ATTEMPT_FILES:
                raise AdapterError(
                    "attempt_dir_dirty",
                    f"unrecognised file in attempt directory: {entry.name}",
                )
            continue
        # Anything else (block device, socket, broken link, etc.).
        raise AdapterError(
            "attempt_dir_dirty",
            f"unrecognised entry in attempt directory: {entry.name}",
        )


def _read_stdout_stream(
    stream: Any, sink_path: Path, attempt_dir: Path,
) -> tuple[list[ParsedEvent], bool]:
    """Stream stdout from ``stream`` to ``sink_path`` byte-for-byte.

    Returns ``(events, truncated)``. ``events`` is the list of one
    :class:`ParsedEvent` per newline-delimited record; ``truncated`` is
    True iff the stream ended without a terminating newline on the last
    non-empty fragment.

    The sink file is opened for append + binary write; bytes are flushed
    after every chunk so a partial run still produces useful evidence
    even if the parent process is killed mid-stream.
    """
    # Containment check before opening the sink. ``_atomic_write_text``
    # does this for state files; here we open the sink directly because
    # we want to flush every chunk rather than write atomically at the
    # end. Doing the containment check up front guarantees a malicious
    # ``events.jsonl`` symlink/junction is rejected before any byte is
    # written.
    _assert_path_under(sink_path, attempt_dir)
    sink_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_path_under(sink_path.parent, attempt_dir)
    events: list[ParsedEvent] = []
    truncated = False
    buffer = bytearray()
    with sink_path.open("wb") as sink:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            sink.write(chunk)
            sink.flush()
            buffer.extend(chunk)
            while True:
                nl = buffer.find(b"\n")
                if nl < 0:
                    break
                line = bytes(buffer[:nl])
                del buffer[:nl + 1]
                events.append(_parse_event(len(events), line))
        if buffer:
            # Trailing fragment without a newline. Preserve in the sink
            # exactly as observed (no extra newline appended) and mark
            # the stream as truncated. Do NOT count the fragment as a
            # parsed event — a truncated record cannot be trusted.
            truncated = True
    return events, truncated


def _parse_event(index: int, raw: bytes) -> ParsedEvent:
    if not raw.strip():
        # Blank line: still a parsed event with empty payload, so the
        # event count stays in sync with the byte stream.
        return ParsedEvent(
            index=index, raw=raw, payload=None, error="empty_line",
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ParsedEvent(
            index=index, raw=raw, payload=None,
            error=f"utf8_decode_error: {exc}",
        )
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return ParsedEvent(
            index=index, raw=raw, payload=None,
            error=f"json_decode_error: {exc.msg}",
        )
    if not isinstance(payload, dict):
        return ParsedEvent(
            index=index, raw=raw, payload=None,
            error="event_not_object",
        )
    return ParsedEvent(index=index, raw=raw, payload=payload, error=None)


def _read_stderr_stream(stream: Any, sink_path: Path, attempt_dir: Path) -> int:
    """Copy stderr byte-for-byte to ``sink_path``; return total bytes.

    Stderr never participates in JSONL parsing — that separation is the
    explicit B2 invariant. The sink path is containment-checked the same
    way as the stdout sink.
    """
    _assert_path_under(sink_path, attempt_dir)
    sink_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_path_under(sink_path.parent, attempt_dir)
    total = 0
    with sink_path.open("wb") as sink:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            sink.write(chunk)
            sink.flush()
            total += len(chunk)
    return total


def run_claude_subprocess(
    *,
    argv: Sequence[str],
    attempt_dir: Path,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    timeout_seconds: float | None = None,
    popen_factory: Callable[..., Any] | None = None,
) -> ProcessOutcome:
    """Launch ``argv`` and capture stdout JSONL / stderr byte-for-byte.

    Parameters mirror what the controller hands in: a Claude-compatible
    argv (built by :func:`build_command_vector` or by the test fakes),
    the Attempt directory under
    ``.wiki_runs/<RUN-ID>/executor/<ATTEMPT-ID>/``, and an optional
    environment mapping. ``shell=False`` is hard-coded.

    The function NEVER raises on a non-zero exit — that is recorded on
    the returned :class:`ProcessOutcome` so the controller can apply its
    own state-machine policy (Exit 0 with missing/malformed result is
    ``protocol_failure``; Exit 0 with a valid result reaches
    ``candidate_completed``; non-zero exit reaches ``failed``).

    Process-start failures (e.g. executable missing, permission denied)
    surface as a :class:`ProcessOutcome` with ``termination_reason ==
    'launch_failed'`` and ``launch_error`` populated; we deliberately
    avoid raising so the controller can write a ``process.json`` artefact
    that records the launch failure with the same vocabulary as a
    runtime failure.
    """
    if not argv:
        raise AdapterError(
            "command_vector_invalid", "argv must be non-empty",
        )
    for token in argv:
        if not isinstance(token, str):
            raise AdapterError(
                "command_vector_invalid",
                f"argv must be a sequence of str, got "
                f"{type(token).__name__}",
            )

    events_path = attempt_dir / EVENTS_FILENAME
    stderr_path = attempt_dir / STDERR_FILENAME
    started_at = _utc_now_iso()
    factory = popen_factory or subprocess.Popen

    try:
        proc = factory(
            list(argv),
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            bufsize=0,
        )
    except (FileNotFoundError, OSError) as exc:
        ended_at = _utc_now_iso()
        # Still write empty sink files so the Attempt directory has the
        # full B2 contract even on a launch failure. Both writes are
        # containment-checked.
        try:
            _assert_path_under(events_path, attempt_dir)
            events_path.parent.mkdir(parents=True, exist_ok=True)
            events_path.write_bytes(b"")
        except Exception:
            pass
        try:
            _assert_path_under(stderr_path, attempt_dir)
            stderr_path.parent.mkdir(parents=True, exist_ok=True)
            stderr_path.write_bytes(b"")
        except Exception:
            pass
        return ProcessOutcome(
            pid=None,
            exit_code=-1,
            started_at_utc=started_at,
            ended_at_utc=ended_at,
            event_count=0,
            result_event_count=0,
            malformed_event_count=0,
            last_event_at_utc=None,
            final_result=None,
            final_result_error=None,
            stream_truncated=False,
            stderr_bytes=0,
            termination_reason="launch_failed",
            launch_error=f"{type(exc).__name__}: {exc}",
        )

    pid = getattr(proc, "pid", None)

    # Drain stdout and stderr concurrently. Each thread writes to its
    # dedicated sink under the Attempt directory; we never merge the two.
    captured: dict[str, Any] = {
        "events": [],
        "truncated": False,
        "stderr_bytes": 0,
        "stderr_error": None,
        "stdout_error": None,
    }

    def drain_stdout() -> None:
        try:
            evs, trunc = _read_stdout_stream(
                proc.stdout, events_path, attempt_dir,
            )
            captured["events"] = evs
            captured["truncated"] = trunc
        except Exception as exc:  # surfaced as malformed run
            captured["stdout_error"] = f"{type(exc).__name__}: {exc}"

    def drain_stderr() -> None:
        try:
            captured["stderr_bytes"] = _read_stderr_stream(
                proc.stderr, stderr_path, attempt_dir,
            )
        except Exception as exc:
            captured["stderr_error"] = f"{type(exc).__name__}: {exc}"

    t_out = threading.Thread(target=drain_stdout, daemon=True)
    t_err = threading.Thread(target=drain_stderr, daemon=True)
    t_out.start()
    t_err.start()

    interrupted = False
    try:
        proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        interrupted = True
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    t_out.join()
    t_err.join()
    ended_at = _utc_now_iso()
    exit_code = int(proc.returncode if proc.returncode is not None else -1)

    events: list[ParsedEvent] = list(captured["events"])
    truncated = bool(captured["truncated"])

    # Tally event counts and find the final ``result`` event.
    parsed_events = [e for e in events if e.payload is not None]
    malformed = sum(1 for e in events if e.payload is None and e.error)
    result_indices = [
        i for i, e in enumerate(events)
        if e.payload is not None
        and e.payload.get("type") == RESULT_EVENT_TYPE
    ]
    result_event_count = len(result_indices)

    final_result: dict[str, Any] | None = None
    final_result_error: str | None = None
    if result_event_count == 1:
        outer_event = events[result_indices[0]].payload
        # Phase B4 real-acceptance evidence: when ``--max-turns`` is hit
        # the real Claude CLI emits a ``result`` event with the failure
        # signal on the OUTER frame (``subtype: "error_max_turns"``,
        # ``is_error: true``) and ``result: null``. The extractor then
        # surfaces ``None`` and the validator rejects it on type, so
        # ``final_result`` is unset. Capture the outer subtype on the
        # error string so the controller's existing
        # :func:`hint_failure_class_from_outcome` can map the OUTER
        # subtype onto a resumable failure class via the documented
        # ``"error_max_turns" in err`` / ``"error_interrupted" in err``
        # branch — without widening the resumable subtype vocabulary
        # and without trusting unknown subtypes.
        outer_subtype = (
            outer_event.get("subtype")
            if isinstance(outer_event, Mapping) else None
        )
        payload = _extract_structured_payload(outer_event)
        try:
            final_result = validate_structured_result(payload)
        except AdapterError as exc:
            final_result = None
            suffix = (
                f" [result_event_subtype={outer_subtype}]"
                if isinstance(outer_subtype, str) and outer_subtype
                else ""
            )
            final_result_error = f"{exc.code}: {exc.message}{suffix}"
    elif result_event_count > 1:
        final_result_error = (
            f"duplicate_result: {result_event_count} 'result' events seen"
        )
    else:
        final_result_error = "missing_result: no 'result' event observed"

    last_event_at_utc: str | None = None
    if parsed_events:
        # Use the controller's wall-clock UTC reading at end of stream
        # rather than trusting timestamps the candidate may have placed
        # inside its own events. This keeps "last event time" anchored
        # to the controller's observation.
        last_event_at_utc = ended_at

    if interrupted:
        termination_reason = "interrupted"
    elif captured.get("stdout_error") or captured.get("stderr_error"):
        # I/O failure during streaming is treated as a malformed run.
        termination_reason = "malformed_result"
    elif exit_code != 0:
        termination_reason = "non_zero_exit"
    elif truncated:
        termination_reason = "malformed_result"
    elif malformed:
        termination_reason = "malformed_result"
    elif result_event_count == 0:
        termination_reason = "missing_result"
    elif result_event_count > 1:
        termination_reason = "duplicate_result"
    elif final_result is None:
        termination_reason = "schema_invalid_result"
    else:
        termination_reason = "exited"

    return ProcessOutcome(
        pid=pid,
        exit_code=exit_code,
        started_at_utc=started_at,
        ended_at_utc=ended_at,
        event_count=len(events),
        result_event_count=result_event_count,
        malformed_event_count=malformed,
        last_event_at_utc=last_event_at_utc,
        final_result=final_result,
        final_result_error=final_result_error,
        stream_truncated=truncated,
        stderr_bytes=int(captured["stderr_bytes"]),
        termination_reason=termination_reason,
        launch_error=None,
    )


def write_command_artifact(
    attempt_dir: Path,
    *,
    argv: Sequence[str],
    invocation_identity: Mapping[str, Any],
) -> Path:
    """Persist the redacted argv + immutable invocation identity.

    ``invocation_identity`` is the immutable subset the controller wants
    to bind to the Attempt: typically ``run_id``, ``attempt_id``,
    ``session_id``, ``manifest_sha256``, ``task_packet_sha256``,
    ``adapter_protocol_version``, ``executor_id``, and the redacted
    ``executable_path``. The helper does not enforce a particular shape
    beyond requiring all values to be JSON-serialisable; B3 will tighten
    the contract once resume identity binding lands.
    """
    redacted = redact_command_vector(argv)
    identity = dict(invocation_identity)
    body: dict[str, Any] = {
        "schema_version": 1,
        "argv": list(redacted),
        "argv_length": len(redacted),
        "invocation_identity": identity,
        # Phase B3: include the canonical-JSON SHA-256 digest so a
        # reviewer can confirm at a glance that a resumed Attempt
        # carries the same immutable identity as the original launch.
        # Older B2 callers that did not set every B3 field still get a
        # well-defined digest because the helper hashes the dict
        # verbatim.
        "invocation_identity_digest": compute_identity_digest(identity),
        "recorded_at_utc": _utc_now_iso(),
    }
    target = attempt_dir / COMMAND_ARTIFACT_FILENAME
    _atomic_write_text(
        target, _serialize_state(body), containment_root=attempt_dir,
    )
    return target


def write_process_artifact(
    attempt_dir: Path,
    *,
    outcome: ProcessOutcome,
    session_id: str | None = None,
) -> Path:
    """Persist the Controller-observed process artefacts as ``process.json``.

    Recorded fields cover everything §12 of the Phase B Goal Execution
    Index requires (PID, started/ended timestamps, exit code, event
    count, last event time, termination reason). ``session_id`` is
    persisted alongside so the artefact is self-contained for review.
    """
    if outcome.termination_reason not in TERMINATION_REASONS:
        raise AdapterError(
            "termination_reason_invalid",
            f"termination_reason must be one of {sorted(TERMINATION_REASONS)}, "
            f"got {outcome.termination_reason!r}",
        )
    body: dict[str, Any] = {
        "schema_version": 1,
        "pid": outcome.pid,
        "started_at_utc": outcome.started_at_utc,
        "ended_at_utc": outcome.ended_at_utc,
        "exit_code": outcome.exit_code,
        "event_count": outcome.event_count,
        "result_event_count": outcome.result_event_count,
        "malformed_event_count": outcome.malformed_event_count,
        "last_event_at_utc": outcome.last_event_at_utc,
        "stream_truncated": outcome.stream_truncated,
        "stderr_bytes": outcome.stderr_bytes,
        "termination_reason": outcome.termination_reason,
        "launch_error": outcome.launch_error,
        "session_id": session_id,
        "final_result_error": outcome.final_result_error,
    }
    target = attempt_dir / PROCESS_ARTIFACT_FILENAME
    _atomic_write_text(
        target, _serialize_state(body), containment_root=attempt_dir,
    )
    return target


# ---------------------------------------------------------------------------
# Phase B3 — immutable invocation identity, Git observation, scope checks
# ---------------------------------------------------------------------------
#
# B3 binds resume to an unchanged execution identity and makes Controller-
# observed Git changes authoritative. The helpers below are intentionally
# pure / dependency-injectable so the test suite can exercise every code
# path without invoking a real Claude binary or a real Git repository.
#
# Identity and Git observation never silently reconcile candidate claims
# with controller observation: both are persisted side-by-side in the
# per-step result JSON, and scope violations FAIL CLOSED — they prevent
# ``candidate_completed`` regardless of process exit code.

# Ordered tuple so the canonical-JSON digest in
# :func:`compute_identity_digest` is byte-deterministic across runs.
INVOCATION_IDENTITY_FIELDS: tuple[str, ...] = (
    "run_id",
    "attempt_id",
    "executor_id",
    "session_id",
    "manifest_sha256",
    "task_packet_sha256",
    "worktree_realpath",
    "repository_root_realpath",
    "base_commit",
    "allowed_write_paths",
    "tools_profile",
    "disallowed_tools",
    "permission_profile",
    "strict_mcp_config",
    "model_selection",
    "max_turns",
)

# Stream-json ``result`` event subtypes that carry adapter-mappable
# failure semantics. Mirrors Claude Code CLI's documented stream-json
# error subtypes; missing/unknown subtypes are treated as advisory only
# and never silently promoted to a non-default failure class.
TURN_LIMIT_RESULT_SUBTYPES: frozenset[str] = frozenset({
    "error_max_turns",
})
INTERRUPT_RESULT_SUBTYPES: frozenset[str] = frozenset({
    "error_interrupted",
    "error_aborted",
})

# Unified-status vocabulary the Git observer maps onto. Mirrors the
# additive ``claude_git_observation.entries[*].status`` enum in
# ``schemas/executor_result.schema.json`` and is intentionally a strict
# superset of Git's two-letter porcelain codes so reviewers don't have
# to memorise XY pairs.
GIT_OBSERVATION_STATUSES: frozenset[str] = frozenset({
    "modified",
    "added",
    "deleted",
    "renamed",
    "copied",
    "type_changed",
    "untracked",
    "unmerged",
    "unknown",
})


def build_invocation_identity(
    *,
    run_id: str,
    attempt_id: str,
    executor_id: str,
    session_id: str,
    manifest_sha256: str,
    task_packet_sha256: str,
    worktree_realpath: str,
    repository_root_realpath: str,
    base_commit: str,
    allowed_write_paths: Iterable[str],
    max_turns: int,
    tools_profile: Iterable[str] | None = None,
    disallowed_tools: Iterable[str] | None = None,
    permission_profile: str | None = None,
    strict_mcp_config: bool = True,
    model_selection: str | None = None,
    effective_prompt_sha256: str | None = None,
) -> dict[str, Any]:
    """Return the canonical immutable identity dict for an Attempt.

    The shape matches §13 of the Phase B Goal Execution Index. All path
    fields are normalised to POSIX separators; allowed-write paths go
    through the same normaliser as the rest of the Adapter so a manifest
    that survives B1 preflight automatically produces an identity that
    is comparable across resumes.

    Phase B5 (PR #36): the optional ``effective_prompt_sha256`` parameter
    binds the verified Task Packet bytes that will be passed verbatim to
    ``claude -p``. When supplied, it is included in the identity dict and
    therefore in :func:`compute_identity_digest` output. Production-mode
    callers (``run_claude_production``) MUST supply it; legacy / fake-
    executor and B3-vintage tests omit it for backward compatibility, in
    which case the field is also omitted from the identity dict so the
    produced digest matches what existing v3 records hash.
    """
    if not isinstance(run_id, str) or not run_id:
        raise AdapterError(
            "invocation_identity_invalid", "run_id must be a non-empty string",
        )
    if not isinstance(attempt_id, str) or not attempt_id:
        raise AdapterError(
            "invocation_identity_invalid",
            "attempt_id must be a non-empty string",
        )
    if not isinstance(executor_id, str) or not executor_id:
        raise AdapterError(
            "invocation_identity_invalid",
            "executor_id must be a non-empty string",
        )
    if not UUID_RE.match(session_id or ""):
        raise AdapterError(
            "session_id_invalid",
            f"session_id must be a lowercase RFC 4122 UUID, got {session_id!r}",
        )
    for label, digest in (
        ("manifest_sha256", manifest_sha256),
        ("task_packet_sha256", task_packet_sha256),
    ):
        if not isinstance(digest, str) or not SHA256_HEX_RE.match(digest):
            raise AdapterError(
                "invocation_identity_invalid",
                f"{label} must be a lowercase hex SHA-256 digest, "
                f"got {digest!r}",
            )
    if not isinstance(worktree_realpath, str) or not worktree_realpath:
        raise AdapterError(
            "invocation_identity_invalid",
            "worktree_realpath must be a non-empty string",
        )
    if (
        not isinstance(repository_root_realpath, str)
        or not repository_root_realpath
    ):
        raise AdapterError(
            "invocation_identity_invalid",
            "repository_root_realpath must be a non-empty string",
        )
    if not isinstance(base_commit, str) or not base_commit:
        raise AdapterError(
            "invocation_identity_invalid",
            "base_commit must be a non-empty string",
        )
    if (
        isinstance(max_turns, bool)
        or not isinstance(max_turns, int)
        or max_turns < 1
    ):
        raise AdapterError(
            "max_turns_invalid",
            f"max_turns must be a positive int, got {max_turns!r}",
        )
    try:
        allowed = normalize_relative_path_list(
            list(allowed_write_paths), label="allowed_write_paths",
        )
    except Exception as exc:  # AttemptStateError -> AdapterError
        code = getattr(exc, "code", "allowed_paths_invalid")
        raise AdapterError(
            code, str(getattr(exc, "message", exc)),
        ) from exc
    if effective_prompt_sha256 is not None:
        if not isinstance(effective_prompt_sha256, str) or not SHA256_HEX_RE.match(
            effective_prompt_sha256
        ):
            raise AdapterError(
                "invocation_identity_invalid",
                "effective_prompt_sha256 must be a lowercase hex SHA-256 "
                f"digest, got {effective_prompt_sha256!r}",
            )
    identity: dict[str, Any] = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor_id": executor_id,
        "session_id": session_id,
        "manifest_sha256": manifest_sha256,
        "task_packet_sha256": task_packet_sha256,
        "worktree_realpath": _normalise_realpath(worktree_realpath),
        "repository_root_realpath": _normalise_realpath(
            repository_root_realpath,
        ),
        "base_commit": base_commit,
        "allowed_write_paths": list(allowed),
        "tools_profile": list(tools_profile or FROZEN_TOOLS_PROFILE),
        "disallowed_tools": list(disallowed_tools or FROZEN_DISALLOWED_TOOLS),
        "permission_profile": (
            permission_profile if isinstance(permission_profile, str)
            and permission_profile
            else FROZEN_PERMISSION_PROFILE
        ),
        "strict_mcp_config": bool(strict_mcp_config),
        "model_selection": model_selection,
        "max_turns": int(max_turns),
    }
    if effective_prompt_sha256 is not None:
        identity["effective_prompt_sha256"] = effective_prompt_sha256
    return identity


def _normalise_realpath(path: str) -> str:
    """Return ``path`` with backslashes folded to forward slashes.

    The on-disk path itself is not resolved here — callers feed
    ``os.path.realpath(...)`` output in. Folding separators only is
    enough because the comparison layer in :func:`verify_identity_match`
    is byte-equal on the normalised string.
    """
    return path.replace("\\", "/")


def compute_identity_digest(identity: Mapping[str, Any]) -> str:
    """Return the SHA-256 digest of the canonical identity JSON.

    The identity is serialised with ``sort_keys=True`` and the tightest
    separators so the digest is byte-deterministic across Python builds.
    The digest is recorded inside ``command.json`` so reviewers can spot
    an Attempt that was resumed under a tampered identity at a glance.
    """
    canon = json.dumps(
        dict(identity),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def verify_identity_match(
    *,
    persisted: Mapping[str, Any],
    current: Mapping[str, Any],
    require_fields: Iterable[str] = INVOCATION_IDENTITY_FIELDS,
) -> None:
    """Raise :class:`AdapterError(code='identity_drift')` on any mismatch.

    Strict / fail-closed by contract: every field in ``require_fields``
    MUST be present in BOTH ``persisted`` and ``current`` and byte-equal
    after the existing normalisation rules. A missing field on either
    side is treated as drift, not as a silent legacy upgrade — Phase B3
    binds resume to an unchanged execution identity, and a sparse
    ``command.json`` (legacy or hand-edited) cannot be allowed to
    bypass checks for worktree / executor / allowed-path drift.
    Comparison is per-field so the error message names the drifting,
    missing-on-persisted, or missing-on-current field. Lists are
    compared in declared order so ``allowed_write_paths`` reordering is
    treated as drift.
    """
    drift: list[str] = []
    missing_persisted: list[str] = []
    missing_current: list[str] = []
    for k in require_fields:
        if k not in persisted:
            missing_persisted.append(k)
            continue
        if k not in current:
            missing_current.append(k)
            continue
        if persisted.get(k) != current.get(k):
            drift.append(k)
    problems: list[str] = []
    if missing_persisted:
        problems.append(
            f"missing in persisted identity: {sorted(missing_persisted)}"
        )
    if missing_current:
        problems.append(
            f"missing in current identity: {sorted(missing_current)}"
        )
    if drift:
        problems.append(f"drift on fields: {sorted(drift)}")
    if problems:
        raise AdapterError(
            "identity_drift",
            "resume rejected: invocation identity " + "; ".join(problems),
        )


# ---- Git observation -----------------------------------------------------


def _default_git_runner(
    args: Sequence[str], repo_root: Path | str,
) -> "_RunnerResult":
    """Run ``git -C <repo_root> <args>`` with ``shell=False``.

    Returns the same :class:`_RunnerResult` shape as the preflight
    runner so test fakes can substitute one helper for both.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root)] + list(args),
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise AdapterError(
            "git_missing", f"git executable not found: {exc}",
        ) from exc
    return _RunnerResult(
        exit_code=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


GitRunner = Callable[[Sequence[str], "Path | str"], _RunnerResult]


def git_capture_base_commit(
    repo_root: Path | str, *, git_runner: GitRunner | None = None,
) -> str:
    """Return the verbatim ``git rev-parse HEAD`` output for ``repo_root``."""
    runner = git_runner or _default_git_runner
    res = runner(["rev-parse", "HEAD"], repo_root)
    if res.exit_code != 0:
        raise AdapterError(
            "git_state_unavailable",
            f"git rev-parse HEAD failed: {(res.stderr or '').strip()}",
        )
    head = (res.stdout or "").strip()
    if not head:
        raise AdapterError(
            "git_state_unavailable",
            "git rev-parse HEAD produced empty output",
        )
    return head


def _classify_porcelain_xy(xy: str) -> str:
    """Map a two-letter ``git status --porcelain=v1`` code to our vocabulary.

    The classifier favours the most informative status code: a deletion
    on either index or worktree wins over a modification on the other,
    rename / copy beats modification, and untracked (`?`) is its own
    bucket. Anything we cannot decode falls back to ``unknown`` so a
    new Git release does not silently downgrade evidence.
    """
    if xy == "??":
        return "untracked"
    if "U" in xy or xy in {"DD", "AA"}:
        return "unmerged"
    # Combined: prefer the more informative side.
    for code, status in (
        ("R", "renamed"),
        ("C", "copied"),
        ("D", "deleted"),
        ("A", "added"),
        ("M", "modified"),
        ("T", "type_changed"),
    ):
        if code in xy:
            return status
    return "unknown"


def _parse_porcelain_z(stdout: str) -> list[dict[str, Any]]:
    """Parse ``git status --porcelain=v1 -z`` output into entry dicts.

    Each entry is ``{"path": str, "status": str, "xy": str}`` plus an
    optional ``"old_path"`` for renames/copies. Paths preserve the
    POSIX separators Git emits.
    """
    if not stdout:
        return []
    # The raw byte stream is NUL-terminated; we already received it as
    # decoded text (cp1252/utf-8 fallback inside _RunnerResult), so we
    # split on the literal NUL character.
    parts = stdout.split("\0")
    if parts and parts[-1] == "":
        parts.pop()
    entries: list[dict[str, Any]] = []
    i = 0
    while i < len(parts):
        rec = parts[i]
        if not rec or len(rec) < 4:
            i += 1
            continue
        xy = rec[:2]
        # ``rec[2]`` is a single space separator in porcelain v1.
        path = rec[3:]
        status = _classify_porcelain_xy(xy)
        if status in {"renamed", "copied"}:
            # Rename / copy in -z mode emits the old path on the next
            # NUL-delimited record. Defend against truncated input by
            # tolerating a missing follow-up.
            old_path = parts[i + 1] if (i + 1) < len(parts) else ""
            entries.append({
                "path": path,
                "old_path": old_path,
                "status": status,
                "xy": xy,
            })
            i += 2
        else:
            entries.append({"path": path, "status": status, "xy": xy})
            i += 1
    return entries


def compute_observed_files(
    repo_root: Path | str,
    *,
    git_runner: GitRunner | None = None,
) -> list[dict[str, Any]]:
    """Return the deterministic Controller-observed Git state.

    Combines ``git status --porcelain=v1 -z`` (which already covers
    tracked, staged, deleted, renamed, type-changed, and untracked
    entries) into a single list of entry dicts. Paths are POSIX-
    relative to the repository root; deletions and renames are
    preserved in full so reviewers can audit the divergence between
    candidate claim and Controller observation without re-running Git.
    """
    runner = git_runner or _default_git_runner
    res = runner(
        ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
        repo_root,
    )
    if res.exit_code != 0:
        raise AdapterError(
            "git_state_unavailable",
            f"git status failed: {(res.stderr or '').strip()}",
        )
    return _parse_porcelain_z(res.stdout)


def observed_paths_only(entries: Iterable[Mapping[str, Any]]) -> list[str]:
    """Project Git observation entries onto a deduplicated path list.

    Renames contribute BOTH the new and the old path so reviewers can
    detect a candidate that ``git mv``'d a forbidden file out of the
    allowed set. Order follows the entry order so the resulting list
    is stable across runs of the same Git state.
    """
    seen: set[str] = set()
    out: list[str] = []
    for entry in entries:
        for key in ("path", "old_path"):
            p = entry.get(key)
            if isinstance(p, str) and p and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def _path_under_prefix(path: str, prefix: str) -> bool:
    """Return True iff ``path`` equals ``prefix`` or sits under it.

    Both arguments are POSIX-normalised relative strings; trailing
    slashes on ``prefix`` are tolerated so the manifest can write
    ``"00_Inbox/"`` or ``"00_Inbox"`` interchangeably.
    """
    p = path.replace("\\", "/").rstrip("/")
    pre = prefix.replace("\\", "/").rstrip("/")
    if not pre:
        return False
    if p == pre:
        return True
    return p.startswith(pre + "/")


def classify_scope_violations(
    *,
    observed_paths: Iterable[str],
    allowed_write_paths: Iterable[str],
    forbidden_write_paths: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Compare observed paths against the Run Manifest scope.

    Returns a list of ``{"path": str, "reason": str}`` dicts; reasons
    are ``"forbidden_path"`` (matched a forbidden entry) or
    ``"out_of_scope"`` (matched no allowed entry). Forbidden takes
    precedence over allowed, so even a file inside an otherwise-allowed
    directory still surfaces a violation if a more specific forbidden
    entry covers it.
    """
    allowed_list = list(allowed_write_paths)
    forbidden_list = list(forbidden_write_paths)
    violations: list[dict[str, str]] = []
    for raw in observed_paths:
        if not isinstance(raw, str) or not raw:
            continue
        path = raw.replace("\\", "/")
        is_forbidden = any(
            _path_under_prefix(path, f) for f in forbidden_list
        )
        if is_forbidden:
            violations.append({"path": path, "reason": "forbidden_path"})
            continue
        in_allowed = any(
            _path_under_prefix(path, a) for a in allowed_list
        )
        if not in_allowed:
            violations.append({"path": path, "reason": "out_of_scope"})
    return violations


# ---------------------------------------------------------------------------
# Phase B5 — control-plane fail-closed helpers (PR #36)
#
# These helpers are pure functions or thin Git wrappers; the controller
# (``tools/wiki_executor.run_claude_production``) composes them in a fixed
# order to guarantee that a Claude subprocess never starts in a state the
# Controller cannot deterministically describe and never reaches
# ``candidate_completed`` when the Controller cannot deterministically
# verify the resulting state. Each helper is independently unit-testable
# with injected fakes; none of them mutates global state.
#
# Vocabulary additions emitted as ``AdapterError.code`` (mapped 1:1 to
# ``AttemptStateError.code`` in the controller; some also map to a
# non-resumable failure_class):
#
#   * ``cwd_worktree_mismatch`` — pre-launch only; rejects subprocess.
#   * ``repository_root_drift`` — pre-launch only; rejects subprocess.
#   * ``head_drift`` — pre-launch only; rejects subprocess.
#   * ``worktree_dirty`` — pre-launch only; rejects subprocess.
#   * ``control_plane_not_isolated`` — pre-launch only; rejects subprocess.
#   * ``task_packet_digest_mismatch`` — pre-launch only; rejects subprocess.
#   * ``invocation_identity_incomplete`` — pre-launch only; rejects subprocess.
#   * ``control_plane_violation`` — post-run; promoted to failure_class
#     ``control_plane_violation`` (non-resumable) + receipt file.
#   * ``git_observation_failed`` — post-run; promoted to failure_class
#     ``git_observation_failed`` (non-resumable).
# ---------------------------------------------------------------------------


# Production-mode invocation identity completeness contract. The Phase B3
# tuple is the legacy / test-fixture surface; production callers must
# additionally bind the verified Task Packet bytes via
# ``effective_prompt_sha256``. The B3 tuple is preserved verbatim so that
# existing v3 records and B3-vintage tests keep passing through
# :func:`verify_identity_match` without modification.
PRODUCTION_INVOCATION_IDENTITY_FIELDS: tuple[str, ...] = (
    INVOCATION_IDENTITY_FIELDS + ("effective_prompt_sha256",)
)


def assert_production_identity_complete(
    identity: Mapping[str, Any],
    *,
    require_fields: Iterable[str] = PRODUCTION_INVOCATION_IDENTITY_FIELDS,
) -> None:
    """Refuse a production launch when ``identity`` is missing required fields.

    Production-mode callers (``run_claude_production``) MUST pass an
    identity that carries every key in ``require_fields``; the legacy
    16-field B3 surface is insufficient because it does not bind the
    Task Packet bytes via ``effective_prompt_sha256``.

    Raises :class:`AdapterError(code='invocation_identity_incomplete')`
    naming the missing keys; on success returns ``None``.
    """
    if not isinstance(identity, Mapping):
        raise AdapterError(
            "invocation_identity_incomplete",
            "invocation_identity must be a mapping",
        )
    missing = sorted(k for k in require_fields if k not in identity)
    if missing:
        raise AdapterError(
            "invocation_identity_incomplete",
            "production launch rejected: invocation_identity is missing "
            f"required fields {missing}",
        )


def verify_cwd_matches_worktree(
    cwd: Path | str, worktree_realpath: str,
) -> None:
    """Refuse to launch unless ``realpath(cwd)`` equals ``worktree_realpath``.

    The identity binds the candidate worktree the Attempt was launched
    under; the controller's ``cwd`` argument MUST point at exactly that
    worktree. A mismatch usually means the caller threaded the wrong
    worktree (e.g. a sibling branch worktree or the main repo), and the
    subsequent Git observation would describe the wrong tree.

    Raises :class:`AdapterError(code='cwd_worktree_mismatch')`.
    """
    if cwd is None:
        raise AdapterError(
            "cwd_worktree_mismatch",
            "production launch rejected: cwd must be supplied (received None)",
        )
    if not isinstance(worktree_realpath, str) or not worktree_realpath:
        raise AdapterError(
            "cwd_worktree_mismatch",
            "production launch rejected: worktree_realpath must be a "
            "non-empty string",
        )
    cwd_real = _normalise_realpath(os.path.realpath(str(cwd)))
    expected = _normalise_realpath(worktree_realpath)
    if cwd_real != expected:
        raise AdapterError(
            "cwd_worktree_mismatch",
            "production launch rejected: cwd realpath does not match "
            f"identity.worktree_realpath (cwd={cwd_real!r}, "
            f"expected={expected!r})",
        )


def verify_repository_root_realpath(
    repository_root: Path | str, expected_realpath: str,
) -> None:
    """Refuse to launch when the supplied repo root does not match identity.

    Raises :class:`AdapterError(code='repository_root_drift')`.
    """
    if repository_root is None:
        raise AdapterError(
            "repository_root_drift",
            "production launch rejected: repository_root must be supplied",
        )
    if not isinstance(expected_realpath, str) or not expected_realpath:
        raise AdapterError(
            "repository_root_drift",
            "production launch rejected: identity.repository_root_realpath "
            "must be a non-empty string",
        )
    actual = _normalise_realpath(os.path.realpath(str(repository_root)))
    expected = _normalise_realpath(expected_realpath)
    if actual != expected:
        raise AdapterError(
            "repository_root_drift",
            "production launch rejected: repository_root realpath does not "
            f"match identity.repository_root_realpath (actual={actual!r}, "
            f"expected={expected!r})",
        )


def verify_head_at_commit(
    repository_root: Path | str,
    base_commit: str,
    *,
    git_runner: GitRunner | None = None,
) -> None:
    """Refuse to launch unless ``git rev-parse HEAD`` equals ``base_commit``.

    Wraps :func:`git_capture_base_commit`; lets ``git_missing`` and
    ``git_state_unavailable`` propagate so the controller can map them
    onto a single pre-launch reject, then raises
    :class:`AdapterError(code='head_drift')` on a deterministic mismatch.
    """
    if not isinstance(base_commit, str) or not base_commit:
        raise AdapterError(
            "head_drift",
            "production launch rejected: identity.base_commit must be a "
            "non-empty string",
        )
    actual_head = git_capture_base_commit(
        repository_root, git_runner=git_runner,
    )
    if actual_head != base_commit:
        raise AdapterError(
            "head_drift",
            "production launch rejected: candidate worktree HEAD does not "
            f"match identity.base_commit (actual={actual_head!r}, "
            f"expected={base_commit!r})",
        )


def verify_clean_worktree(
    repository_root: Path | str,
    *,
    git_runner: GitRunner | None = None,
) -> list[dict[str, Any]]:
    """Refuse to launch when the candidate worktree is dirty.

    Runs the same ``git status --porcelain=v1 -z --untracked-files=all``
    used by :func:`compute_observed_files`. On non-zero exit or unparseable
    output, lets the underlying ``AdapterError(code='git_state_unavailable')``
    or ``AdapterError(code='git_missing')`` propagate so the controller can
    fail closed pre-launch. On a non-empty entry list, raises
    :class:`AdapterError(code='worktree_dirty')` carrying a redacted entry
    summary so reviewers see *what* was dirty without the entry list being
    reinterpreted as scope evidence.

    Returns the parsed entry list (empty on success); callers may persist
    the empty list as ``pre_execution_entries`` evidence.
    """
    entries = compute_observed_files(
        repository_root, git_runner=git_runner,
    )
    if entries:
        # Cap the summary at the first 16 entries so a massive dirty tree
        # does not produce a message larger than reviewer tooling can
        # display. The full evidence still lives in the controller-built
        # observation block.
        sample = [
            {"path": e.get("path"), "status": e.get("status")}
            for e in entries[:16]
        ]
        raise AdapterError(
            "worktree_dirty",
            "production launch rejected: candidate worktree is not clean "
            f"({len(entries)} entry/entries). Sample: {sample}",
        )
    return entries


def verify_control_plane_isolated(
    *,
    candidate_worktree_realpath: str,
    paths: Mapping[str, "Path | str"],
) -> dict[str, str]:
    """Refuse to launch when any control-plane path lives inside the worktree.

    ``paths`` is a label → path mapping (e.g.
    ``{"manifest_path": ..., "task_packet_path": ..., "attempt_dir": ...,
        "attempt_state": ..., "command_artifact": ...}``). Every supplied
    path is resolved via ``os.path.realpath`` (which follows symlinks
    AND Windows directory junctions) and rejected if it equals or sits
    under the resolved candidate worktree realpath.

    Symlink / junction / ``..`` traversal that would silently move a
    control-plane file inside the worktree is therefore rejected: the
    realpath comparison cannot be bypassed by string-level tricks because
    ``realpath`` collapses both forms.

    Raises :class:`AdapterError(code='control_plane_not_isolated')` naming
    the labels of the offending paths.

    Returns a label → realpath mapping (POSIX-folded) for the supplied
    paths so callers can persist the resolved values without re-walking.
    """
    if (
        not isinstance(candidate_worktree_realpath, str)
        or not candidate_worktree_realpath
    ):
        raise AdapterError(
            "control_plane_not_isolated",
            "production launch rejected: candidate worktree realpath must "
            "be a non-empty string",
        )
    worktree_real = _normalise_realpath(
        os.path.realpath(candidate_worktree_realpath)
    ).rstrip("/")
    if not worktree_real:
        raise AdapterError(
            "control_plane_not_isolated",
            "production launch rejected: candidate worktree realpath "
            "resolved to empty",
        )
    resolved: dict[str, str] = {}
    offenders: list[str] = []
    for label, path in paths.items():
        if path is None:
            raise AdapterError(
                "control_plane_not_isolated",
                f"production launch rejected: control-plane path "
                f"{label!r} is None",
            )
        real = _normalise_realpath(os.path.realpath(str(path)))
        resolved[label] = real
        candidate = real.rstrip("/")
        if candidate == worktree_real or candidate.startswith(
            worktree_real + "/"
        ):
            offenders.append(f"{label}={candidate!r}")
    if offenders:
        raise AdapterError(
            "control_plane_not_isolated",
            "production launch rejected: control-plane paths must live "
            f"outside candidate worktree realpath {worktree_real!r}; "
            f"offenders: {sorted(offenders)}",
        )
    return resolved


def compute_control_plane_snapshot(
    paths: Mapping[str, "Path | str"],
) -> dict[str, dict[str, Any]]:
    """Return a digest snapshot of the supplied control-plane files.

    For each (label, path) pair, when the file exists, computes the
    SHA-256 of its raw bytes; when the file is absent, records
    ``{"present": False}``. The snapshot is structured so the post-run
    verifier can distinguish "file was missing pre-launch and is still
    missing" from "file appeared mid-run" (the latter is a violation
    even when no pre-launch digest exists).

    Returns a mapping ``{label: {"present": bool, "sha256": str | None,
    "size": int | None, "realpath": str | None}}``.

    Raises :class:`AdapterError(code='control_plane_snapshot_failed')`
    only on an unrecoverable I/O error (e.g. permission denied on a
    file that ``stat`` reports as a regular file). Missing files are
    not errors.
    """
    snapshot: dict[str, dict[str, Any]] = {}
    for label, path in paths.items():
        p = Path(path)
        try:
            real = _normalise_realpath(os.path.realpath(str(p)))
        except OSError as exc:
            raise AdapterError(
                "control_plane_snapshot_failed",
                f"failed to resolve control-plane path {label!r}: {exc}",
            ) from exc
        if not p.exists():
            snapshot[label] = {
                "present": False,
                "sha256": None,
                "size": None,
                "realpath": real,
            }
            continue
        if not p.is_file():
            raise AdapterError(
                "control_plane_snapshot_failed",
                f"control-plane path {label!r} is not a regular file: {p}",
            )
        try:
            data = p.read_bytes()
        except OSError as exc:
            raise AdapterError(
                "control_plane_snapshot_failed",
                f"failed to read control-plane file {label!r}: {exc}",
            ) from exc
        snapshot[label] = {
            "present": True,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "realpath": real,
        }
    return snapshot


def verify_control_plane_snapshot(
    pre_snapshot: Mapping[str, Mapping[str, Any]],
    *,
    paths: Mapping[str, "Path | str"],
) -> dict[str, dict[str, Any]]:
    """Compare ``pre_snapshot`` against a freshly computed snapshot.

    Returns a mapping ``{label: {"pre": <pre-entry>, "post": <post-entry>,
    "reason": str}}`` for every label whose pre-launch and post-run
    snapshots differ. The dict is empty when no drift is detected.

    Drift reasons:
      * ``"digest"`` — file present in both snapshots; sha256 differs.
      * ``"appeared"`` — file absent pre-launch, present post-run.
      * ``"disappeared"`` — file present pre-launch, absent post-run.
      * ``"size_drift"`` — defensive secondary check when sha256 matches
        but size somehow differs (cannot happen for a SHA-256 digest, but
        guards against a future helper that ever defaults a digest field).
      * ``"realpath_drift"`` — the resolved realpath of the file changed
        between pre and post (e.g. a symlink swap mid-run).

    Does not raise on drift — the controller handles drift specifically
    by writing a receipt and finalising the Attempt as failed /
    control_plane_violation. Raises only if the post snapshot itself
    fails to compute (propagated from
    :func:`compute_control_plane_snapshot`).
    """
    post_snapshot = compute_control_plane_snapshot(paths)
    drift: dict[str, dict[str, Any]] = {}
    for label, pre in pre_snapshot.items():
        post = post_snapshot.get(label)
        if post is None:
            # The pre snapshot mentioned a label the post call did not;
            # treat as disappearance for safety.
            drift[label] = {
                "pre": dict(pre),
                "post": None,
                "reason": "disappeared",
            }
            continue
        pre_present = bool(pre.get("present"))
        post_present = bool(post.get("present"))
        if pre_present and not post_present:
            drift[label] = {
                "pre": dict(pre),
                "post": dict(post),
                "reason": "disappeared",
            }
            continue
        if not pre_present and post_present:
            drift[label] = {
                "pre": dict(pre),
                "post": dict(post),
                "reason": "appeared",
            }
            continue
        if not pre_present and not post_present:
            # Both absent — no drift on this label.
            continue
        if pre.get("sha256") != post.get("sha256"):
            drift[label] = {
                "pre": dict(pre),
                "post": dict(post),
                "reason": "digest",
            }
            continue
        if pre.get("size") != post.get("size"):
            drift[label] = {
                "pre": dict(pre),
                "post": dict(post),
                "reason": "size_drift",
            }
            continue
        if pre.get("realpath") != post.get("realpath"):
            drift[label] = {
                "pre": dict(pre),
                "post": dict(post),
                "reason": "realpath_drift",
            }
            continue
    return drift


def read_and_verify_task_packet(
    task_packet_path: Path | str,
    expected_sha256: str,
) -> bytes:
    """Re-read Task Packet bytes and verify against an expected digest.

    Production-mode callers MUST round-trip the on-disk Task Packet
    through this helper between preflight and subprocess launch so that
    ``effective_prompt_bytes`` is always the bytes the controller has
    cryptographically committed to.

    Raises :class:`AdapterError(code='task_packet_unreadable')` if the
    file cannot be opened. Raises
    :class:`AdapterError(code='task_packet_digest_mismatch')` if the
    SHA-256 of the bytes does not equal ``expected_sha256``. Returns the
    raw bytes on success so callers can decode them strict-UTF-8 once,
    bind them into the argv prompt slot, and emit
    ``effective_prompt_sha256`` on the identity / command.json.
    """
    if not isinstance(expected_sha256, str) or not SHA256_HEX_RE.match(
        expected_sha256
    ):
        raise AdapterError(
            "task_packet_digest_mismatch",
            "production launch rejected: expected_sha256 must be a "
            f"lowercase hex SHA-256 digest, got {expected_sha256!r}",
        )
    p = Path(task_packet_path)
    try:
        data = p.read_bytes()
    except (FileNotFoundError, OSError) as exc:
        raise AdapterError(
            "task_packet_unreadable",
            f"failed to read task packet at {p}: {exc}",
        ) from exc
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise AdapterError(
            "task_packet_digest_mismatch",
            "production launch rejected: task packet sha256 does not match "
            f"expected (actual={actual!r}, expected={expected_sha256!r})",
        )
    return data


def write_run_level_incident_receipt(
    *,
    run_dir: Path,
    attempt_id: str,
    drift: Mapping[str, Mapping[str, Any]],
    failure_class: str = "control_plane_violation",
    attempt_state_drifted: bool = False,
    detected_at_utc: str | None = None,
) -> Path:
    """Write the Controller-owned incident receipt at the Run level.

    Phase B5 ChatGPT-review-requested fix: when a tampered Attempt
    directory might be untrusted (in particular when ``attempt.json``
    itself has drifted), the receipt MUST NOT be written next to the
    Attempt JSON — that would be self-contradictory: the directory is
    simultaneously distrusted (we refuse to ``finalize`` based on its
    state) and trusted (we add a new file to it). Instead the receipt
    is written to a Run-level Controller-owned directory:

      ``<run_dir>/executor_incidents/<ATTEMPT-ID>.json``

    The receipt records ONLY:

    * the drifted labels and their realpaths;
    * pre-launch and post-run digests / sizes / present flags;
    * the assigned failure class;
    * a flag indicating whether ``attempt.json`` itself drifted;
    * the UTC timestamp of detection.

    It NEVER records file bodies, prompts, environment values, auth
    tokens, or any subprocess stderr / stdout. The receipt path is
    realpath-containment-checked against ``run_dir`` so a malicious
    pre-existing symlink / junction is rejected before any byte is
    written. The write is atomic via sibling temp + ``os.replace``.

    The receipt is **not** added to :data:`PERMITTED_ATTEMPT_FILES`;
    a tampered Attempt directory MUST NOT regain "clean" status simply
    because the controller wrote a receipt about its tampering.
    Returns the absolute receipt path on success.
    """
    if failure_class != "control_plane_violation":
        # Defensive: the receipt currently has only one legitimate
        # failure_class; future expansions must extend the writer
        # explicitly rather than smuggle a different class through.
        raise AdapterError(
            "control_plane_violation",
            f"incident receipt only emits failure_class "
            f"'control_plane_violation', got {failure_class!r}",
        )
    if not isinstance(attempt_id, str) or not attempt_id:
        raise AdapterError(
            "incident_receipt_invalid",
            "attempt_id must be a non-empty string",
        )
    timestamp = detected_at_utc or _utc_now_iso()
    body: dict[str, Any] = {
        "schema_version": 1,
        "failure_class": failure_class,
        "detected_at_utc": timestamp,
        "attempt_id": attempt_id,
        "attempt_state_drifted": bool(attempt_state_drifted),
        "drift": {
            label: dict(entry) for label, entry in drift.items()
        },
    }
    body["drift"] = dict(sorted(body["drift"].items()))
    incidents_dir = Path(run_dir) / INCIDENTS_SUBDIR_NAME
    receipt_path = incidents_dir / f"{attempt_id}.json"

    # Containment: receipt path realpath MUST live under run_dir realpath.
    base_real = Path(os.path.realpath(str(Path(run_dir))))
    target_real_anchor = receipt_path
    while not (target_real_anchor.exists()
               or target_real_anchor.is_symlink()):
        parent = target_real_anchor.parent
        if parent == target_real_anchor:
            break
        target_real_anchor = parent
    anchor_real = Path(os.path.realpath(str(target_real_anchor)))
    if anchor_real != base_real:
        try:
            anchor_real.relative_to(base_real)
        except ValueError as exc:
            raise AdapterError(
                "path_escape",
                "refusing to write incident receipt outside run "
                f"directory: resolved {anchor_real} is not within "
                f"{base_real}",
            ) from exc

    incidents_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        body,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        separators=(",", ": "),
    ) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=receipt_path.name + ".",
        suffix=".tmp",
        dir=str(incidents_dir),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, receipt_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return receipt_path


# ---- command.json read helper -------------------------------------------


def read_command_artifact(attempt_dir: Path) -> dict[str, Any]:
    """Load the persisted ``command.json`` and return its parsed dict.

    Raises :class:`AdapterError` with a structured ``code`` so the
    controller's resume entry point can surface a clean error when the
    artefact is absent or malformed (a strong signal that the prior
    Attempt never reached the launch step).
    """
    target = attempt_dir / COMMAND_ARTIFACT_FILENAME
    if not target.is_file():
        raise AdapterError(
            "command_artifact_missing",
            f"command.json not found under attempt directory: {target}",
        )
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AdapterError(
            "command_artifact_malformed",
            f"command.json is not valid JSON: {exc.msg} (line {exc.lineno})",
        ) from exc


# ---- failure-class hint from the structured stream ----------------------


def hint_failure_class_from_outcome(
    outcome: ProcessOutcome,
) -> str | None:
    """Return a resumable failure-class hint derived from the stream.

    The Controller is the authoritative classifier; this helper only
    reports what the candidate itself signalled:

    * ``turn_limit_reached`` when the final ``result`` event carries a
      subtype in :data:`TURN_LIMIT_RESULT_SUBTYPES` (Claude CLI's
      documented ``error_max_turns`` shape);
    * ``interrupted_resumable`` when the subtype is in
      :data:`INTERRUPT_RESULT_SUBTYPES` OR the Controller already
      reported ``termination_reason == "interrupted"``;
    * ``None`` otherwise.

    The Controller wires this into its terminal-state policy alongside
    the existing exit-code rules.
    """
    if outcome.termination_reason == "interrupted":
        return "interrupted_resumable"
    raw = outcome.final_result
    subtype: str | None = None
    if isinstance(raw, Mapping):
        v = raw.get("subtype")
        if isinstance(v, str):
            subtype = v
    # When the candidate signalled error_max_turns/error_interrupted via
    # the result event, the validator strips the carrier so final_result
    # is None but ``final_result_error`` may still mention the subtype.
    err = outcome.final_result_error or ""
    if subtype in TURN_LIMIT_RESULT_SUBTYPES or "error_max_turns" in err:
        return "turn_limit_reached"
    if subtype in INTERRUPT_RESULT_SUBTYPES or "error_interrupted" in err:
        return "interrupted_resumable"
    return None


__all__ = [
    "ADAPTER_PROTOCOL_VERSION",
    "ACCEPTED_MANIFEST_SCHEMA_VERSIONS",
    "AdapterError",
    "ClaudeCliAdapter",
    "ClaudeCommandSpec",
    "COMMAND_ARTIFACT_FILENAME",
    "EVENTS_FILENAME",
    "FROZEN_DISALLOWED_TOOLS",
    "FROZEN_PERMISSION_PROFILE",
    "FROZEN_TOOLS_PROFILE",
    "GIT_OBSERVATION_STATUSES",
    "GitRunner",
    "INTERRUPT_RESULT_SUBTYPES",
    "INVOCATION_IDENTITY_FIELDS",
    "ParsedEvent",
    "PERMITTED_ATTEMPT_DIRS",
    "PERMITTED_ATTEMPT_FILES",
    "PROCESS_ARTIFACT_FILENAME",
    "ProcessOutcome",
    "PreflightRecord",
    "REQUIRED_RESULT_KEYS",
    "RESULT_EVENT_TYPE",
    "RESULT_LIST_KEYS",
    "STDERR_FILENAME",
    "TERMINATION_REASONS",
    "TURN_LIMIT_RESULT_SUBTYPES",
    "assert_attempt_dir_clean",
    "build_command_vector",
    "build_invocation_identity",
    "classify_scope_violations",
    "compute_file_sha256",
    "compute_identity_digest",
    "compute_observed_files",
    "git_capture_base_commit",
    "hint_failure_class_from_outcome",
    "observed_paths_only",
    "read_command_artifact",
    "redact_command_vector",
    "run_claude_subprocess",
    "validate_structured_result",
    "verify_identity_match",
    "write_command_artifact",
    "write_process_artifact",
]
