"""Generic deterministic Executor Controller for Physics Research Wiki.

PR #24 — Executor Controller v0.

This module is strictly bounded:

* It owns the Attempt state machine under
  ``.wiki_runs/<RUN-ID>/executor/<ATTEMPT-ID>/`` ONLY.
* It MUST NOT modify ``run.json``, ``task_packet.md``, or any task-target
  file. Wiki Run lifecycle (in :mod:`tools.wiki_run`) and Attempt state
  here are two independent state machines.
* exit 0 from the candidate executor may drive an Attempt to
  ``candidate_completed`` at most. It never produces ``completed`` or
  ``accepted`` — those decisions belong to validators / users acting on
  the Run Manifest, not the controller.
* ``claimed_modified_files`` and ``observed_modified_files`` are recorded
  separately so divergence between what the candidate executor said it
  changed and what the controller actually saw is auditable.
* Illegal Attempt-state transitions fail closed: the persisted state
  JSON is left byte-identical and a non-zero exit is returned with a
  structured error message on stderr.
* All state JSON writes use atomic sibling-temp-file + ``os.replace``.
* Path inputs reject absolute paths, parent-directory escape, and
  Run-ID mismatches deterministically on Windows and Linux.
* No third-party dependencies. The fake executor used by the test suite
  is the only execution backend in this file.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

# Bootstrap so ``tools.wiki_paths`` resolves under ``python tools/wiki_executor.py``.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.wiki_paths import InvalidRelativePathError, normalize_repo_relative_path  # noqa: E402


# ---------------------------------------------------------------------------
# Constants and contracts
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1
# Phase B2 result records that carry the candidate's structured final
# output and the controller-observed process artefacts use schema 3.
# Versions 1 and 2 records remain valid forever; the controller never
# silently rewrites them.
RESULT_SCHEMA_VERSION_B2 = 3
DEFAULT_FILE_MODE = 0o644

VALID_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

ATTEMPT_STATES: tuple[str, ...] = (
    "initialized",
    "running",
    "step_recorded",
    "candidate_completed",
    "failed",
    "aborted",
)
TERMINAL_STATES: frozenset[str] = frozenset(
    {"candidate_completed", "failed", "aborted"}
)
ALLOWED_ACTORS: frozenset[str] = frozenset({"controller", "executor", "user"})

# ---------------------------------------------------------------------------
# Failure-class taxonomy and resume-count contract
# ---------------------------------------------------------------------------
#
# ``failure_class`` is recorded on the Attempt state ALONGSIDE — never as a
# replacement for — ``state``. This separation is intentional: ``state``
# answers "where is this Attempt in its lifecycle?" while ``failure_class``
# answers "if it failed, what kind of failure was it, and is it resumable?".
# Mixing the two would couple the state machine to failure-mode policy and
# make the controller harder to extend.
#
# Resume policy (per-Attempt, deterministic, fail-closed):
#   * The Attempt carries a ``resume_limit`` (default 2) and a
#     ``resume_count`` (default 0).
#   * ``resume_attempt`` is a controlled carve-out that takes a *failed*
#     Attempt back to ``running`` ONLY when failure_class is in
#     :data:`RESUMABLE_FAILURE_CLASSES` AND ``resume_count < resume_limit``.
#   * On the (limit + 1)th attempt at resuming, the controller refuses
#     and promotes ``failure_class`` to ``blocked_executor_failure`` so
#     the audit trail records why no further resume is possible.
#   * ``failed`` itself remains terminal in :data:`ALLOWED_TRANSITIONS`.
#     The resume helper does not insert ``failed -> running`` into the
#     standard transition table; it is an explicitly-named carve-out.
RESUMABLE_FAILURE_CLASSES: frozenset[str] = frozenset({
    "launch_failed",
    "interrupted_resumable",
    "turn_limit_reached",
})
NONRESUMABLE_FAILURE_CLASSES: frozenset[str] = frozenset({
    "protocol_failure",
    "scope_violation",
    "failed_nonresumable",
    "blocked_executor_failure",
    # Phase B5 additions (PR #36 control-plane fail-closed). Both classes
    # are non-resumable on purpose: a controller that could not observe
    # post-execution Git state deterministically OR detected a tampered
    # control plane MUST NOT silently retry the same Attempt.
    "git_observation_failed",
    "control_plane_violation",
})
FAILURE_CLASSES: frozenset[str] = (
    frozenset({"none"}) | RESUMABLE_FAILURE_CLASSES | NONRESUMABLE_FAILURE_CLASSES
)
DEFAULT_RESUME_LIMIT: int = 2

# Pair (from_state, to_state) -> set of actors authorised to perform it.
# A pair absent from this table is rejected unconditionally — including any
# transition out of a terminal state and any same-state self loop. Crucially,
# no entry has ``to`` equal to ``"completed"`` or ``"accepted"``: those
# decisions belong to the Wiki Run lifecycle, not the controller.
#
# Note: ``resume_attempt`` performs ``failed -> running`` as a separately
# audited carve-out and is NOT listed here on purpose — the standard table
# must remain free of any outbound transition from a terminal state so
# ``finalize`` and ``start_step`` keep failing closed for ordinary callers.
ALLOWED_TRANSITIONS: dict[tuple[str, str], frozenset[str]] = {
    ("initialized", "running"): frozenset({"controller"}),
    ("initialized", "aborted"): frozenset({"controller", "user"}),
    ("running", "step_recorded"): frozenset({"controller"}),
    ("running", "failed"): frozenset({"controller"}),
    ("running", "aborted"): frozenset({"controller", "user"}),
    ("step_recorded", "running"): frozenset({"controller"}),
    ("step_recorded", "candidate_completed"): frozenset({"controller"}),
    ("step_recorded", "failed"): frozenset({"controller"}),
    ("step_recorded", "aborted"): frozenset({"controller", "user"}),
}


class AttemptStateError(Exception):
    """Raised when a state transition or input is rejected.

    Carries a structured ``code`` so the CLI surface can emit a single
    ``Error: <code>: <message>`` line without leaking a traceback.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Pure helpers (path safety, normalization, atomic writes)
# ---------------------------------------------------------------------------


def normalize_relative_path(path: str, *, label: str) -> str:
    """Validate and normalize a candidate relative path.

    Returns a POSIX-style relative path with leading ``./`` and redundant
    slashes collapsed. Raises :class:`AttemptStateError` for empty,
    absolute, or parent-traversal inputs so callers fail closed. Thin
    wrapper over :func:`tools.wiki_paths.normalize_repo_relative_path`.
    """
    try:
        return normalize_repo_relative_path(path)
    except InvalidRelativePathError as exc:
        if exc.code == "path_absolute":
            msg = f"{label} contains an absolute path: {path!r}"
        elif exc.code == "path_parent_traversal":
            msg = f"{label} contains parent directory traversal: {path!r}"
        elif isinstance(path, str) and path.strip():
            msg = f"{label} normalised to empty path: {path!r}"
        else:
            msg = f"{label} contains an empty or whitespace-only entry"
        raise AttemptStateError(exc.code, msg) from exc


def normalize_relative_path_list(
    paths: Iterable[str], *, label: str,
) -> list[str]:
    """Normalize and dedupe-preserve-order a list of candidate paths."""
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        norm = normalize_relative_path(p, label=label)
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _validate_id(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise AttemptStateError(
            "id_invalid", f"{label} must be a non-empty string"
        )
    if not VALID_ID_RE.match(value):
        raise AttemptStateError(
            "id_invalid",
            f"{label} {value!r} contains invalid characters; allowed: "
            "letters, digits, dots, underscores, hyphens",
        )
    return value


def _utc_now_str(now_utc: datetime | None = None) -> str:
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _assert_path_under(target: Path, base: Path) -> None:
    """Refuse to write through a symlink/junction that escapes ``base``.

    Resolves ``base`` and the deepest existing ancestor of ``target`` via
    ``os.path.realpath`` (which follows symlinks AND Windows directory
    junctions). If the resolved ancestor is not equal to or contained in
    the resolved ``base``, raise :class:`AttemptStateError` with code
    ``path_escape`` so the caller can fail closed before any write
    actually leaves the Attempt directory.

    The "deepest existing ancestor" walk handles the common case where
    ``target`` itself does not yet exist — we still need to detect, e.g.
    a malicious ``results`` symlink that would redirect a not-yet-created
    ``results/step-XXXX-foo.json`` write outside the Attempt root. Broken
    symlinks (target missing) are detected via ``is_symlink()`` so they
    do not silently slip past the existence check.
    """
    base_real = Path(os.path.realpath(str(base)))
    anchor = target
    while not (anchor.exists() or anchor.is_symlink()):
        parent = anchor.parent
        if parent == anchor:
            break
        anchor = parent
    anchor_real = Path(os.path.realpath(str(anchor)))
    if anchor_real == base_real:
        return
    try:
        anchor_real.relative_to(base_real)
    except ValueError:
        raise AttemptStateError(
            "path_escape",
            f"refusing to write outside attempt directory: resolved "
            f"{anchor_real} is not within {base_real}",
        )


def _atomic_write_text(
    path: Path, text: str, *, containment_root: Path | None = None,
) -> None:
    """Write ``text`` to ``path`` atomically via a sibling temp file.

    Mirrors the contract used by :mod:`tools.wiki_run`: temp file lives
    in the same directory so ``os.replace`` is atomic on every supported
    platform; if the process dies mid-write, the original file is left
    intact and the temp file is the only debris.

    When ``containment_root`` is supplied, the helper verifies — BEFORE
    any directory creation or temp-file allocation — that ``path``'s
    deepest existing ancestor resolves under that root. This guards
    against pre-existing symlinks/junctions (e.g. a malicious
    ``results/`` junction pointing outside the Attempt directory):
    ``mkdir(parents=True, exist_ok=True)`` would otherwise silently
    succeed through the link and ``mkstemp(dir=...)`` would write to the
    target. Failing closed here keeps the on-disk Attempt JSON
    byte-identical.
    """
    if containment_root is not None:
        _assert_path_under(path, containment_root)
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    if containment_root is not None:
        # Re-check after mkdir to catch races where the directory was
        # created (or already existed) as a symlink between the first
        # check and now.
        _assert_path_under(directory, containment_root)
    try:
        target_mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        target_mode = DEFAULT_FILE_MODE

    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(directory)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                # Some filesystems / platforms reject fsync on regular files;
                # the os.replace below remains atomic regardless.
                pass
        os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _serialize_state(state: dict[str, Any]) -> str:
    """Deterministic JSON encoding for state files.

    ``sort_keys=False`` is intentional — we keep the field order defined
    by :func:`_blank_state` so a human reading the file sees the same
    layout regardless of platform. Internal arrays preserve insertion
    order. Separators are explicit so trailing whitespace cannot drift
    between Python releases.
    """
    return json.dumps(
        state,
        ensure_ascii=False,
        indent=2,
        separators=(",", ": "),
    ) + "\n"


# ---------------------------------------------------------------------------
# Attempt directory layout
# ---------------------------------------------------------------------------


def attempt_dir_for(
    root: Path | str, run_id: str, attempt_id: str,
) -> Path:
    """Compute the canonical Attempt directory under the Run.

    All controller writes live under this directory; nothing else is
    permitted. Run ID and Attempt ID are validated here so the helper is
    safe to call directly from the CLI.
    """
    _validate_id(run_id, label="run_id")
    _validate_id(attempt_id, label="attempt_id")
    root_path = Path(root).resolve()
    return (
        root_path / ".wiki_runs" / run_id / "executor" / attempt_id
    ).resolve()


def attempt_state_path(attempt_dir: Path) -> Path:
    return attempt_dir / "attempt.json"


def step_result_path(attempt_dir: Path, index: int, step_id: str) -> Path:
    """Return the per-step result JSON path.

    The filename is zero-padded so ``ls``/``sorted`` yield the recorded
    order on every platform without relying on filesystem timestamps.
    """
    safe_step = _validate_id(step_id, label="step_id")
    return attempt_dir / "results" / f"step-{index:04d}-{safe_step}.json"


def _check_attempt_dir_consistency(
    attempt_dir: Path, *, run_id: str, attempt_id: str,
) -> None:
    """Refuse to operate when the on-disk path does not name this Run/Attempt.

    This is the controller's defence against being pointed at someone
    else's Attempt directory: even a structurally valid ``attempt.json``
    file is rejected if the path components do not match the IDs the
    file declares.
    """
    parts = attempt_dir.parts
    # Expect ``... / .wiki_runs / <run_id> / executor / <attempt_id>``.
    if len(parts) < 4 or parts[-4] != ".wiki_runs" or parts[-2] != "executor":
        raise AttemptStateError(
            "attempt_path_invalid",
            f"attempt directory must end with "
            f".wiki_runs/<run_id>/executor/<attempt_id>: {attempt_dir}",
        )
    if parts[-3] != run_id:
        raise AttemptStateError(
            "run_id_mismatch",
            f"attempt directory run id {parts[-3]!r} does not match "
            f"declared run_id {run_id!r}",
        )
    if parts[-1] != attempt_id:
        raise AttemptStateError(
            "attempt_id_mismatch",
            f"attempt directory attempt id {parts[-1]!r} does not match "
            f"declared attempt_id {attempt_id!r}",
        )


# ---------------------------------------------------------------------------
# Attempt state object (pure, in-memory)
# ---------------------------------------------------------------------------


def _blank_state(
    *, run_id: str, attempt_id: str, step_id: str | None, now: str,
    resume_limit: int = DEFAULT_RESUME_LIMIT,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "step_id": step_id,
        "state": "initialized",
        # ``failure_class`` is intentionally separate from ``state``: the
        # state machine never branches on it, and it is only updated by
        # explicit failure / resume code paths. ``"none"`` is the
        # well-formed default while the Attempt is healthy.
        "failure_class": "none",
        # Per-Attempt resume budget. Default of 2 matches the policy:
        # at most 2 successful resumes, then the third failure becomes
        # ``blocked_executor_failure``.
        "resume_count": 0,
        "resume_limit": resume_limit,
        "created_at_utc": now,
        "updated_at_utc": now,
        "exit_code": None,
        "result_path": None,
        "transitions": [],
        "steps": [],
        "claimed_modified_files": [],
        "observed_modified_files": [],
    }


def load_state(attempt_dir: Path) -> dict[str, Any]:
    path = attempt_state_path(attempt_dir)
    if not path.exists():
        raise AttemptStateError(
            "attempt_not_initialized",
            f"attempt state not found: {path}",
        )
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeError as exc:
        raise AttemptStateError(
            "attempt_state_invalid_utf8",
            f"attempt state is not valid UTF-8: {exc}",
        ) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AttemptStateError(
            "attempt_state_invalid_json",
            f"attempt state is not valid JSON: {exc.msg} (line {exc.lineno})",
        ) from exc
    if not isinstance(data, dict):
        raise AttemptStateError(
            "attempt_state_invalid",
            "attempt state top-level must be a JSON object",
        )
    return data


def _save_state(attempt_dir: Path, state: dict[str, Any]) -> None:
    _atomic_write_text(
        attempt_state_path(attempt_dir),
        _serialize_state(state),
        containment_root=attempt_dir,
    )


def _verify_state_invariants(state: dict[str, Any]) -> None:
    """Sanity checks the controller relies on at every operation."""
    s = state.get("state")
    if s not in ATTEMPT_STATES:
        raise AttemptStateError(
            "attempt_state_invalid",
            f"unknown state {s!r}",
        )
    if state.get("schema_version") != SCHEMA_VERSION:
        raise AttemptStateError(
            "attempt_state_invalid",
            f"schema_version must be {SCHEMA_VERSION}",
        )
    # ``failure_class``, ``resume_count``, and ``resume_limit`` are
    # optional on disk for legacy attempt files (no field => the defaults
    # are filled in by :func:`_apply_state_defaults` on load). When
    # present, they must be well-typed; we surface a structured error if
    # someone hand-edits the file with garbage.
    fc = state.get("failure_class")
    if fc is not None and fc not in FAILURE_CLASSES:
        raise AttemptStateError(
            "attempt_state_invalid",
            f"failure_class must be one of {sorted(FAILURE_CLASSES)}, "
            f"got {fc!r}",
        )
    for field in ("resume_count", "resume_limit"):
        v = state.get(field)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise AttemptStateError(
                "attempt_state_invalid",
                f"{field} must be a non-negative int, got "
                f"{type(v).__name__}: {v!r}",
            )


def _apply_state_defaults(state: dict[str, Any]) -> dict[str, Any]:
    """Fill in optional fields on freshly-loaded state dicts.

    Keeps behaviour back-compatible with legacy on-disk files that pre-date
    ``failure_class`` and the resume counters: the in-memory dict the
    controller works with always exposes the full set of fields, even if
    the original file omitted them.
    """
    if "failure_class" not in state:
        state["failure_class"] = "none"
    if "resume_count" not in state:
        state["resume_count"] = 0
    if "resume_limit" not in state:
        state["resume_limit"] = DEFAULT_RESUME_LIMIT
    return state


def _check_transition(
    *, current: str, target: str, actor: str,
) -> None:
    """Authoritative legal-transition check.

    Same-state transitions, transitions out of terminal states, and any
    target equal to ``completed``/``accepted`` are all rejected by being
    absent from :data:`ALLOWED_TRANSITIONS`.
    """
    if target not in ATTEMPT_STATES:
        raise AttemptStateError(
            "transition_target_invalid",
            f"unknown target state: {target!r}",
        )
    if actor not in ALLOWED_ACTORS:
        raise AttemptStateError(
            "transition_actor_invalid",
            f"unknown actor {actor!r}; allowed: {sorted(ALLOWED_ACTORS)}",
        )
    if current == target:
        raise AttemptStateError(
            "transition_same_state",
            f"refusing same-state transition: state is already {current!r}",
        )
    if current in TERMINAL_STATES:
        raise AttemptStateError(
            "transition_from_terminal",
            f"cannot transition out of terminal state {current!r}",
        )
    allowed = ALLOWED_TRANSITIONS.get((current, target))
    if allowed is None:
        raise AttemptStateError(
            "transition_illegal",
            f"illegal Attempt transition: {current!r} -> {target!r}",
        )
    if actor not in allowed:
        raise AttemptStateError(
            "transition_actor_forbidden",
            f"actor {actor!r} not permitted for {current!r} -> {target!r}; "
            f"allowed actors: {sorted(allowed)}",
        )


def _append_transition(
    state: dict[str, Any], *, target: str, actor: str, note: str, now: str,
) -> None:
    """Mutate ``state`` by recording a legal transition.

    Caller is responsible for having already run :func:`_check_transition`.
    """
    state["transitions"] = list(state.get("transitions") or []) + [{
        "from": state["state"],
        "to": target,
        "actor": actor,
        "at_utc": now,
        "note": note,
    }]
    state["state"] = target
    state["updated_at_utc"] = now


# ---------------------------------------------------------------------------
# Public controller operations
# ---------------------------------------------------------------------------


def create_attempt(
    *,
    root: Path | str,
    run_id: str,
    attempt_id: str,
    step_id: str | None = None,
    resume_limit: int = DEFAULT_RESUME_LIMIT,
    now_utc: datetime | None = None,
) -> Path:
    """Initialize a fresh Attempt directory.

    Refuses if the target directory already exists, so re-running
    ``init`` cannot silently overwrite a partially-recorded Attempt.
    Returns the resolved Attempt directory path.
    """
    _validate_id(run_id, label="run_id")
    _validate_id(attempt_id, label="attempt_id")
    if step_id is not None:
        _validate_id(step_id, label="step_id")
    if isinstance(resume_limit, bool) or not isinstance(resume_limit, int):
        raise AttemptStateError(
            "resume_limit_invalid",
            f"resume_limit must be a non-negative int, got "
            f"{type(resume_limit).__name__}: {resume_limit!r}",
        )
    if resume_limit < 0:
        raise AttemptStateError(
            "resume_limit_invalid",
            f"resume_limit must be non-negative, got {resume_limit!r}",
        )
    attempt_dir = attempt_dir_for(root, run_id, attempt_id)
    _check_attempt_dir_consistency(
        attempt_dir, run_id=run_id, attempt_id=attempt_id,
    )
    if attempt_dir.exists():
        raise AttemptStateError(
            "attempt_already_exists",
            f"attempt directory already exists: {attempt_dir}",
        )
    now = _utc_now_str(now_utc)
    state = _blank_state(
        run_id=run_id, attempt_id=attempt_id, step_id=step_id, now=now,
        resume_limit=resume_limit,
    )
    attempt_dir.mkdir(parents=True, exist_ok=False)
    _save_state(attempt_dir, state)
    return attempt_dir


def _load_and_check(
    attempt_dir: Path, *, expected_run_id: str | None = None,
) -> dict[str, Any]:
    state = load_state(attempt_dir)
    _verify_state_invariants(state)
    _apply_state_defaults(state)
    if expected_run_id is not None and state.get("run_id") != expected_run_id:
        raise AttemptStateError(
            "run_id_mismatch",
            f"attempt state run_id {state.get('run_id')!r} does not "
            f"match expected {expected_run_id!r}",
        )
    # Path consistency: the on-disk path must agree with the file body.
    _check_attempt_dir_consistency(
        attempt_dir,
        run_id=state["run_id"],
        attempt_id=state["attempt_id"],
    )
    return state


def start_step(
    *,
    attempt_dir: Path,
    step_id: str,
    actor: str = "controller",
    note: str = "",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Transition to ``running`` for ``step_id``.

    Legal from ``initialized`` or ``step_recorded``. The state file is
    only written after the transition has been accepted, so an illegal
    call leaves the JSON byte-identical.
    """
    _validate_id(step_id, label="step_id")
    state = _load_and_check(attempt_dir)
    _check_transition(current=state["state"], target="running", actor=actor)
    now = _utc_now_str(now_utc)
    new_state = dict(state)
    new_state["step_id"] = step_id
    _append_transition(
        new_state, target="running", actor=actor, note=note, now=now,
    )
    _save_state(attempt_dir, new_state)
    return new_state


def record_step(
    *,
    attempt_dir: Path,
    step_id: str,
    exit_code: int,
    claimed_modified_files: Iterable[str],
    observed_modified_files: Iterable[str],
    actor: str = "controller",
    note: str = "",
    now_utc: datetime | None = None,
    structured_output: dict[str, Any] | None = None,
    process_observation: dict[str, Any] | None = None,
    invocation_ref: dict[str, Any] | None = None,
    git_observation: dict[str, Any] | None = None,
    scope_check: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a step result and transition ``running`` -> ``step_recorded``.

    The two file lists are normalized and stored separately so divergence
    between claim and observation remains auditable. A per-step result
    JSON is also persisted under ``results/`` for downstream reviewers.

    B2 extension (additive, fully backward compatible):

    * ``structured_output`` — when supplied, a dict matching the
      ``claude_structured_output`` block in
      ``schemas/executor_result.schema.json`` is embedded into the per-step
      result JSON. The result-file schema version is bumped to 3 in that
      case; otherwise it stays at 1 for backward-compatible fake-executor
      records.
    * ``process_observation`` — when supplied, a dict matching the
      ``claude_process_observation`` block (PID, exit code, event count,
      last event time, termination reason, etc.) is embedded as a
      Controller-observed field set kept SEPARATE from the candidate's
      structured output.
    * ``invocation_ref`` — the optional adapter invocation identity link
      already documented for schema v2.

    None of these fields touch the Attempt state JSON; that record stays
    at schema 1 / 2 per the B1 contract.
    """
    _validate_id(step_id, label="step_id")
    if not isinstance(exit_code, int) or isinstance(exit_code, bool):
        raise AttemptStateError(
            "exit_code_invalid",
            f"exit_code must be an int, got {type(exit_code).__name__}",
        )
    claimed = normalize_relative_path_list(
        claimed_modified_files, label="claimed_modified_files",
    )
    observed = normalize_relative_path_list(
        observed_modified_files, label="observed_modified_files",
    )

    state = _load_and_check(attempt_dir)
    _check_transition(
        current=state["state"], target="step_recorded", actor=actor,
    )

    now = _utc_now_str(now_utc)
    index = len(state.get("steps") or [])
    result_rel_path = (
        Path("results") / f"step-{index:04d}-{step_id}.json"
    ).as_posix()

    step_entry = {
        "step_id": step_id,
        "at_utc": now,
        "claimed_modified_files": list(claimed),
        "observed_modified_files": list(observed),
        "exit_code": exit_code,
        "note": note,
    }

    result_doc: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "step_id": step_id,
        "exit_code": exit_code,
        "claimed_modified_files": list(claimed),
        "observed_modified_files": list(observed),
        "recorded_at_utc": now,
    }
    # Adapter-driven (B2) optional fields. We bump the result schema to
    # version 3 only when at least one of these is supplied; legacy
    # fake-executor records remain schema_version=1 forever.
    has_b2 = (
        structured_output is not None
        or process_observation is not None
    )
    if has_b2:
        result_doc["schema_version"] = RESULT_SCHEMA_VERSION_B2
        if structured_output is not None:
            if not isinstance(structured_output, dict):
                raise AttemptStateError(
                    "structured_output_invalid",
                    "structured_output must be a dict",
                )
            result_doc["claude_structured_output"] = dict(structured_output)
        if process_observation is not None:
            if not isinstance(process_observation, dict):
                raise AttemptStateError(
                    "process_observation_invalid",
                    "process_observation must be a dict",
                )
            result_doc["claude_process_observation"] = dict(process_observation)
    if invocation_ref is not None:
        if not isinstance(invocation_ref, dict):
            raise AttemptStateError(
                "invocation_ref_invalid",
                "invocation_ref must be a dict",
            )
        if result_doc["schema_version"] < 2:
            result_doc["schema_version"] = 2
        result_doc["claude_adapter_invocation_ref"] = dict(invocation_ref)
    # Phase B3 — additive optional blocks. They live on schema-3
    # records only; legacy fake-executor records remain schema 1.
    if git_observation is not None:
        if not isinstance(git_observation, dict):
            raise AttemptStateError(
                "git_observation_invalid",
                "git_observation must be a dict",
            )
        result_doc["schema_version"] = max(
            int(result_doc["schema_version"]), RESULT_SCHEMA_VERSION_B2,
        )
        result_doc["claude_git_observation"] = dict(git_observation)
    if scope_check is not None:
        if not isinstance(scope_check, dict):
            raise AttemptStateError(
                "scope_check_invalid",
                "scope_check must be a dict",
            )
        result_doc["schema_version"] = max(
            int(result_doc["schema_version"]), RESULT_SCHEMA_VERSION_B2,
        )
        result_doc["claude_scope_check"] = dict(scope_check)

    new_state = dict(state)
    new_state["step_id"] = step_id
    new_state["exit_code"] = exit_code
    new_state["result_path"] = result_rel_path
    new_state["steps"] = list(state.get("steps") or []) + [step_entry]
    # Cumulative claimed / observed lists, dedupe preserve order.
    new_state["claimed_modified_files"] = _merge_dedupe(
        state.get("claimed_modified_files") or [], claimed,
    )
    new_state["observed_modified_files"] = _merge_dedupe(
        state.get("observed_modified_files") or [], observed,
    )
    _append_transition(
        new_state, target="step_recorded", actor=actor, note=note, now=now,
    )

    # Two-step write: first the per-step result, then the state file. If
    # the per-step write fails we surface the error before the state
    # transition is persisted, leaving the Attempt JSON byte-identical.
    result_path = step_result_path(attempt_dir, index, step_id)
    _atomic_write_text(
        result_path, _serialize_state(result_doc),
        containment_root=attempt_dir,
    )
    _save_state(attempt_dir, new_state)
    return new_state


def _merge_dedupe(existing: list[str], new: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in list(existing) + list(new):
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def finalize(
    *,
    attempt_dir: Path,
    target: str,
    actor: str = "controller",
    note: str = "",
    failure_class: str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Drive the Attempt into a terminal state.

    ``target`` must be one of ``candidate_completed``, ``failed``, or
    ``aborted``. Per the controller contract, ``completed`` and
    ``accepted`` are not valid targets — they would be silently rejected
    by :func:`_check_transition` regardless because no entry in
    :data:`ALLOWED_TRANSITIONS` produces them.

    ``failure_class`` is optional and recorded SEPARATELY from ``state``
    so failure-mode classification never leaks into the state machine.
    Defaults: ``"none"`` for ``candidate_completed``,
    ``"failed_nonresumable"`` for ``failed`` (caller may override with a
    resumable class such as ``"interrupted_resumable"``), and ``"none"``
    for ``aborted``. Any explicit value must be a member of
    :data:`FAILURE_CLASSES`.

    Fail-closed guard on ``candidate_completed``: the state machine on its
    own only enforces ``step_recorded -> candidate_completed``, which is
    silent about whether the most recently recorded step actually exited
    cleanly. To prevent ``start_step -> record_step(exit_code != 0) ->
    finalize(target="candidate_completed")`` from being silently accepted,
    this method also requires that the last entry in ``state["steps"]``
    exists and carries ``exit_code == 0`` whenever ``target ==
    "candidate_completed"``. Refusal raises :class:`AttemptStateError`
    BEFORE any write, so the on-disk ``attempt.json`` is left
    byte-identical, no transition is appended, and the state stays at
    ``step_recorded``. ``failed`` and ``aborted`` are unaffected.
    """
    if target not in TERMINAL_STATES:
        raise AttemptStateError(
            "transition_target_invalid",
            f"finalize target must be one of {sorted(TERMINAL_STATES)}, "
            f"got {target!r}",
        )
    if failure_class is not None and failure_class not in FAILURE_CLASSES:
        raise AttemptStateError(
            "failure_class_invalid",
            f"failure_class must be one of {sorted(FAILURE_CLASSES)}, "
            f"got {failure_class!r}",
        )
    state = _load_and_check(attempt_dir)
    _check_transition(current=state["state"], target=target, actor=actor)
    if target == "candidate_completed":
        steps = state.get("steps") or []
        if not steps:
            raise AttemptStateError(
                "candidate_completed_without_step",
                "candidate_completed requires at least one recorded step "
                "with exit_code == 0",
            )
        last_exit = steps[-1].get("exit_code")
        if (
            not isinstance(last_exit, int)
            or isinstance(last_exit, bool)
            or last_exit != 0
        ):
            raise AttemptStateError(
                "candidate_completed_requires_zero_exit",
                f"candidate_completed requires the most recent step "
                f"exit_code to be 0, got {last_exit!r}",
            )
    now = _utc_now_str(now_utc)
    new_state = dict(state)
    if failure_class is not None:
        resolved_failure_class = failure_class
    elif target == "failed":
        resolved_failure_class = "failed_nonresumable"
    else:
        resolved_failure_class = "none"
    new_state["failure_class"] = resolved_failure_class
    _append_transition(
        new_state, target=target, actor=actor, note=note, now=now,
    )
    _save_state(attempt_dir, new_state)
    return new_state


def resume_attempt(
    *,
    attempt_dir: Path,
    step_id: str,
    actor: str = "controller",
    note: str = "",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Take a *failed* Attempt back to ``running`` under the resume budget.

    Preconditions, all enforced fail-closed:

    * Current ``state`` must equal ``"failed"``.
    * Current ``failure_class`` must be in
      :data:`RESUMABLE_FAILURE_CLASSES`. Non-resumable classes (e.g.
      ``protocol_failure``, ``scope_violation``,
      ``blocked_executor_failure``) are refused.
    * ``resume_count`` must be strictly less than ``resume_limit``.
      Once the budget is exhausted the controller refuses AND promotes
      ``failure_class`` to ``"blocked_executor_failure"`` so the audit
      trail records that further resumes are no longer permitted.

    On success: ``resume_count`` is incremented, ``failure_class`` is
    reset to ``"none"``, and a ``failed -> running`` transition is
    appended (this carve-out is deliberately NOT in
    :data:`ALLOWED_TRANSITIONS` so :func:`start_step` continues to refuse
    to run from terminal states).
    """
    _validate_id(step_id, label="step_id")
    state = _load_and_check(attempt_dir)
    if actor not in ALLOWED_ACTORS:
        raise AttemptStateError(
            "transition_actor_invalid",
            f"unknown actor {actor!r}; allowed: {sorted(ALLOWED_ACTORS)}",
        )
    if state["state"] != "failed":
        raise AttemptStateError(
            "resume_not_failed",
            f"resume requires state == 'failed', got {state['state']!r}",
        )
    fc = state.get("failure_class", "none")
    if fc not in RESUMABLE_FAILURE_CLASSES:
        raise AttemptStateError(
            "resume_not_resumable",
            f"failure_class {fc!r} is not resumable; "
            f"resumable classes: {sorted(RESUMABLE_FAILURE_CLASSES)}",
        )
    resume_count = int(state.get("resume_count", 0))
    resume_limit = int(state.get("resume_limit", DEFAULT_RESUME_LIMIT))
    if resume_count >= resume_limit:
        # Promote to blocked_executor_failure so the trail records that no
        # further resume is permitted, then refuse. The state stays
        # ``failed`` — only ``failure_class`` is updated. This single
        # write is atomic; the original error is then surfaced to the
        # caller without a partial in-flight transition.
        now = _utc_now_str(now_utc)
        new_state = dict(state)
        new_state["failure_class"] = "blocked_executor_failure"
        new_state["updated_at_utc"] = now
        _save_state(attempt_dir, new_state)
        raise AttemptStateError(
            "resume_limit_exceeded",
            f"resume_count={resume_count} has reached resume_limit="
            f"{resume_limit}; failure_class promoted to "
            f"'blocked_executor_failure'",
        )

    now = _utc_now_str(now_utc)
    new_state = dict(state)
    new_state["step_id"] = step_id
    new_state["resume_count"] = resume_count + 1
    new_state["failure_class"] = "none"
    # Manually append the carve-out transition so the audit trail records
    # the actor and note, without needing to permit ``failed -> running``
    # for the standard ``start_step`` path.
    new_state["transitions"] = list(state.get("transitions") or []) + [{
        "from": "failed",
        "to": "running",
        "actor": actor,
        "at_utc": now,
        "note": note or "resume",
    }]
    new_state["state"] = "running"
    new_state["updated_at_utc"] = now
    _save_state(attempt_dir, new_state)
    return new_state


# ---------------------------------------------------------------------------
# Fake executor backend (the only execution backend in this module)
# ---------------------------------------------------------------------------


def run_fake_executor(
    *,
    attempt_dir: Path,
    step_id: str,
    exit_code: int,
    claimed_modified_files: Iterable[str],
    observed_modified_files: Iterable[str],
    note: str = "",
    failure_class: str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Run a deterministic fake step and drive Attempt state accordingly.

    Sequence:

    1. ``start_step`` to enter ``running``.
    2. ``record_step`` to enter ``step_recorded``.
    3. If ``exit_code == 0`` and the controller has been asked to finalize
       (which is the v0 default), drive to ``candidate_completed``;
       otherwise drive to ``failed``.

    ``failure_class`` is forwarded to :func:`finalize`. When ``exit_code``
    is non-zero the caller may pass a resumable class such as
    ``"interrupted_resumable"``; otherwise the default is
    ``"failed_nonresumable"``.

    This is the only execution backend. There is no Claude CLI call or
    real-model invocation anywhere in the controller — tests rely on
    this purity.
    """
    if not isinstance(exit_code, int) or isinstance(exit_code, bool):
        raise AttemptStateError(
            "exit_code_invalid",
            f"exit_code must be an int, got {type(exit_code).__name__}",
        )
    start_step(
        attempt_dir=attempt_dir, step_id=step_id, note=note, now_utc=now_utc,
    )
    record_step(
        attempt_dir=attempt_dir,
        step_id=step_id,
        exit_code=exit_code,
        claimed_modified_files=claimed_modified_files,
        observed_modified_files=observed_modified_files,
        note=note,
        now_utc=now_utc,
    )
    target = "candidate_completed" if exit_code == 0 else "failed"
    return finalize(
        attempt_dir=attempt_dir, target=target, note=note,
        failure_class=failure_class, now_utc=now_utc,
    )


# ---------------------------------------------------------------------------
# Phase B2 — Claude-compatible execution entry point
# ---------------------------------------------------------------------------
#
# The controller stays backend-agnostic: it never imports a real-model
# backend at module load. ``run_claude_executor`` lazy-imports helpers
# from the executor_adapters package so the test that pins
# ``tools/wiki_executor.py`` source to be free of real-model imports
# keeps passing. The orchestration here owns ONLY the Attempt state
# transitions; the adapter package owns the subprocess launch, stdout
# JSONL byte-for-byte capture, stderr separation, ``command.json`` /
# ``process.json`` writes, and structured-result validation.
#
# Fail-closed policy (per §12 of the Phase B Goal Execution Index):
#   * exit 0 with missing/malformed result -> failed, protocol_failure
#   * exit 0 with valid result            -> candidate_completed
#   * non-zero exit                       -> failed (failure_class
#     defaulting to non-resumable; the caller may pass a resumable class
#     such as ``interrupted_resumable`` when appropriate, mirroring the
#     fake-executor entry point)


def run_claude_executor(
    *,
    attempt_dir: Path,
    step_id: str,
    argv: Sequence[str],
    invocation_identity: dict[str, Any],
    session_id: str | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | str | None = None,
    timeout_seconds: float | None = None,
    note: str = "",
    now_utc: datetime | None = None,
    popen_factory: Any = None,
    # ------------------------------------------------------------------
    # Phase B3 additions (all optional; defaults preserve B2 behaviour).
    # ------------------------------------------------------------------
    resume: bool = False,
    repository_root: Path | str | None = None,
    allowed_write_paths: Sequence[str] | None = None,
    forbidden_write_paths: Sequence[str] | None = None,
    git_runner: Any = None,
) -> dict[str, Any]:
    """Run a Claude-compatible executable via the executor adapter package.

    The controller orchestrates the full Attempt lifecycle:

    1. Refuse if the Attempt directory carries any file the controller
       did not write itself (``attempt_dir_dirty`` / ``path_escape``).
    2. Persist ``command.json`` with the redacted argv + immutable
       invocation identity. Caller must already have validated the
       identity through the adapter's preflight; this entry point only
       persists what it was given.
    3. Transition Attempt to ``running``.
    4. Launch the subprocess via the adapter's ``run_claude_subprocess``
       helper. stdout JSONL is copied byte-for-byte to ``events.jsonl``
       while every line is parsed independently; stderr is copied
       byte-for-byte to ``stderr.log``.
    5. Persist ``process.json`` with the controller-observed PID, start
       and end timestamps, exit code, event count, last event time, and
       termination reason.
    6. Record the step result, embedding the candidate's structured
       output (when valid) and the controller's process observation as
       SEPARATE fields. The two never silently reconcile.
    7. Drive the Attempt to ``candidate_completed`` (only when exit==0
       and a valid structured result was observed) or ``failed``
       otherwise. Exit 0 with a missing/malformed result is recorded as
       ``protocol_failure``.

    Returns the final Attempt state dict.
    """
    # Lazy import: keeps ``tools/wiki_executor.py`` free of real-model
    # imports at module load time. Tests that scan the source for
    # forbidden-import literals continue to pass.
    from tools.executor_adapters import (
        AdapterError,
        INVOCATION_IDENTITY_FIELDS,
        assert_attempt_dir_clean,
        classify_scope_violations,
        compute_identity_digest,
        compute_observed_files,
        hint_failure_class_from_outcome,
        observed_paths_only,
        read_command_artifact,
        run_claude_subprocess,
        verify_identity_match,
        write_command_artifact,
        write_process_artifact,
    )

    if not isinstance(invocation_identity, dict):
        raise AttemptStateError(
            "invocation_identity_invalid",
            "invocation_identity must be a dict",
        )
    if not argv or not all(isinstance(a, str) for a in argv):
        raise AttemptStateError(
            "command_vector_invalid",
            "argv must be a non-empty sequence of str",
        )

    # ------------------------------------------------------------------
    # Phase B3 — resume identity binding.
    #
    # When ``resume=True``, the caller is asking the controller to
    # reuse an existing Attempt directory under the same Claude session.
    # We refuse the launch outright unless every immutable identity
    # field matches what was persisted on the original launch. The
    # standard cleanliness check still runs because the permitted set
    # covers all legitimate B2 artefacts (command.json, process.json,
    # events.jsonl, stderr.log, results/) — only stray files or
    # swapped-in symlinks trip it.
    # ------------------------------------------------------------------
    try:
        assert_attempt_dir_clean(attempt_dir)
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc
    if resume:
        try:
            persisted = read_command_artifact(attempt_dir)
        except AdapterError as exc:
            raise AttemptStateError(exc.code, exc.message) from exc
        # B3 fail-closed digest binding (P1-Safety). Resume identity is
        # immutable and digest-bound: a tampered or legacy-sparse
        # ``command.json`` cannot be allowed to bypass checks for
        # worktree / executor / allowed-path drift. We therefore refuse
        # the launch BEFORE any subprocess is started or any artefact is
        # rewritten if any of the following hold:
        #   * ``invocation_identity`` is missing or not a dict;
        #   * any field in INVOCATION_IDENTITY_FIELDS is missing on the
        #     persisted identity;
        #   * ``invocation_identity_digest`` is missing on command.json;
        #   * the persisted digest does not equal
        #     ``compute_identity_digest`` of the persisted identity.
        # Each refusal raises an ``AttemptStateError`` whose code names
        # the failure mode and leaves command.json byte-identical.
        persisted_identity = persisted.get("invocation_identity")
        if not isinstance(persisted_identity, dict):
            raise AttemptStateError(
                "invocation_identity_missing",
                "resume rejected: command.json lacks 'invocation_identity'",
            )
        missing_persisted_fields = [
            k for k in INVOCATION_IDENTITY_FIELDS
            if k not in persisted_identity
        ]
        if missing_persisted_fields:
            raise AttemptStateError(
                "identity_drift",
                "resume rejected: persisted invocation_identity is missing "
                f"required fields {sorted(missing_persisted_fields)}",
            )
        persisted_digest = persisted.get("invocation_identity_digest")
        if not isinstance(persisted_digest, str) or not persisted_digest:
            raise AttemptStateError(
                "invocation_identity_digest_missing",
                "resume rejected: command.json lacks "
                "'invocation_identity_digest'",
            )
        recomputed_digest = compute_identity_digest(persisted_identity)
        if persisted_digest != recomputed_digest:
            raise AttemptStateError(
                "invocation_identity_digest_mismatch",
                "resume rejected: command.json invocation_identity_digest "
                f"does not match canonical digest of persisted identity "
                f"(persisted={persisted_digest!r}, "
                f"recomputed={recomputed_digest!r})",
            )
        try:
            verify_identity_match(
                persisted=persisted_identity,
                current=invocation_identity,
            )
        except AdapterError as exc:
            raise AttemptStateError(exc.code, exc.message) from exc
        # Session ID drift is an additional safety net: even when the
        # caller forgot to thread the session through ``invocation_
        # identity``, a different ``session_id`` argument here means a
        # different on-the-wire ``--resume`` target than the original
        # launch. Reject that explicitly so the audit trail names the
        # field that drifted.
        persisted_session = persisted_identity.get("session_id")
        if (
            session_id is not None
            and persisted_session is not None
            and session_id != persisted_session
        ):
            raise AttemptStateError(
                "identity_drift",
                "resume rejected: session_id drift "
                f"(persisted={persisted_session!r}, current={session_id!r})",
            )

    # Persist command.json BEFORE the subprocess launches so a launch
    # failure still leaves a complete invocation record. The adapter's
    # write helper goes through the same atomic-write + containment
    # primitives as state.json.
    try:
        write_command_artifact(
            attempt_dir,
            argv=argv,
            invocation_identity=invocation_identity,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # When resuming, ``resume_attempt`` has already advanced the state
    # to ``running`` via the explicit carve-out, so a fresh
    # ``start_step`` would be illegal. Skip it on resume; the new step
    # bookkeeping is recorded by ``record_step`` after the subprocess
    # exits.
    if not resume:
        start_step(
            attempt_dir=attempt_dir, step_id=step_id, note=note,
            now_utc=now_utc,
        )

    try:
        outcome = run_claude_subprocess(
            argv=argv,
            attempt_dir=attempt_dir,
            env=env,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            popen_factory=popen_factory,
        )
    except AdapterError as exc:
        # Adapter rejected the request before launching (e.g. invalid
        # argv shape). Preserve the Attempt state at ``running`` and
        # surface a structured error; the caller can then drive the
        # Attempt to ``failed`` explicitly. We deliberately do NOT
        # silently transition here so the audit trail records what the
        # caller did.
        raise AttemptStateError(exc.code, exc.message) from exc

    try:
        write_process_artifact(
            attempt_dir, outcome=outcome, session_id=session_id,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Phase B3 — Controller-observed Git state and scope check.
    #
    # ``observed_modified_files`` is now computed authoritatively from
    # ``git status --porcelain=v1 -z`` against the supplied repository
    # root. Renames contribute both old and new paths so a candidate
    # cannot ``git mv`` a forbidden file out of the allowed set
    # silently. Scope-check is performed BEFORE the Attempt finalizes
    # so a forbidden/out-of-scope path produces ``scope_violation`` and
    # prevents ``candidate_completed`` regardless of process exit code.
    # The two arrays (claimed vs observed) remain separate; the
    # divergence is preserved as evidence rather than silently
    # reconciled.
    # ------------------------------------------------------------------
    observed_files: list[str] = []
    git_entries: list[dict[str, Any]] = []
    git_observation_error: str | None = None
    scope_violations: list[dict[str, str]] = []
    if repository_root is not None:
        try:
            git_entries = compute_observed_files(
                repository_root, git_runner=git_runner,
            )
            observed_files = observed_paths_only(git_entries)
        except AdapterError as exc:
            # Failure to query Git is recorded but does not on its own
            # promote scope_violation; the controller still records the
            # process outcome. Reviewers see ``git_observation_error``
            # next to the empty observation list and can re-run.
            git_observation_error = f"{exc.code}: {exc.message}"
    if allowed_write_paths is not None:
        scope_violations = classify_scope_violations(
            observed_paths=observed_files,
            allowed_write_paths=list(allowed_write_paths),
            forbidden_write_paths=list(forbidden_write_paths or ()),
        )

    # Build the per-step bookkeeping. Claimed files come from the
    # candidate's structured output (when the run produced one);
    # observed files come from the authoritative Git state captured
    # above. The two arrays remain separate as required.
    claimed_files: list[str] = []
    structured_doc: dict[str, Any] | None = None
    if outcome.final_result is not None:
        claimed_files = list(outcome.final_result.get(
            "claimed_modified_files", [],
        ))
        structured_doc = outcome.final_result

    process_obs: dict[str, Any] = {
        "exit_code": outcome.exit_code,
        "event_count": outcome.event_count,
        "result_event_count": outcome.result_event_count,
        "malformed_event_count": outcome.malformed_event_count,
        "last_event_at_utc": outcome.last_event_at_utc,
        "termination_reason": outcome.termination_reason,
        "stderr_bytes": outcome.stderr_bytes,
    }
    if session_id is not None:
        process_obs["session_id"] = session_id

    # Optional B3 evidence blocks attached to the per-step result.
    git_observation_doc = _build_git_observation_doc(
        repository_root=repository_root,
        git_entries=git_entries,
        observed_files=observed_files,
        error=git_observation_error,
    )
    scope_check_doc = _build_scope_check_doc(
        allowed_write_paths=allowed_write_paths,
        forbidden_write_paths=forbidden_write_paths,
        observed_files=observed_files,
        violations=scope_violations,
    )

    record_step(
        attempt_dir=attempt_dir,
        step_id=step_id,
        exit_code=outcome.exit_code,
        claimed_modified_files=claimed_files,
        observed_modified_files=observed_files,
        note=note,
        now_utc=now_utc,
        structured_output=structured_doc,
        process_observation=process_obs,
        git_observation=git_observation_doc,
        scope_check=scope_check_doc,
    )

    # Decide the terminal Attempt state. Scope violations override
    # everything else (even exit 0 with a valid structured result):
    # the Run lifecycle is left untouched and ``candidate_completed``
    # is unreachable for this Attempt.
    if scope_violations:
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class="scope_violation", now_utc=now_utc,
        )
    if outcome.termination_reason == "launch_failed":
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class="launch_failed", now_utc=now_utc,
        )
    if outcome.exit_code != 0:
        # Non-zero exit ALWAYS reaches failed, even when partial files
        # were observed; B2 never silently promotes a non-zero run to
        # candidate_completed. B3 maps documented turn-limit /
        # interrupt subtypes to a resumable failure class so the
        # controller's resume budget can pick them up.
        hint = hint_failure_class_from_outcome(outcome)
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class=hint, now_utc=now_utc,
        )
    if outcome.final_result is None:
        # Exit 0 but missing/malformed result -> protocol_failure.
        # However: a clean turn-limit signal from the candidate is
        # mapped to the resumable ``turn_limit_reached`` class so the
        # standard resume path can pick it up.
        hint = hint_failure_class_from_outcome(outcome)
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class=(hint or "protocol_failure"), now_utc=now_utc,
        )
    if outcome.termination_reason != "exited":
        # Exit 0 with a valid final result but a non-clean stream
        # (malformed line, truncated tail, duplicate result event,
        # interrupted run) is still protocol_failure unless the
        # candidate signalled a documented resumable subtype. Exit 0
        # is necessary but never sufficient.
        hint = hint_failure_class_from_outcome(outcome)
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class=(hint or "protocol_failure"), now_utc=now_utc,
        )
    return finalize(
        attempt_dir=attempt_dir, target="candidate_completed", note=note,
        now_utc=now_utc,
    )


# ---------------------------------------------------------------------------
# Phase B5 — production-mode entry (PR #36)
#
# ``run_claude_production`` is the only sanctioned entry for launching a
# real Claude CLI candidate. It composes the Phase B3 controller logic
# with six fail-closed gates; every gate is independently testable and
# raises a structured :class:`AttemptStateError` (or terminates the
# Attempt with a non-resumable failure_class) before any subprocess starts
# or before any post-run Controller write occurs:
#
#   1A. Production identity completeness (every key in
#       ``PRODUCTION_INVOCATION_IDENTITY_FIELDS``, including
#       ``effective_prompt_sha256``, must be present).
#   1A. ``realpath(cwd) == identity.worktree_realpath``;
#       ``realpath(repository_root) == identity.repository_root_realpath``.
#   1B. ``git rev-parse HEAD == identity.base_commit`` against the
#       candidate worktree; pre-execution clean-tree assertion.
#   1D. Control-plane paths (Run Manifest, Task Packet, Attempt directory,
#       attempt.json, command.json) live OUTSIDE the candidate worktree
#       realpath — symlink/junction/.. traversal cannot bypass this.
#   1F. Task Packet bytes are re-read on disk; their SHA-256 must equal
#       both ``preflight.task_packet_sha256`` and
#       ``identity.task_packet_sha256``; the verified bytes are decoded
#       strict-UTF-8 and used verbatim as the ``claude -p`` prompt; the
#       same digest is bound into the identity as
#       ``effective_prompt_sha256``.
#   1E. A SHA-256 snapshot of the protected control-plane files (Run
#       Manifest, Task Packet, attempt.json, command.json, plus
#       pre-existing process.json / results/*.json on resume) is
#       computed AFTER the Controller's pre-launch writes and BEFORE
#       the subprocess starts; it is re-verified after the subprocess
#       exits and BEFORE any post-run Controller write. Drift maps to
#       failure_class=``control_plane_violation`` plus a Controller-
#       owned receipt under the Attempt directory.
#   1C. Post-execution ``git status`` against the candidate worktree
#       must succeed deterministically. Failure maps to
#       failure_class=``git_observation_failed``; the per-step result
#       records ``observation_complete=false`` and
#       ``scope_status="indeterminate"`` so no scope_pass / candidate_
#       completed conclusion can be reached.
# ---------------------------------------------------------------------------


def _local_realpath(path: Path | str) -> str:
    """Return ``os.path.realpath`` with backslash → slash folding.

    Mirrors the executor adapter's ``_normalise_realpath`` helper without
    an import cycle.
    """
    return os.path.realpath(str(path)).replace("\\", "/")


def run_claude_production(
    *,
    attempt_dir: Path,
    step_id: str,
    preflight: Any,
    invocation_identity: dict[str, Any],
    cwd: Path | str,
    repository_root: Path | str,
    timeout_seconds: float | None = None,
    note: str = "",
    now_utc: datetime | None = None,
    popen_factory: Any = None,
    git_runner: Any = None,
    resume: bool = False,
    json_schema_path: str | None = None,
    env: dict[str, str] | None = None,
    forbidden_write_paths: Sequence[str] = (),
) -> dict[str, Any]:
    """Production-mode entry: launch Claude CLI under all Phase B5 gates.

    Required arguments:

    * ``attempt_dir`` — controller-owned ``.wiki_runs/<RUN-ID>/executor/
      <ATTEMPT-ID>/`` directory.
    * ``step_id`` — logical step identifier under the Run plan.
    * ``preflight`` — a :class:`PreflightRecord` carrying the verified
      executable path, manifest path, task packet path, digests, and
      controller-owned argv ingredients.
    * ``invocation_identity`` — full production identity dict (every key
      in :data:`PRODUCTION_INVOCATION_IDENTITY_FIELDS` is required,
      including ``effective_prompt_sha256``).
    * ``cwd`` — the candidate worktree directory the subprocess runs in.
    * ``repository_root`` — repository root for Git observation; for
      single-worktree setups this is the same path as ``cwd``.

    Returns the final Attempt state dict. Raises
    :class:`AttemptStateError` for any pre-launch refusal; converts
    post-launch control-plane violations and Git-observation failures
    into a non-resumable terminal Attempt.

    Production callers MUST not pass a free-form ``argv``; the argv is
    constructed deterministically from the verified Task Packet bytes
    plus controller-owned argv ingredients drawn from ``preflight`` and
    ``invocation_identity``.
    """
    from tools.executor_adapters import (
        AdapterError,
        PRODUCTION_INVOCATION_IDENTITY_FIELDS,
        assert_attempt_dir_clean,
        assert_production_identity_complete,
        build_command_vector,
        classify_scope_violations,
        compute_control_plane_snapshot,
        compute_identity_digest,
        compute_observed_files,
        hint_failure_class_from_outcome,
        observed_paths_only,
        read_and_verify_task_packet,
        read_command_artifact,
        run_claude_subprocess,
        verify_clean_worktree,
        verify_control_plane_isolated,
        verify_control_plane_snapshot,
        verify_cwd_matches_worktree,
        verify_head_at_commit,
        verify_identity_match,
        verify_repository_root_realpath,
        write_command_artifact,
        write_run_level_incident_receipt,
        write_process_artifact,
    )

    # ------------------------------------------------------------------
    # Gate 1A — identity completeness, cwd binding, repo root binding.
    # ------------------------------------------------------------------
    if not isinstance(invocation_identity, dict):
        raise AttemptStateError(
            "invocation_identity_invalid",
            "invocation_identity must be a dict",
        )
    try:
        assert_production_identity_complete(
            invocation_identity,
            require_fields=PRODUCTION_INVOCATION_IDENTITY_FIELDS,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    try:
        verify_cwd_matches_worktree(
            cwd, invocation_identity["worktree_realpath"],
        )
        verify_repository_root_realpath(
            repository_root,
            invocation_identity["repository_root_realpath"],
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Gate 1B — pre-launch Git baseline against the candidate worktree.
    #
    # ``git rev-parse HEAD`` MUST equal identity.base_commit; the
    # worktree MUST be clean. Both checks run against ``cwd`` (the
    # candidate worktree) so a separate-worktree setup is not blurred
    # into a status check on the main repo.
    # ------------------------------------------------------------------
    try:
        verify_head_at_commit(
            cwd,
            invocation_identity["base_commit"],
            git_runner=git_runner,
        )
        pre_execution_entries = verify_clean_worktree(
            cwd, git_runner=git_runner,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Gate 1D — control-plane / candidate-worktree isolation.
    #
    # Run Manifest, Task Packet, Attempt directory, attempt.json, and
    # command.json all live under ``.wiki_runs/`` (which is gitignored)
    # and MUST be outside the candidate worktree realpath.
    # ------------------------------------------------------------------
    manifest_path = Path(getattr(preflight, "manifest_path", None) or "")
    task_packet_path = Path(
        getattr(preflight, "task_packet_path", None) or "",
    )
    if not str(manifest_path) or not str(task_packet_path):
        raise AttemptStateError(
            "preflight_invalid",
            "production launch rejected: preflight must carry "
            "manifest_path and task_packet_path",
        )
    attempt_state_path_local = attempt_state_path(attempt_dir)
    command_artifact_path = (
        attempt_dir / "command.json"
    )
    control_paths_for_isolation: dict[str, Path] = {
        "manifest_path": manifest_path,
        "task_packet_path": task_packet_path,
        "attempt_dir": Path(attempt_dir),
        "attempt_state": attempt_state_path_local,
        "command_artifact": command_artifact_path,
    }
    try:
        verify_control_plane_isolated(
            candidate_worktree_realpath=invocation_identity[
                "worktree_realpath"
            ],
            paths=control_paths_for_isolation,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Gate 1F — Task Packet binding.
    #
    # Re-read Task Packet bytes; SHA-256 MUST equal both
    # preflight.task_packet_sha256 and identity.task_packet_sha256;
    # additionally, identity.effective_prompt_sha256 MUST equal that
    # digest so the prompt-on-the-wire is provably the verified bytes.
    # The bytes are decoded strict-UTF-8 once and used as the prompt.
    # ------------------------------------------------------------------
    expected_packet_digest = invocation_identity["task_packet_sha256"]
    preflight_packet_digest = getattr(preflight, "task_packet_sha256", None)
    if preflight_packet_digest != expected_packet_digest:
        raise AttemptStateError(
            "task_packet_digest_mismatch",
            "production launch rejected: preflight.task_packet_sha256 "
            f"does not match identity.task_packet_sha256 "
            f"(preflight={preflight_packet_digest!r}, "
            f"identity={expected_packet_digest!r})",
        )
    effective_digest = invocation_identity["effective_prompt_sha256"]
    if effective_digest != expected_packet_digest:
        raise AttemptStateError(
            "task_packet_digest_mismatch",
            "production launch rejected: identity.effective_prompt_sha256 "
            f"must equal identity.task_packet_sha256 in Phase B5 "
            f"(effective={effective_digest!r}, "
            f"task_packet={expected_packet_digest!r})",
        )
    try:
        task_packet_bytes = read_and_verify_task_packet(
            task_packet_path, expected_packet_digest,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc
    try:
        prompt_text = task_packet_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AttemptStateError(
            "task_packet_decode_failed",
            f"task packet bytes are not valid UTF-8: {exc}",
        ) from exc
    if not prompt_text:
        raise AttemptStateError(
            "task_packet_empty",
            "task packet decoded to an empty string; refusing launch",
        )

    # ------------------------------------------------------------------
    # Build argv from controller-owned ingredients (caller cannot pass
    # a free-form argv into this entry).
    # ------------------------------------------------------------------
    executable_path = getattr(preflight, "executable_path", None)
    if not executable_path:
        raise AttemptStateError(
            "preflight_invalid",
            "production launch rejected: preflight.executable_path missing",
        )
    session_id = invocation_identity["session_id"]
    max_turns = invocation_identity["max_turns"]
    worktree_path = invocation_identity["worktree_realpath"]
    try:
        argv = build_command_vector(
            executable_path=executable_path,
            session_id=session_id,
            worktree_path=worktree_path,
            max_turns=max_turns,
            prompt=prompt_text,
            json_schema_path=json_schema_path,
            resume=bool(resume),
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Standard Attempt-directory cleanliness + resume identity binding.
    # On resume, verify against PRODUCTION_INVOCATION_IDENTITY_FIELDS so
    # ``effective_prompt_sha256`` drift is also caught.
    # ------------------------------------------------------------------
    try:
        assert_attempt_dir_clean(attempt_dir)
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc
    if resume:
        try:
            persisted = read_command_artifact(attempt_dir)
        except AdapterError as exc:
            raise AttemptStateError(exc.code, exc.message) from exc
        persisted_identity = persisted.get("invocation_identity")
        if not isinstance(persisted_identity, dict):
            raise AttemptStateError(
                "invocation_identity_missing",
                "resume rejected: command.json lacks 'invocation_identity'",
            )
        missing_persisted_fields = [
            k for k in PRODUCTION_INVOCATION_IDENTITY_FIELDS
            if k not in persisted_identity
        ]
        if missing_persisted_fields:
            raise AttemptStateError(
                "identity_drift",
                "resume rejected: persisted invocation_identity is missing "
                f"production fields {sorted(missing_persisted_fields)}",
            )
        persisted_digest = persisted.get("invocation_identity_digest")
        if not isinstance(persisted_digest, str) or not persisted_digest:
            raise AttemptStateError(
                "invocation_identity_digest_missing",
                "resume rejected: command.json lacks "
                "'invocation_identity_digest'",
            )
        recomputed_digest = compute_identity_digest(persisted_identity)
        if persisted_digest != recomputed_digest:
            raise AttemptStateError(
                "invocation_identity_digest_mismatch",
                "resume rejected: command.json invocation_identity_digest "
                f"does not match canonical digest of persisted identity "
                f"(persisted={persisted_digest!r}, "
                f"recomputed={recomputed_digest!r})",
            )
        try:
            verify_identity_match(
                persisted=persisted_identity,
                current=invocation_identity,
                require_fields=PRODUCTION_INVOCATION_IDENTITY_FIELDS,
            )
        except AdapterError as exc:
            raise AttemptStateError(exc.code, exc.message) from exc
        persisted_session = persisted_identity.get("session_id")
        if (
            session_id is not None
            and persisted_session is not None
            and session_id != persisted_session
        ):
            raise AttemptStateError(
                "identity_drift",
                "resume rejected: session_id drift "
                f"(persisted={persisted_session!r}, current={session_id!r})",
            )

    # ------------------------------------------------------------------
    # Persist command.json, advance the attempt state to ``running``
    # (skipped on resume — resume_attempt has already done it via the
    # explicit failed → running carve-out), then snapshot the protected
    # control plane just before the subprocess starts.
    # ------------------------------------------------------------------
    try:
        write_command_artifact(
            attempt_dir,
            argv=argv,
            invocation_identity=invocation_identity,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    if not resume:
        start_step(
            attempt_dir=attempt_dir, step_id=step_id, note=note,
            now_utc=now_utc,
        )

    # ------------------------------------------------------------------
    # Gate 1E — protected control-plane snapshot.
    #
    # Snapshot is taken AFTER all controller pre-launch writes (command.
    # json, attempt.json running transition) so the post-run verify can
    # detect a subprocess that mutated any protected file. On resume,
    # also include any pre-existing process.json and per-step result
    # files that the prior launch left behind — the candidate must not
    # rewrite them.
    # ------------------------------------------------------------------
    snapshot_paths: dict[str, Path] = {
        "manifest_path": manifest_path,
        "task_packet_path": task_packet_path,
        "attempt_state": attempt_state_path_local,
        "command_artifact": command_artifact_path,
    }
    if resume:
        process_artifact_path = attempt_dir / "process.json"
        if process_artifact_path.is_file():
            snapshot_paths["process_artifact_resume"] = process_artifact_path
        results_dir = attempt_dir / "results"
        if results_dir.is_dir():
            for result_file in sorted(results_dir.glob("step-*.json")):
                if result_file.is_file():
                    snapshot_paths[f"result::{result_file.name}"] = (
                        result_file
                    )
    try:
        pre_snapshot = compute_control_plane_snapshot(snapshot_paths)
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Launch the subprocess. The adapter never raises on non-zero exit;
    # it returns a ``ProcessOutcome`` so the controller can apply its
    # own state-machine policy.
    # ------------------------------------------------------------------
    try:
        outcome = run_claude_subprocess(
            argv=argv,
            attempt_dir=attempt_dir,
            env=env,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            popen_factory=popen_factory,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Gate 1E (post-run) — verify the protected control-plane snapshot
    # BEFORE any post-run Controller write. Drift maps to failure_class
    # ``control_plane_violation`` (non-resumable).
    # ------------------------------------------------------------------
    try:
        drift = verify_control_plane_snapshot(
            pre_snapshot, paths=snapshot_paths,
        )
    except AdapterError as exc:
        # Snapshot computation itself failed post-run — this is also
        # a control-plane violation: we cannot trust the post state.
        drift = {
            "__snapshot_compute_failed__": {
                "pre": None,
                "post": None,
                "reason": f"compute_failed: {exc.code}: {exc.message}",
            },
        }
    if drift:
        # Detect whether attempt.json itself drifted. If so, the on-disk
        # Attempt state is untrusted and the regular finalize path must
        # NOT be invoked: finalize would parse the tampered attempt.json
        # and either commit a forged terminal state or crash on a
        # malformed JSON. A Run-level Controller-owned incident receipt
        # is written instead — never inside the Attempt directory,
        # because writing into a directory we just declared untrusted
        # would simultaneously trust and distrust it.
        attempt_state_drifted = "attempt_state" in drift
        if attempt_state_drifted:
            # attempt.json drift: write the receipt at the Run level
            # (``<run_dir>/executor_incidents/<ATTEMPT-ID>.json``) and
            # raise without calling finalize. The Attempt directory
            # itself is left byte-identical to whatever the subprocess
            # wrote (so reviewers can audit the tampering).
            run_dir = Path(attempt_dir).parent.parent
            attempt_id = Path(attempt_dir).name
            try:
                write_run_level_incident_receipt(
                    run_dir=run_dir,
                    attempt_id=attempt_id,
                    drift=drift,
                    failure_class="control_plane_violation",
                    attempt_state_drifted=True,
                )
            except AdapterError as exc:
                raise AttemptStateError(
                    "control_plane_violation",
                    "control-plane drift detected on attempt.json and "
                    "incident receipt could not be written: drift="
                    f"{sorted(drift.keys())!r}; receipt_error="
                    f"{exc.code}: {exc.message}",
                ) from exc
            raise AttemptStateError(
                "control_plane_violation",
                "control-plane drift detected on attempt.json itself; "
                "Run-level incident receipt written. Drifted labels: "
                f"{sorted(drift.keys())!r}",
            )
        # attempt.json was not drifted: the regular finalize path is
        # safe (the Controller's last sanctioned attempt.json write is
        # still on disk, byte-equal to the snapshot). Finalize as
        # failed/control_plane_violation. No receipt is written —
        # the failure_class on attempt.json carries the audit trail.
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class="control_plane_violation", now_utc=now_utc,
        )

    # ------------------------------------------------------------------
    # Persist process.json (post-run Controller write authorized only
    # after the snapshot verify above).
    # ------------------------------------------------------------------
    try:
        write_process_artifact(
            attempt_dir, outcome=outcome, session_id=session_id,
        )
    except AdapterError as exc:
        raise AttemptStateError(exc.code, exc.message) from exc

    # ------------------------------------------------------------------
    # Gate 1C — post-execution Git observation against the candidate
    # worktree. On failure, finalize as failed/git_observation_failed
    # WITHOUT computing scope; the per-step result records
    # observation_complete=false and scope_status="indeterminate".
    # ------------------------------------------------------------------
    observation_target = invocation_identity["worktree_realpath"]
    observed_files: list[str] = []
    git_entries: list[dict[str, Any]] = []
    git_observation_error: str | None = None
    observation_complete: bool = False
    try:
        git_entries = compute_observed_files(
            cwd, git_runner=git_runner,
        )
        observed_files = observed_paths_only(git_entries)
        observation_complete = True
    except AdapterError as exc:
        git_observation_error = f"{exc.code}: {exc.message}"
        observation_complete = False

    # Build per-step bookkeeping. On observation failure, scope_check
    # carries scope_status="indeterminate" and an empty violations
    # list; observation_complete=false means downstream readers must
    # treat observed_files as untrusted.
    claimed_files: list[str] = []
    structured_doc: dict[str, Any] | None = None
    if outcome.final_result is not None:
        claimed_files = list(outcome.final_result.get(
            "claimed_modified_files", [],
        ))
        structured_doc = outcome.final_result

    process_obs: dict[str, Any] = {
        "exit_code": outcome.exit_code,
        "event_count": outcome.event_count,
        "result_event_count": outcome.result_event_count,
        "malformed_event_count": outcome.malformed_event_count,
        "last_event_at_utc": outcome.last_event_at_utc,
        "termination_reason": outcome.termination_reason,
        "stderr_bytes": outcome.stderr_bytes,
    }
    if session_id is not None:
        process_obs["session_id"] = session_id

    git_observation_doc = _build_git_observation_doc(
        repository_root=cwd,
        git_entries=git_entries,
        observed_files=observed_files,
        error=git_observation_error,
    )
    if git_observation_doc is not None:
        git_observation_doc["observation_complete"] = bool(
            observation_complete
        )
        git_observation_doc["observation_target"] = observation_target

    # Scope evaluation runs ONLY when observation completed; on
    # observation failure, scope_status is forced to "indeterminate".
    allowed_write_paths = list(
        invocation_identity.get("allowed_write_paths", []) or []
    )
    if observation_complete:
        scope_violations = classify_scope_violations(
            observed_paths=observed_files,
            allowed_write_paths=allowed_write_paths,
            forbidden_write_paths=list(forbidden_write_paths or ()),
        )
        if scope_violations:
            scope_status = "violation"
        else:
            scope_status = "pass"
    else:
        scope_violations = []
        scope_status = "indeterminate"

    scope_check_doc = _build_scope_check_doc(
        allowed_write_paths=allowed_write_paths,
        forbidden_write_paths=forbidden_write_paths,
        observed_files=observed_files,
        violations=scope_violations,
    )
    if scope_check_doc is not None:
        scope_check_doc["scope_status"] = scope_status

    record_step(
        attempt_dir=attempt_dir,
        step_id=step_id,
        exit_code=outcome.exit_code,
        claimed_modified_files=claimed_files,
        observed_modified_files=observed_files,
        note=note,
        now_utc=now_utc,
        structured_output=structured_doc,
        process_observation=process_obs,
        git_observation=git_observation_doc,
        scope_check=scope_check_doc,
    )

    # ------------------------------------------------------------------
    # Terminal-state decision tree. Order is significant:
    #   1. observation failure → failed / git_observation_failed.
    #   2. scope_violations → failed / scope_violation.
    #   3. launch_failed / non-zero exit / missing-or-malformed result
    #      / unclean stream → existing logic from run_claude_executor.
    #   4. otherwise → candidate_completed.
    # ------------------------------------------------------------------
    if not observation_complete:
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class="git_observation_failed", now_utc=now_utc,
        )
    if scope_violations:
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class="scope_violation", now_utc=now_utc,
        )
    # Re-use the existing terminal logic from run_claude_executor by
    # importing it at use time. We cannot call run_claude_executor
    # itself because that re-runs subprocess; instead, replicate the
    # decision branches it makes after observation succeeds.
    from tools.executor_adapters import hint_failure_class_from_outcome

    if outcome.termination_reason == "launch_failed":
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class="launch_failed", now_utc=now_utc,
        )
    if outcome.exit_code != 0:
        hint = hint_failure_class_from_outcome(outcome)
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class=hint, now_utc=now_utc,
        )
    if outcome.final_result is None:
        hint = hint_failure_class_from_outcome(outcome)
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class=(hint or "protocol_failure"), now_utc=now_utc,
        )
    if outcome.termination_reason != "exited":
        hint = hint_failure_class_from_outcome(outcome)
        return finalize(
            attempt_dir=attempt_dir, target="failed", note=note,
            failure_class=(hint or "protocol_failure"), now_utc=now_utc,
        )
    return finalize(
        attempt_dir=attempt_dir, target="candidate_completed", note=note,
        now_utc=now_utc,
    )


def _build_git_observation_doc(
    *,
    repository_root: Path | str | None,
    git_entries: list[dict[str, Any]],
    observed_files: list[str],
    error: str | None,
) -> dict[str, Any] | None:
    """Return the per-step ``claude_git_observation`` block, when applicable.

    Skipped (returns ``None``) when no ``repository_root`` was supplied
    — preserving B2 behaviour for callers that do not yet thread Git
    state through. When supplied, the block records the deterministic
    Git command, the parsed entries (status + path + optional old_path
    for renames), the projected path list, and any error string.
    """
    if repository_root is None and not git_entries and error is None:
        return None
    return {
        "repository_root": (
            str(repository_root) if repository_root is not None else None
        ),
        "command": "git status --porcelain=v1 -z --untracked-files=all",
        "entries": list(git_entries),
        "paths": list(observed_files),
        "error": error,
    }


def _build_scope_check_doc(
    *,
    allowed_write_paths: Sequence[str] | None,
    forbidden_write_paths: Sequence[str] | None,
    observed_files: list[str],
    violations: list[dict[str, str]],
) -> dict[str, Any] | None:
    """Return the per-step ``claude_scope_check`` block, when applicable."""
    if allowed_write_paths is None:
        return None
    return {
        "allowed_write_paths": list(allowed_write_paths),
        "forbidden_write_paths": list(forbidden_write_paths or ()),
        "observed_paths": list(observed_files),
        "violations": list(violations),
        "violation_count": len(violations),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_error(exc: AttemptStateError) -> None:
    sys.stderr.write(f"Error: {exc.code}: {exc.message}\n")


def _resolve_attempt_dir(args: argparse.Namespace) -> tuple[Path, str, str]:
    """Resolve and verify the Attempt directory from CLI args.

    Hardening: when ``--attempt-dir`` is supplied alongside ``--root``,
    the resolved Attempt directory MUST lie under the resolved
    ``<root>/.wiki_runs/<RUN-ID>/executor/<ATTEMPT-ID>`` location. An
    absolute path that points outside the supplied root is rejected with
    code ``attempt_dir_outside_root``. This stops a caller from quietly
    redirecting controller writes to an unrelated repository simply by
    passing ``--attempt-dir`` and ignoring ``--root``.
    """
    if args.attempt_dir:
        attempt_dir = Path(args.attempt_dir).resolve()
        parts = attempt_dir.parts
        if (
            len(parts) < 4
            or parts[-4] != ".wiki_runs"
            or parts[-2] != "executor"
        ):
            raise AttemptStateError(
                "attempt_path_invalid",
                "attempt directory must end with "
                ".wiki_runs/<run_id>/executor/<attempt_id>",
            )
        derived_run_id = parts[-3]
        derived_attempt_id = parts[-1]
        # Cross-check IDs derived from the path against any explicit
        # --run-id / --attempt-id flags before reaching the containment
        # check, so a typo surfaces a structured error instead of an
        # opaque mismatch.
        _validate_id(derived_run_id, label="run_id")
        _validate_id(derived_attempt_id, label="attempt_id")
        if args.run_id and args.run_id != derived_run_id:
            raise AttemptStateError(
                "run_id_mismatch",
                f"--run-id {args.run_id!r} does not match attempt directory "
                f"run id {derived_run_id!r}",
            )
        if args.attempt_id and args.attempt_id != derived_attempt_id:
            raise AttemptStateError(
                "attempt_id_mismatch",
                f"--attempt-id {args.attempt_id!r} does not match attempt "
                f"directory attempt id {derived_attempt_id!r}",
            )
        # Containment: the resolved attempt_dir must equal the canonical
        # location under the supplied root. This is the only place where
        # an absolute --attempt-dir outside --root is rejected.
        expected = attempt_dir_for(
            args.root, derived_run_id, derived_attempt_id,
        )
        if attempt_dir != expected:
            raise AttemptStateError(
                "attempt_dir_outside_root",
                f"--attempt-dir {attempt_dir} is not under "
                f"--root {Path(args.root).resolve()} "
                f"(expected {expected})",
            )
        return attempt_dir, derived_run_id, derived_attempt_id
    run_id = _validate_id(args.run_id or "", label="run_id")
    attempt_id = _validate_id(args.attempt_id or "", label="attempt_id")
    attempt_dir = attempt_dir_for(args.root, run_id, attempt_id)
    return attempt_dir, run_id, attempt_id


def cmd_init(args: argparse.Namespace) -> int:
    try:
        run_id = _validate_id(args.run_id or "", label="run_id")
        attempt_id = _validate_id(args.attempt_id or "", label="attempt_id")
        step_id = (
            _validate_id(args.step_id, label="step_id")
            if args.step_id is not None
            else None
        )
        attempt_dir = create_attempt(
            root=args.root,
            run_id=run_id,
            attempt_id=attempt_id,
            step_id=step_id,
            resume_limit=args.resume_limit,
        )
    except AttemptStateError as exc:
        _print_error(exc)
        return 1
    print(f"Initialized attempt: {attempt_dir}")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    try:
        attempt_dir, _, _ = _resolve_attempt_dir(args)
        state = start_step(
            attempt_dir=attempt_dir,
            step_id=args.step_id,
            actor=args.actor,
            note=args.note or "",
        )
    except AttemptStateError as exc:
        _print_error(exc)
        return 1
    print(f"Attempt {state['attempt_id']} -> running (step={args.step_id})")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    try:
        attempt_dir, _, _ = _resolve_attempt_dir(args)
        state = record_step(
            attempt_dir=attempt_dir,
            step_id=args.step_id,
            exit_code=args.exit_code,
            claimed_modified_files=args.claimed or [],
            observed_modified_files=args.observed or [],
            actor=args.actor,
            note=args.note or "",
        )
    except AttemptStateError as exc:
        _print_error(exc)
        return 1
    print(
        f"Attempt {state['attempt_id']} -> step_recorded "
        f"(step={args.step_id}, exit={args.exit_code})"
    )
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    try:
        attempt_dir, _, _ = _resolve_attempt_dir(args)
        state = finalize(
            attempt_dir=attempt_dir,
            target=args.to,
            actor=args.actor,
            note=args.note or "",
            failure_class=args.failure_class,
        )
    except AttemptStateError as exc:
        _print_error(exc)
        return 1
    print(
        f"Attempt {state['attempt_id']} -> {state['state']} "
        f"(failure_class={state.get('failure_class')!r})"
    )
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    try:
        attempt_dir, _, _ = _resolve_attempt_dir(args)
        state = resume_attempt(
            attempt_dir=attempt_dir,
            step_id=args.step_id,
            actor=args.actor,
            note=args.note or "",
        )
    except AttemptStateError as exc:
        _print_error(exc)
        return 1
    print(
        f"Attempt {state['attempt_id']} -> running "
        f"(resume_count={state['resume_count']}/{state['resume_limit']})"
    )
    return 0


def cmd_run_fake(args: argparse.Namespace) -> int:
    try:
        attempt_dir, _, _ = _resolve_attempt_dir(args)
        state = run_fake_executor(
            attempt_dir=attempt_dir,
            step_id=args.step_id,
            exit_code=args.exit_code,
            claimed_modified_files=args.claimed or [],
            observed_modified_files=args.observed or [],
            note=args.note or "",
            failure_class=args.failure_class,
        )
    except AttemptStateError as exc:
        _print_error(exc)
        return 1
    print(
        f"Attempt {state['attempt_id']} -> {state['state']} "
        f"(step={args.step_id}, exit={args.exit_code}, "
        f"failure_class={state.get('failure_class')!r})"
    )
    return 0


def _add_attempt_target_args(p: argparse.ArgumentParser) -> None:
    """Either ``--attempt-dir`` OR (``--root`` + ``--run-id`` + ``--attempt-id``)."""
    p.add_argument(
        "--attempt-dir",
        default=None,
        help="Attempt directory under .wiki_runs/<RUN-ID>/executor/<ATTEMPT-ID>.",
    )
    p.add_argument("--root", default=".", help="Wiki root directory.")
    p.add_argument("--run-id", default=None, help="Wiki Run ID.")
    p.add_argument("--attempt-id", default=None, help="Executor Attempt ID.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generic Executor Controller (PR #24, v0).",
    )
    sub = parser.add_subparsers(dest="command")

    init_p = sub.add_parser("init", help="Initialize a new Attempt directory.")
    init_p.add_argument("--root", default=".", help="Wiki root directory.")
    init_p.add_argument("--run-id", required=True, help="Wiki Run ID.")
    init_p.add_argument(
        "--attempt-id", required=True, help="Executor Attempt ID.",
    )
    init_p.add_argument(
        "--step-id", default=None,
        help="Optional initial Step ID for this Attempt.",
    )
    init_p.add_argument(
        "--resume-limit", type=int, default=DEFAULT_RESUME_LIMIT,
        help=(
            "Maximum number of resumes permitted for this Attempt. "
            f"Default {DEFAULT_RESUME_LIMIT}; the (limit+1)th failure "
            "is promoted to blocked_executor_failure."
        ),
    )

    start_p = sub.add_parser(
        "start", help="Transition Attempt -> running for a step.",
    )
    _add_attempt_target_args(start_p)
    start_p.add_argument("--step-id", required=True, help="Step ID.")
    start_p.add_argument("--actor", default="controller")
    start_p.add_argument("--note", default=None)

    rec_p = sub.add_parser(
        "record", help="Record a step result; running -> step_recorded.",
    )
    _add_attempt_target_args(rec_p)
    rec_p.add_argument("--step-id", required=True)
    rec_p.add_argument("--exit-code", type=int, required=True)
    rec_p.add_argument(
        "--claimed", action="append", default=[],
        help="Path the candidate executor reported it modified (repeatable).",
    )
    rec_p.add_argument(
        "--observed", action="append", default=[],
        help="Path the controller observed as modified (repeatable).",
    )
    rec_p.add_argument("--actor", default="controller")
    rec_p.add_argument("--note", default=None)

    fin_p = sub.add_parser(
        "finalize",
        help="Drive Attempt into a terminal state "
             "(candidate_completed | failed | aborted).",
    )
    _add_attempt_target_args(fin_p)
    fin_p.add_argument(
        "--to", required=True,
        choices=sorted(TERMINAL_STATES),
        help="Terminal target state.",
    )
    fin_p.add_argument("--actor", default="controller")
    fin_p.add_argument("--note", default=None)
    fin_p.add_argument(
        "--failure-class", default=None,
        choices=sorted(FAILURE_CLASSES),
        help="Optional failure_class to record alongside (not as) the terminal state.",
    )

    res_p = sub.add_parser(
        "resume",
        help=(
            "Take a failed, resumable Attempt back to running, subject "
            "to the per-Attempt resume budget."
        ),
    )
    _add_attempt_target_args(res_p)
    res_p.add_argument("--step-id", required=True)
    res_p.add_argument("--actor", default="controller")
    res_p.add_argument("--note", default=None)

    rf_p = sub.add_parser(
        "run-fake",
        help="Run a deterministic fake step end-to-end (no real model).",
    )
    _add_attempt_target_args(rf_p)
    rf_p.add_argument("--step-id", required=True)
    rf_p.add_argument("--exit-code", type=int, required=True)
    rf_p.add_argument("--claimed", action="append", default=[])
    rf_p.add_argument("--observed", action="append", default=[])
    rf_p.add_argument("--note", default=None)
    rf_p.add_argument(
        "--failure-class", default=None,
        choices=sorted(FAILURE_CLASSES),
        help="Optional failure_class to record on a non-zero exit.",
    )

    args = parser.parse_args(argv)

    if args.command == "init":
        return cmd_init(args)
    if args.command == "start":
        return cmd_start(args)
    if args.command == "record":
        return cmd_record(args)
    if args.command == "finalize":
        return cmd_finalize(args)
    if args.command == "resume":
        return cmd_resume(args)
    if args.command == "run-fake":
        return cmd_run_fake(args)

    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(main())
