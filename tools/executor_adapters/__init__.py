"""Executor adapter package — pluggable backends for the Executor Controller.

The :mod:`tools.wiki_executor` controller in v0 has only the built-in
deterministic fake-executor backend. Phase B introduces real backends as a
strictly-bounded *contract* layer first: B1 defined the Claude CLI Adapter
v1 as a pure preflight + command-construction module that does NOT launch
a task model. B2 (this PR) adds streaming process capture, structured
candidate-result validation, and the ``command.json`` / ``process.json`` /
``events.jsonl`` / ``stderr.log`` Attempt-directory artefacts the
controller needs to record a real Claude run. Resume identity binding and
Git-observed scope checking still land in B3.

Anything outside this module that depends on a real-model backend MUST go
through one of the adapter classes / helpers exposed here. The Controller
itself remains backend-agnostic; it never imports a real backend directly.
"""

from __future__ import annotations

from .claude_cli import (  # noqa: F401  (re-exported for callers)
    ADAPTER_PROTOCOL_VERSION,
    AdapterError,
    COMMAND_ARTIFACT_FILENAME,
    ClaudeCommandSpec,
    ClaudeCliAdapter,
    EVENTS_FILENAME,
    GIT_OBSERVATION_STATUSES,
    GitRunner,
    INCIDENTS_SUBDIR_NAME,
    INTERRUPT_RESULT_SUBTYPES,
    INVOCATION_IDENTITY_FIELDS,
    PERMITTED_ATTEMPT_DIRS,
    PERMITTED_ATTEMPT_FILES,
    PROCESS_ARTIFACT_FILENAME,
    PRODUCTION_INVOCATION_IDENTITY_FIELDS,
    ParsedEvent,
    PreflightRecord,
    ProcessOutcome,
    REQUIRED_RESULT_KEYS,
    RESULT_EVENT_TYPE,
    STDERR_FILENAME,
    TERMINATION_REASONS,
    TURN_LIMIT_RESULT_SUBTYPES,
    assert_attempt_dir_clean,
    assert_production_identity_complete,
    build_command_vector,
    build_invocation_identity,
    classify_scope_violations,
    compute_control_plane_snapshot,
    compute_file_sha256,
    compute_identity_digest,
    compute_observed_files,
    git_capture_base_commit,
    hint_failure_class_from_outcome,
    observed_paths_only,
    read_and_verify_task_packet,
    read_command_artifact,
    redact_command_vector,
    run_claude_subprocess,
    validate_structured_result,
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

__all__ = [
    "ADAPTER_PROTOCOL_VERSION",
    "AdapterError",
    "COMMAND_ARTIFACT_FILENAME",
    "ClaudeCommandSpec",
    "ClaudeCliAdapter",
    "EVENTS_FILENAME",
    "GIT_OBSERVATION_STATUSES",
    "GitRunner",
    "INCIDENTS_SUBDIR_NAME",
    "INTERRUPT_RESULT_SUBTYPES",
    "INVOCATION_IDENTITY_FIELDS",
    "PERMITTED_ATTEMPT_DIRS",
    "PERMITTED_ATTEMPT_FILES",
    "PROCESS_ARTIFACT_FILENAME",
    "PRODUCTION_INVOCATION_IDENTITY_FIELDS",
    "ParsedEvent",
    "PreflightRecord",
    "ProcessOutcome",
    "REQUIRED_RESULT_KEYS",
    "RESULT_EVENT_TYPE",
    "STDERR_FILENAME",
    "TERMINATION_REASONS",
    "TURN_LIMIT_RESULT_SUBTYPES",
    "assert_attempt_dir_clean",
    "assert_production_identity_complete",
    "build_command_vector",
    "build_invocation_identity",
    "classify_scope_violations",
    "compute_control_plane_snapshot",
    "compute_file_sha256",
    "compute_identity_digest",
    "compute_observed_files",
    "git_capture_base_commit",
    "hint_failure_class_from_outcome",
    "observed_paths_only",
    "read_and_verify_task_packet",
    "read_command_artifact",
    "redact_command_vector",
    "run_claude_subprocess",
    "validate_structured_result",
    "verify_clean_worktree",
    "verify_control_plane_isolated",
    "verify_control_plane_snapshot",
    "verify_cwd_matches_worktree",
    "verify_head_at_commit",
    "verify_identity_match",
    "verify_repository_root_realpath",
    "write_command_artifact",
    "write_run_level_incident_receipt",
    "write_process_artifact",
]
