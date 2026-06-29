"""Tests for the Codex Supervisor gate validator (Phase C v1).

These tests exercise ``tools/wiki_supervisor.py`` only via its public
surface: the in-process ``validate_record`` for fast unit coverage and
the CLI entry point for the malformed-JSON fail-closed path. No real
network, no real CI, no real PR; every input is a self-contained
JSON record. The validator must reject fail-closed on every form of
contract violation listed in the protocol.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import wiki_supervisor  # noqa: E402


def _valid_record() -> dict:
    """Return a fresh, fully-passing supervisor gate record."""
    return {
        "schema_version": 1,
        "phase_id": "infrastructure-freeze-v1",
        "run_id": "RUN-PHASE-C-CODEX-SUPERVISOR-PROTOCOL-20260618",
        "run_status": "review_required",
        "branch": "phase-c/codex-supervisor-protocol-v1",
        "base_branch": "main",
        "changed_files": [
            "05_Index/Codex Supervisor Protocol.md",
            "tools/wiki_supervisor.py",
            "tests/test_wiki_supervisor.py",
            "99_Audit_Logs/2026-06-18_phase_c_codex_supervisor_protocol.md",
        ],
        "allowed_write_paths": [
            "05_Index/Codex Supervisor Protocol.md",
            "tools/wiki_supervisor.py",
            "tests/test_wiki_supervisor.py",
            "99_Audit_Logs/2026-06-18_phase_c_codex_supervisor_protocol.md",
        ],
        "forbidden_write_paths": [
            "00_Inbox/",
            "01_Raw_Sources/",
            "02_Compiled_Wiki/",
            "03_Projects/",
            "04_Writing/",
            "05_Index/Global Handoff Registry.md",
            "06_Evidence_Cards/",
            "90_Templates/",
            "README.md",
            "AGENTS.md",
            "CLAUDE.md",
            ".github/",
        ],
        "local_validations": [
            {"name": "unittest:test_wiki_supervisor", "status": "pass"},
            {"name": "wiki_supervisor:self_validate_fixture", "status": "pass"},
        ],
        "default_guard": {"errors": 0, "warnings": 0},
        "harness_guard": {"errors": 0, "warnings": 0},
        "scope_check": {"status": "pass"},
        "diff_check": {"status": "pass"},
        "ci": {
            "required_checks": [
                {"name": "build", "status": "success"},
                {"name": "lint", "status": "pass"},
            ],
        },
        "review": {
            "findings": [
                {"severity": "P2", "status": "open"},
                {"severity": "nit", "status": "open"},
            ],
        },
        "mergeability": {"status": "clean"},
    }


def _codes(result: dict) -> list[str]:
    return [err["code"] for err in result.get("errors", [])]


class ValidRecordTests(unittest.TestCase):
    def test_valid_record_passes(self):
        result = wiki_supervisor.validate_record(_valid_record())
        self.assertEqual(result["status"], "pass", msg=result)
        self.assertEqual(result["errors"], [])


class MissingFieldTests(unittest.TestCase):
    def test_missing_required_field_rejects(self):
        record = _valid_record()
        del record["mergeability"]
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("missing_required_field", _codes(result))

    def test_missing_run_status_rejects(self):
        record = _valid_record()
        del record["run_status"]
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("missing_required_field", _codes(result))


class LocalValidationTests(unittest.TestCase):
    def test_failed_local_validation_rejects(self):
        record = _valid_record()
        record["local_validations"][0] = {
            "name": "unittest:test_wiki_supervisor",
            "status": "fail",
        }
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("local_validation_not_pass", _codes(result))

    def test_empty_local_validations_rejects(self):
        record = _valid_record()
        record["local_validations"] = []
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("empty_local_validations", _codes(result))


class GuardErrorTests(unittest.TestCase):
    def test_default_guard_errors_reject(self):
        record = _valid_record()
        record["default_guard"]["errors"] = 1
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("guard_errors_present", _codes(result))

    def test_harness_guard_errors_reject(self):
        record = _valid_record()
        record["harness_guard"]["errors"] = 3
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("guard_errors_present", _codes(result))


class ChangedFileScopeTests(unittest.TestCase):
    def test_out_of_scope_changed_file_rejects(self):
        record = _valid_record()
        record["changed_files"].append("tools/some_other_tool.py")
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("changed_file_not_in_allowed_write_paths", _codes(result))

    def test_forbidden_changed_file_rejects_even_if_also_allowed(self):
        record = _valid_record()
        # Force the forbidden list to win: list the same path in both.
        record["allowed_write_paths"].append("README.md")
        record["changed_files"].append("README.md")
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn(
            "changed_file_in_forbidden_write_paths",
            _codes(result),
        )

    def test_scientific_content_changed_file_rejects(self):
        record = _valid_record()
        # Even if a buggy Run Manifest tried to allow scientific content,
        # the supervisor gate must reject it.
        record["allowed_write_paths"].append("02_Compiled_Wiki/")
        record["changed_files"].append(
            "02_Compiled_Wiki/Concepts/Some Concept.md"
        )
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn(
            "changed_file_scientific_content_path",
            _codes(result),
        )

    def test_empty_changed_files_rejects(self):
        record = _valid_record()
        record["changed_files"] = []
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("empty_changed_files", _codes(result))

    def test_absolute_path_in_changed_files_rejects(self):
        record = _valid_record()
        record["changed_files"].append("/etc/passwd")
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn(
            "changed_file_invalid_path_form",
            _codes(result),
        )

    def test_parent_traversal_rejects(self):
        record = _valid_record()
        record["changed_files"].append("tools/../../escape.py")
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn(
            "changed_file_invalid_path_form",
            _codes(result),
        )


class ReviewTests(unittest.TestCase):
    def test_unresolved_p0_rejects(self):
        record = _valid_record()
        record["review"]["findings"].append(
            {"severity": "P0", "status": "open"}
        )
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("unresolved_blocking_review", _codes(result))

    def test_unresolved_p1_rejects(self):
        record = _valid_record()
        record["review"]["findings"].append(
            {"severity": "P1", "status": "open"}
        )
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("unresolved_blocking_review", _codes(result))

    def test_resolved_p0_passes(self):
        record = _valid_record()
        record["review"]["findings"].append(
            {"severity": "P0", "status": "resolved"}
        )
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "pass", msg=result)


class RunStatusTests(unittest.TestCase):
    def test_in_progress_rejects(self):
        record = _valid_record()
        record["run_status"] = "in_progress"
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("run_status_not_review_required", _codes(result))

    def test_completed_rejects(self):
        # The supervisor gate must be physically incapable of accepting a
        # completed Run as input; completion is lifecycle-gated.
        record = _valid_record()
        record["run_status"] = "completed"
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("run_status_not_review_required", _codes(result))


class MergeabilityTests(unittest.TestCase):
    def test_unmergeable_pr_rejects(self):
        record = _valid_record()
        record["mergeability"]["status"] = "blocked"
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("mergeability_not_clean", _codes(result))

    def test_dirty_pr_rejects(self):
        record = _valid_record()
        record["mergeability"]["status"] = "dirty"
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("mergeability_not_clean", _codes(result))


class CiTests(unittest.TestCase):
    def test_ci_required_check_failure_rejects(self):
        record = _valid_record()
        record["ci"]["required_checks"][0] = {
            "name": "build",
            "status": "failure",
        }
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("ci_check_not_success", _codes(result))

    def test_ci_pending_required_check_rejects(self):
        record = _valid_record()
        record["ci"]["required_checks"].append(
            {"name": "deploy", "status": "pending"}
        )
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("ci_check_not_success", _codes(result))

    def test_ci_no_required_checks_rejects(self):
        record = _valid_record()
        record["ci"]["required_checks"] = []
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("ci_missing_required_checks", _codes(result))


class ScopeAndDiffTests(unittest.TestCase):
    def test_scope_check_not_pass_rejects(self):
        record = _valid_record()
        record["scope_check"] = {"status": "fail"}
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("scope_check_not_pass", _codes(result))

    def test_diff_check_not_pass_rejects(self):
        record = _valid_record()
        record["diff_check"] = {"status": "fail"}
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("diff_check_not_pass", _codes(result))


class SchemaVersionTests(unittest.TestCase):
    def test_unsupported_schema_version_rejects(self):
        record = _valid_record()
        record["schema_version"] = 2
        result = wiki_supervisor.validate_record(record)
        self.assertEqual(result["status"], "reject")
        self.assertIn("unsupported_schema_version", _codes(result))


class CliMalformedJsonTests(unittest.TestCase):
    def test_cli_rejects_malformed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text("{not valid json", encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "wiki_supervisor.py"),
                    "validate-gate",
                    str(path),
                    "--format",
                    "json",
                ],
                cwd=str(ROOT),
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self.assertNotEqual(result.returncode, 0, msg=result.stdout)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "reject")
            self.assertTrue(
                any(e["code"] == "malformed_json" for e in payload["errors"]),
                msg=payload,
            )

    def test_cli_passes_valid_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.json"
            path.write_text(
                json.dumps(_valid_record(), indent=2),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "wiki_supervisor.py"),
                    "validate-gate",
                    str(path),
                    "--format",
                    "json",
                ],
                cwd=str(ROOT),
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "pass")
            self.assertEqual(payload["errors"], [])


class IndependenceTests(unittest.TestCase):
    """The validator MUST NOT mutate its input record."""

    def test_validator_does_not_mutate_input(self):
        record = _valid_record()
        snapshot = copy.deepcopy(record)
        wiki_supervisor.validate_record(record)
        self.assertEqual(record, snapshot)


def _decision_record(**overrides) -> dict:
    record = {
        "schema_version": 1,
        "run_id": "RUN-PHASE-C1",
        "run_status": "review_required",
        "attempt": {
            "state": "candidate_completed",
            "failure_class": "none",
            "resume_count": 0,
            "resume_limit": 2,
        },
        "gate": {"status": "pass", "errors": [], "warnings": []},
        "next_scope_status": "within_current_run",
    }
    record.update(overrides)
    return record


class SupervisorDecisionTests(unittest.TestCase):
    def test_gate_pass_at_review_required_sends_to_validator(self):
        decision = wiki_supervisor.decide_next_action(_decision_record())
        self.assertEqual(decision["decision"], "send_to_validator")
        self.assertEqual(decision["next_required_actor"], "validator")
        self.assertIn("gate_passed", decision["reason_codes"])

    def test_resumable_failure_with_budget_continues_same_execution(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            run_status="in_progress",
            attempt={
                "state": "failed",
                "failure_class": "turn_limit_reached",
                "resume_count": 1,
                "resume_limit": 2,
            },
            gate={"status": "reject", "errors": [
                {"code": "attempt_turn_limit_reached"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision"], "continue_same_execution")
        self.assertEqual(decision["next_required_actor"], "executor")

    def test_failed_tests_require_rework(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            gate={"status": "reject", "errors": [
                {"code": "local_validation_not_pass"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision"], "require_rework")
        self.assertEqual(decision["next_required_actor"], "executor")

    def test_control_plane_violation_stops_execution(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            attempt={
                "state": "failed",
                "failure_class": "control_plane_violation",
                "resume_count": 0,
                "resume_limit": 2,
            },
            gate={"status": "reject", "errors": [
                {"code": "control_plane_violation"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision"], "stop_execution")
        self.assertEqual(decision["next_required_actor"], "governance")

    def test_malformed_or_missing_evidence_escalates_to_user(self):
        decision = wiki_supervisor.decide_next_action({
            "schema_version": 1,
            "run_id": "RUN-PHASE-C1",
        })
        self.assertEqual(decision["decision_status"], "rejected")
        self.assertEqual(decision["decision"], "escalate_to_user")
        self.assertEqual(decision["next_required_actor"], "user")

    def test_discovered_out_of_scope_work_suggests_new_run(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            next_scope_status="requires_new_run",
        ))
        self.assertEqual(decision["decision"], "suggest_new_run")
        self.assertEqual(decision["next_required_actor"], "user")

    def test_scientific_content_mutation_escalates_to_user(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            gate={"status": "reject", "errors": [
                {"code": "changed_file_scientific_content_path"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision"], "escalate_to_user")
        self.assertEqual(decision["next_required_actor"], "user")

    def test_unsafe_gate_error_wins_over_requires_new_run(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            next_scope_status="requires_new_run",
            gate={"status": "reject", "errors": [
                {"code": "changed_file_scientific_content_path"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision"], "escalate_to_user")
        self.assertEqual(decision["next_required_actor"], "user")
        self.assertIn("complete_run", decision["forbidden_next_actions"])
        self.assertIn("merge_pr", decision["forbidden_next_actions"])
        self.assertIn("apply_closure", decision["forbidden_next_actions"])

    def test_unknown_failure_class_rejects_malformed_attempt(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            attempt={
                "state": "candidate_completed",
                "failure_class": "not_a_class",
                "resume_count": 0,
                "resume_limit": 2,
            },
        ))
        self.assertEqual(decision["decision_status"], "rejected")
        self.assertEqual(decision["decision"], "escalate_to_user")
        self.assertIn("invalid_failure_class", decision["reason_codes"])

    def test_gate_missing_errors_or_warnings_rejects_malformed_gate(self):
        for missing_field in ("errors", "warnings"):
            with self.subTest(missing_field=missing_field):
                gate = {"status": "pass", "errors": [], "warnings": []}
                del gate[missing_field]
                decision = wiki_supervisor.decide_next_action(
                    _decision_record(gate=gate)
                )
                self.assertEqual(decision["decision_status"], "rejected")
                self.assertEqual(decision["decision"], "escalate_to_user")
                self.assertIn("malformed_gate", decision["reason_codes"])

    def test_passing_gate_with_errors_rejects_contradictory_gate(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            gate={"status": "pass", "errors": [
                {"code": "local_validation_not_pass"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision_status"], "rejected")
        self.assertEqual(decision["decision"], "escalate_to_user")
        self.assertIn("contradictory_gate_status", decision["reason_codes"])

    def test_completed_run_with_rework_gate_escalates_instead_of_rework(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            run_status="completed",
            gate={"status": "reject", "errors": [
                {"code": "local_validation_not_pass"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision"], "escalate_to_user")
        self.assertEqual(decision["next_required_actor"], "user")
        self.assertIn("closed_run_requires_user_decision", decision["reason_codes"])
        self.assertIn("start_new_attempt", decision["forbidden_next_actions"])

    def test_rejected_gate_with_unclassified_error_escalates(self):
        decision = wiki_supervisor.decide_next_action(_decision_record(
            run_status="in_progress",
            attempt={
                "state": "running",
                "failure_class": "none",
                "resume_count": 0,
                "resume_limit": 2,
            },
            gate={"status": "reject", "errors": [
                {"code": "malformed_guard_block"},
            ], "warnings": []},
        ))
        self.assertEqual(decision["decision"], "escalate_to_user")
        self.assertEqual(decision["next_required_actor"], "user")
        self.assertIn("unclassified_gate_reject", decision["reason_codes"])

    def test_decision_id_is_deterministic(self):
        record = _decision_record()
        first = wiki_supervisor.decide_next_action(record)
        second = wiki_supervisor.decide_next_action(copy.deepcopy(record))
        self.assertEqual(first["decision_id"], second["decision_id"])

    def test_cli_decide_emits_decision_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decision-input.json"
            path.write_text(json.dumps(_decision_record()), encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "wiki_supervisor.py"),
                    "decide",
                    str(path),
                    "--format",
                    "json",
                ],
                cwd=str(ROOT),
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["decision"], "send_to_validator")

    def test_cli_decide_text_format_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decision-input.json"
            path.write_text(json.dumps(_decision_record()), encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "wiki_supervisor.py"),
                    "decide",
                    str(path),
                    "--format",
                    "text",
                ],
                cwd=str(ROOT),
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("decision: send_to_validator", result.stdout)


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _run_manifest(run_id: str = "RUN-PHASE-C2", status: str = "review_required") -> dict:
    return {
        "schema_version": 2,
        "run_id": run_id,
        "task_type": "infrastructure_freeze",
        "stage": "phase_c2_supervisor_integration_audit",
        "executor": "codex",
        "objective": "Test supervisor integration.",
        "base_commit": "a" * 40,
        "created_at_utc": "2026-06-20T00:00:00Z",
        "updated_at_utc": "2026-06-20T00:00:00Z",
        "allowed_write_paths": ["tools/wiki_supervisor.py"],
        "forbidden_write_paths": [],
        "acceptance_criteria": ["decision produced"],
        "status": status,
        "status_history": [],
        "primary_role": "governance",
        "validator": "chatgpt",
    }


def _attempt_state(
    run_id: str = "RUN-PHASE-C2",
    state: str = "candidate_completed",
    failure_class: str = "none",
    resume_count: int = 0,
    resume_limit: int = 2,
) -> dict:
    return {
        "schema_version": 2,
        "run_id": run_id,
        "attempt_id": "ATT-C2",
        "state": state,
        "failure_class": failure_class,
        "resume_count": resume_count,
        "resume_limit": resume_limit,
        "created_at_utc": "2026-06-20T00:00:00Z",
        "updated_at_utc": "2026-06-20T00:00:00Z",
        "transitions": [],
        "steps": [],
        "claimed_modified_files": [],
        "observed_modified_files": [],
    }


class SupervisorDecisionIntegrationTests(unittest.TestCase):
    def test_decide_from_files_sends_clean_run_to_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _write_json(root / "run.json", _run_manifest())
            attempt = _write_json(root / "attempt.json", _attempt_state())
            gate = _write_json(
                root / "gate.json",
                {"status": "pass", "errors": [], "warnings": []},
            )

            decision = wiki_supervisor.decide_from_files(
                run_path=run,
                attempt_path=attempt,
                gate_path=gate,
            )

            self.assertEqual(decision["decision"], "send_to_validator")
            self.assertEqual(
                decision["evidence_summary"]["run_status"],
                "review_required",
            )
            self.assertEqual(
                decision["evidence_summary"]["attempt_state"],
                "candidate_completed",
            )

    def test_decide_from_files_preserves_resumable_attempt_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _write_json(root / "run.json", _run_manifest(status="in_progress"))
            attempt = _write_json(root / "attempt.json", _attempt_state(
                state="failed",
                failure_class="turn_limit_reached",
                resume_count=0,
                resume_limit=2,
            ))
            gate = _write_json(
                root / "gate.json",
                {"status": "reject", "errors": [
                    {"code": "attempt_turn_limit_reached"},
                ], "warnings": []},
            )

            decision = wiki_supervisor.decide_from_files(
                run_path=run,
                attempt_path=attempt,
                gate_path=gate,
            )

            self.assertEqual(decision["decision"], "continue_same_execution")
            self.assertIn("resume_budget_available", decision["reason_codes"])

    def test_decide_from_files_rejects_run_attempt_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _write_json(root / "run.json", _run_manifest(run_id="RUN-A"))
            attempt = _write_json(root / "attempt.json", _attempt_state(run_id="RUN-B"))
            gate = _write_json(
                root / "gate.json",
                {"status": "pass", "errors": [], "warnings": []},
            )

            decision = wiki_supervisor.decide_from_files(
                run_path=run,
                attempt_path=attempt,
                gate_path=gate,
            )

            self.assertEqual(decision["decision_status"], "rejected")
            self.assertEqual(decision["decision"], "escalate_to_user")
            self.assertIn("run_attempt_mismatch", decision["reason_codes"])

    def test_cli_decide_run_emits_decision_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _write_json(root / "run.json", _run_manifest())
            attempt = _write_json(root / "attempt.json", _attempt_state())
            gate = _write_json(
                root / "gate.json",
                {"status": "pass", "errors": [], "warnings": []},
            )
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"

            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "wiki_supervisor.py"),
                    "decide-run",
                    "--run",
                    str(run),
                    "--attempt",
                    str(attempt),
                    "--gate",
                    str(gate),
                ],
                cwd=str(ROOT),
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["decision"], "send_to_validator")


if __name__ == "__main__":
    unittest.main()
