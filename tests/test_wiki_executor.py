"""Tests for the generic Executor Controller (PR #24, v0).

These tests exercise only the in-process API and the fake executor; no
real model / Claude CLI / network call is ever performed. The controller
must remain strictly bounded — Run lifecycle and Attempt lifecycle are
two separate state machines, and exit 0 may at most reach
``candidate_completed``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import wiki_executor  # noqa: E402
from tools.wiki_executor import (  # noqa: E402
    ALLOWED_TRANSITIONS,
    ATTEMPT_STATES,
    AttemptStateError,
    DEFAULT_RESUME_LIMIT,
    FAILURE_CLASSES,
    NONRESUMABLE_FAILURE_CLASSES,
    RESUMABLE_FAILURE_CLASSES,
    TERMINAL_STATES,
    attempt_dir_for,
    attempt_state_path,
    create_attempt,
    finalize,
    load_state,
    normalize_relative_path,
    normalize_relative_path_list,
    record_step,
    resume_attempt,
    run_fake_executor,
    start_step,
)


EXECUTOR_TOOL = ROOT / "tools" / "wiki_executor.py"


def _run_cli(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(EXECUTOR_TOOL)] + args
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        cmd, cwd=str(cwd or ROOT), capture_output=True,
        encoding="utf-8", errors="replace", env=env,
    )


class PathSafetyTests(unittest.TestCase):
    """``normalize_relative_path`` rejects every escape route."""

    def test_rejects_absolute_posix_path(self):
        with self.assertRaises(AttemptStateError) as cm:
            normalize_relative_path("/etc/passwd", label="x")
        self.assertEqual(cm.exception.code, "path_absolute")

    def test_rejects_absolute_windows_drive_path(self):
        for bad in ("C:\\Temp\\out.txt", "C:/Temp/out.txt", "C:Temp\\rel"):
            with self.assertRaises(AttemptStateError) as cm:
                normalize_relative_path(bad, label="x")
            self.assertEqual(cm.exception.code, "path_absolute", msg=bad)

    def test_rejects_parent_traversal(self):
        for bad in ("../escape", "a/../b", "..", "a/b/.."):
            with self.assertRaises(AttemptStateError) as cm:
                normalize_relative_path(bad, label="x")
            self.assertEqual(cm.exception.code, "path_parent_traversal", msg=bad)

    def test_rejects_empty_or_whitespace(self):
        for bad in ("", "   ", "\t", " \n "):
            with self.assertRaises(AttemptStateError):
                normalize_relative_path(bad, label="x")

    def test_normalizes_separators_and_dot_prefix(self):
        self.assertEqual(
            normalize_relative_path("./tools\\wiki_executor.py", label="x"),
            "tools/wiki_executor.py",
        )
        self.assertEqual(
            normalize_relative_path("a//b///c.txt", label="x"),
            "a/b/c.txt",
        )

    def test_list_dedupes_preserve_order(self):
        out = normalize_relative_path_list(
            ["a/b.txt", "a\\b.txt", "./a/b.txt", "c.txt"], label="x",
        )
        self.assertEqual(out, ["a/b.txt", "c.txt"])


class AttemptDirLayoutTests(unittest.TestCase):
    def test_attempt_dir_for_validates_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ("../bad", "a/b", "a\\b", ""):
                with self.assertRaises(AttemptStateError, msg=bad):
                    attempt_dir_for(tmp, bad, "ATT-1")
                with self.assertRaises(AttemptStateError, msg=bad):
                    attempt_dir_for(tmp, "RUN-1", bad)

    def test_attempt_dir_under_wiki_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = attempt_dir_for(tmp, "RUN-XYZ", "ATT-001")
            parts = d.parts
            self.assertEqual(parts[-4:], (".wiki_runs", "RUN-XYZ", "executor", "ATT-001"))


class InitTests(unittest.TestCase):
    def test_init_creates_attempt_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-1", attempt_id="ATT-1")
            state = load_state(d)
            self.assertEqual(state["state"], "initialized")
            self.assertEqual(state["run_id"], "RUN-1")
            self.assertEqual(state["attempt_id"], "ATT-1")
            self.assertEqual(state["transitions"], [])
            self.assertEqual(state["steps"], [])
            self.assertEqual(state["claimed_modified_files"], [])
            self.assertEqual(state["observed_modified_files"], [])
            self.assertEqual(state["schema_version"], 1)

    def test_init_writes_under_wiki_runs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp).resolve()
            create_attempt(root=tmp_p, run_id="RUN-2", attempt_id="A")
            # The only files under the temp root must live below
            # .wiki_runs/RUN-2/executor/A — proving the controller does
            # not touch run.json, task_packet.md, or task targets.
            written = [
                p.relative_to(tmp_p).as_posix()
                for p in tmp_p.rglob("*") if p.is_file()
            ]
            for w in written:
                self.assertTrue(
                    w.startswith(".wiki_runs/RUN-2/executor/A/"),
                    f"unexpected write outside attempt directory: {w}",
                )

    def test_init_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            create_attempt(root=tmp, run_id="RUN-3", attempt_id="A")
            with self.assertRaises(AttemptStateError) as cm:
                create_attempt(root=tmp, run_id="RUN-3", attempt_id="A")
            self.assertEqual(cm.exception.code, "attempt_already_exists")


class FakeExecutorTests(unittest.TestCase):
    def test_fake_exit_zero_reaches_candidate_completed_at_most(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-F1", attempt_id="A")
            state = run_fake_executor(
                attempt_dir=d, step_id="step-1", exit_code=0,
                claimed_modified_files=["tools/wiki_executor.py"],
                observed_modified_files=["tools/wiki_executor.py"],
            )
            self.assertEqual(state["state"], "candidate_completed")
            # Crucially: NEVER 'completed' or 'accepted'.
            self.assertNotIn(state["state"], {"completed", "accepted"})

    def test_fake_nonzero_exit_reaches_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-F2", attempt_id="A")
            state = run_fake_executor(
                attempt_dir=d, step_id="step-1", exit_code=2,
                claimed_modified_files=[],
                observed_modified_files=[],
            )
            self.assertEqual(state["state"], "failed")

    def test_fake_records_claimed_and_observed_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-F3", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="step-1", exit_code=0,
                claimed_modified_files=["a.txt", "b.txt"],
                observed_modified_files=["a.txt", "c.txt"],
            )
            state = load_state(d)
            self.assertEqual(state["claimed_modified_files"], ["a.txt", "b.txt"])
            self.assertEqual(state["observed_modified_files"], ["a.txt", "c.txt"])
            step = state["steps"][0]
            self.assertEqual(step["claimed_modified_files"], ["a.txt", "b.txt"])
            self.assertEqual(step["observed_modified_files"], ["a.txt", "c.txt"])

    def test_fake_writes_per_step_result_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-F4", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="step-alpha", exit_code=0,
                claimed_modified_files=["x.py"],
                observed_modified_files=["x.py"],
            )
            results = sorted((d / "results").glob("*.json"))
            self.assertEqual(len(results), 1)
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], 1)
            self.assertEqual(doc["step_id"], "step-alpha")
            self.assertEqual(doc["exit_code"], 0)
            self.assertEqual(doc["claimed_modified_files"], ["x.py"])
            self.assertEqual(doc["observed_modified_files"], ["x.py"])

    def test_module_has_no_real_executor_backend(self):
        # The controller must not reach a real model. We assert this both
        # by source inspection (no `subprocess`, `urllib`, `requests`,
        # `anthropic`, `claude` mention as import) and by exercising the
        # public API end-to-end without any such call.
        src = (ROOT / "tools" / "wiki_executor.py").read_text(encoding="utf-8")
        forbidden_imports = (
            "import subprocess",
            "from subprocess",
            "import urllib",
            "from urllib",
            "import requests",
            "from requests",
            "import anthropic",
            "from anthropic",
            "claude_cli",
        )
        for token in forbidden_imports:
            self.assertNotIn(
                token, src,
                f"controller must not pull in real-model backend: {token!r}",
            )


class TransitionLegalityTests(unittest.TestCase):
    def test_no_transition_targets_completed_or_accepted(self):
        bad_targets = {"completed", "accepted"}
        for (frm, to), _ in ALLOWED_TRANSITIONS.items():
            self.assertNotIn(to, bad_targets, f"{frm}->{to} forbidden by contract")

    def test_terminal_states_have_no_outbound_transitions(self):
        for (frm, _to) in ALLOWED_TRANSITIONS:
            self.assertNotIn(
                frm, TERMINAL_STATES,
                f"{frm} is terminal but has an outbound transition",
            )

    def test_same_state_self_loops_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-T1", attempt_id="A")
            with self.assertRaises(AttemptStateError) as cm:
                # initialized -> initialized has no entry; the exception
                # surfaces transition_same_state because current==target.
                wiki_executor._check_transition(
                    current="initialized", target="initialized", actor="controller",
                )
            self.assertEqual(cm.exception.code, "transition_same_state")
            # And via the public API, finalize cannot target a non-terminal.
            with self.assertRaises(AttemptStateError):
                finalize(attempt_dir=d, target="running")

    def test_cannot_skip_running_to_candidate_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-T2", attempt_id="A")
            with self.assertRaises(AttemptStateError) as cm:
                finalize(attempt_dir=d, target="candidate_completed")
            self.assertEqual(cm.exception.code, "transition_illegal")

    def test_cannot_record_without_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-T3", attempt_id="A")
            with self.assertRaises(AttemptStateError) as cm:
                record_step(
                    attempt_dir=d, step_id="s", exit_code=0,
                    claimed_modified_files=[], observed_modified_files=[],
                )
            self.assertEqual(cm.exception.code, "transition_illegal")

    def test_cannot_transition_out_of_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-T4", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=[], observed_modified_files=[],
            )
            for to in ATTEMPT_STATES:
                with self.assertRaises(AttemptStateError, msg=f"to={to}"):
                    finalize(attempt_dir=d, target=to)
            with self.assertRaises(AttemptStateError):
                start_step(attempt_dir=d, step_id="s2")


class AtomicityTests(unittest.TestCase):
    def test_illegal_transition_leaves_state_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-AT1", attempt_id="A")
            before = attempt_state_path(d).read_bytes()
            with self.assertRaises(AttemptStateError):
                finalize(attempt_dir=d, target="candidate_completed")
            with self.assertRaises(AttemptStateError):
                record_step(
                    attempt_dir=d, step_id="s", exit_code=0,
                    claimed_modified_files=[], observed_modified_files=[],
                )
            with self.assertRaises(AttemptStateError):
                start_step(attempt_dir=d, step_id="s", actor="ghost")
            after = attempt_state_path(d).read_bytes()
            self.assertEqual(before, after)

    def test_state_writes_use_atomic_replace(self):
        # Smoke test: after a successful sequence, no `*.tmp` debris is
        # left behind by the atomic-write helper.
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-AT2", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=[], observed_modified_files=[],
            )
            tmps = list(d.rglob("*.tmp"))
            self.assertEqual(tmps, [], f"temp debris: {tmps}")


class RunIdMismatchTests(unittest.TestCase):
    def test_path_run_id_must_match_state_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-OK", attempt_id="A")
            # Tamper with the file body to lie about the run_id.
            state = load_state(d)
            state["run_id"] = "RUN-OTHER"
            attempt_state_path(d).write_text(
                json.dumps(state, indent=2) + "\n", encoding="utf-8",
            )
            with self.assertRaises(AttemptStateError) as cm:
                start_step(attempt_dir=d, step_id="s")
            self.assertIn(cm.exception.code, {"run_id_mismatch", "attempt_id_mismatch"})

    def test_attempt_dir_outside_wiki_runs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            stray = Path(tmp) / "stray" / "executor" / "A"
            stray.mkdir(parents=True)
            (stray / "attempt.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(AttemptStateError):
                # ``load_state`` itself succeeds on the empty object, but
                # the public APIs require the wrapped consistency check.
                start_step(attempt_dir=stray, step_id="s")


class ClaimedVersusObservedTests(unittest.TestCase):
    def test_separate_arrays_preserved_when_diverging(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-CO", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=0,
                # Candidate claimed it touched only A; controller saw A and B.
                claimed_modified_files=["A.py"],
                observed_modified_files=["A.py", "B.py"],
            )
            state = load_state(d)
            self.assertEqual(state["claimed_modified_files"], ["A.py"])
            self.assertEqual(state["observed_modified_files"], ["A.py", "B.py"])
            self.assertNotEqual(
                state["claimed_modified_files"],
                state["observed_modified_files"],
            )

    def test_normalisation_applied_to_both_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-CO2", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=["./tools\\wiki_executor.py"],
                observed_modified_files=["tools/wiki_executor.py"],
            )
            state = load_state(d)
            self.assertEqual(
                state["claimed_modified_files"], ["tools/wiki_executor.py"],
            )
            self.assertEqual(
                state["observed_modified_files"], ["tools/wiki_executor.py"],
            )


class DeterministicSeparatorTests(unittest.TestCase):
    def test_state_uses_posix_separators_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-SEP", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=["sub\\deep\\f.txt"],
                observed_modified_files=["sub/deep/f.txt"],
            )
            text = attempt_state_path(d).read_text(encoding="utf-8")
            self.assertNotIn("\\", text, "backslashes must not survive normalisation")
            state = load_state(d)
            self.assertEqual(state["claimed_modified_files"], ["sub/deep/f.txt"])

    def test_result_path_uses_posix_separators(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-SEP2", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="step-alpha", exit_code=0,
                claimed_modified_files=[], observed_modified_files=[],
            )
            state = load_state(d)
            self.assertIsNotNone(state["result_path"])
            self.assertNotIn("\\", state["result_path"])
            self.assertTrue(state["result_path"].startswith("results/"))


class ControllerScopeTests(unittest.TestCase):
    """The controller must not touch run.json or task_packet.md."""

    def test_run_json_and_task_packet_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp).resolve()
            run_dir = tmp_p / ".wiki_runs" / "RUN-SCOPE"
            run_dir.mkdir(parents=True)
            run_json = run_dir / "run.json"
            packet = run_dir / "task_packet.md"
            run_json.write_text('{"k": 1}', encoding="utf-8")
            packet.write_text("# Packet\n", encoding="utf-8")
            run_json_before = run_json.read_bytes()
            packet_before = packet.read_bytes()

            d = create_attempt(
                root=tmp_p, run_id="RUN-SCOPE", attempt_id="A",
            )
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=[], observed_modified_files=[],
            )

            self.assertEqual(run_json.read_bytes(), run_json_before)
            self.assertEqual(packet.read_bytes(), packet_before)

    def test_terminal_state_cannot_be_completed_or_accepted(self):
        # Defensive: even if a caller smuggles in 'completed' as target,
        # finalize must refuse — there is no entry that produces it.
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-NC", attempt_id="A")
            for bad in ("completed", "accepted"):
                with self.assertRaises(AttemptStateError, msg=bad):
                    finalize(attempt_dir=d, target=bad)


class CLITests(unittest.TestCase):
    def test_cli_init_then_run_fake(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = _run_cli([
                "init", "--root", tmp,
                "--run-id", "RUN-CLI", "--attempt-id", "A",
            ])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            r2 = _run_cli([
                "run-fake",
                "--root", tmp,
                "--run-id", "RUN-CLI", "--attempt-id", "A",
                "--step-id", "step-1", "--exit-code", "0",
                "--claimed", "tools/x.py", "--observed", "tools/x.py",
            ])
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            d = attempt_dir_for(tmp, "RUN-CLI", "A")
            state = load_state(d)
            self.assertEqual(state["state"], "candidate_completed")

    def test_cli_finalize_rejects_completed_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_cli([
                "init", "--root", tmp,
                "--run-id", "RUN-CLI2", "--attempt-id", "A",
            ])
            r = _run_cli([
                "finalize",
                "--root", tmp,
                "--run-id", "RUN-CLI2", "--attempt-id", "A",
                "--to", "completed",
            ])
            self.assertNotEqual(r.returncode, 0)
            # argparse rejects the choice itself before reaching our code.
            self.assertIn("completed", (r.stderr or "").lower())

    def test_cli_illegal_transition_clean_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_cli([
                "init", "--root", tmp,
                "--run-id", "RUN-CLI3", "--attempt-id", "A",
            ])
            r = _run_cli([
                "finalize",
                "--root", tmp,
                "--run-id", "RUN-CLI3", "--attempt-id", "A",
                "--to", "candidate_completed",
            ])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Error", r.stderr)
            self.assertNotIn("Traceback", r.stderr)


class FailureClassTests(unittest.TestCase):
    """``failure_class`` is recorded ALONGSIDE — not as — ``state``."""

    def test_default_failure_class_is_none_after_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-FC1", attempt_id="A")
            state = load_state(d)
            self.assertEqual(state["failure_class"], "none")
            # ``failure_class`` is a separate field from ``state``.
            self.assertNotEqual(state["state"], state["failure_class"])
            self.assertIn("failure_class", state)
            self.assertIn("state", state)

    def test_failure_class_constants_disjoint(self):
        # Resumable and non-resumable classes must not overlap, and both
        # subsets must be contained in the master FAILURE_CLASSES set.
        self.assertEqual(
            RESUMABLE_FAILURE_CLASSES & NONRESUMABLE_FAILURE_CLASSES,
            frozenset(),
        )
        self.assertTrue(RESUMABLE_FAILURE_CLASSES <= FAILURE_CLASSES)
        self.assertTrue(NONRESUMABLE_FAILURE_CLASSES <= FAILURE_CLASSES)
        self.assertIn("none", FAILURE_CLASSES)
        for token in (
            "launch_failed", "interrupted_resumable", "turn_limit_reached",
            "protocol_failure", "scope_violation", "failed_nonresumable",
            "blocked_executor_failure",
        ):
            self.assertIn(token, FAILURE_CLASSES, msg=token)

    def test_finalize_records_failure_class_separately_from_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-FC2", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
                failure_class="interrupted_resumable",
            )
            state = load_state(d)
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "interrupted_resumable")
            self.assertIn(state["failure_class"], RESUMABLE_FAILURE_CLASSES)

    def test_candidate_completed_failure_class_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-FC3", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=[], observed_modified_files=[],
            )
            state = load_state(d)
            self.assertEqual(state["state"], "candidate_completed")
            self.assertEqual(state["failure_class"], "none")

    def test_finalize_rejects_unknown_failure_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-FC4", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=[], observed_modified_files=[],
            )
            with self.assertRaises(AttemptStateError) as cm:
                finalize(
                    attempt_dir=d, target="candidate_completed",
                    failure_class="bogus_value",
                )
            self.assertEqual(cm.exception.code, "failure_class_invalid")

    def test_failure_class_does_not_replace_attempt_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-FC5", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
                failure_class="protocol_failure",
            )
            state = load_state(d)
            self.assertEqual(state["state"], "failed")
            self.assertNotEqual(state["state"], state["failure_class"])
            self.assertEqual(state["failure_class"], "protocol_failure")
            self.assertIn(state["failure_class"], NONRESUMABLE_FAILURE_CLASSES)


class ResumeBudgetTests(unittest.TestCase):
    """Per-Attempt resume budget; default 2; (limit+1)th refuses fail-closed."""

    def test_default_resume_limit_is_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-RB1", attempt_id="A")
            state = load_state(d)
            self.assertEqual(state["resume_count"], 0)
            self.assertEqual(state["resume_limit"], DEFAULT_RESUME_LIMIT)
            self.assertEqual(DEFAULT_RESUME_LIMIT, 2)

    def test_resume_requires_failed_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-RB2", attempt_id="A")
            with self.assertRaises(AttemptStateError) as cm:
                resume_attempt(attempt_dir=d, step_id="s")
            self.assertEqual(cm.exception.code, "resume_not_failed")

    def test_resume_refuses_nonresumable_failure_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-RB3", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
                failure_class="protocol_failure",
            )
            with self.assertRaises(AttemptStateError) as cm:
                resume_attempt(attempt_dir=d, step_id="s")
            self.assertEqual(cm.exception.code, "resume_not_resumable")

    def test_resume_succeeds_within_budget_and_increments_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-RB4", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
                failure_class="interrupted_resumable",
            )
            state = resume_attempt(attempt_dir=d, step_id="s")
            self.assertEqual(state["state"], "running")
            self.assertEqual(state["failure_class"], "none")
            self.assertEqual(state["resume_count"], 1)
            last = state["transitions"][-1]
            self.assertEqual(last["from"], "failed")
            self.assertEqual(last["to"], "running")

    def test_resume_third_failure_blocks_with_blocked_executor_failure(self):
        # Default budget is 2; resume #1 OK, resume #2 OK,
        # third attempt to resume must refuse and promote failure_class
        # to ``blocked_executor_failure``.
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-RB5", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
                failure_class="interrupted_resumable",
            )
            resume_attempt(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
            )
            finalize(
                attempt_dir=d, target="failed",
                failure_class="interrupted_resumable",
            )
            resume_attempt(attempt_dir=d, step_id="s")
            mid = load_state(d)
            self.assertEqual(mid["resume_count"], 2)
            self.assertEqual(mid["state"], "running")
            record_step(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
            )
            finalize(
                attempt_dir=d, target="failed",
                failure_class="interrupted_resumable",
            )
            with self.assertRaises(AttemptStateError) as cm:
                resume_attempt(attempt_dir=d, step_id="s")
            self.assertEqual(cm.exception.code, "resume_limit_exceeded")
            after = load_state(d)
            self.assertEqual(after["state"], "failed")
            self.assertEqual(after["resume_count"], 2)
            self.assertEqual(
                after["failure_class"], "blocked_executor_failure",
            )

    def test_resume_limit_zero_means_no_resume_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(
                root=tmp, run_id="RUN-RB6", attempt_id="A", resume_limit=0,
            )
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
                failure_class="interrupted_resumable",
            )
            with self.assertRaises(AttemptStateError) as cm:
                resume_attempt(attempt_dir=d, step_id="s")
            self.assertEqual(cm.exception.code, "resume_limit_exceeded")
            state = load_state(d)
            self.assertEqual(state["failure_class"], "blocked_executor_failure")
            self.assertEqual(state["resume_count"], 0)

    def test_create_attempt_rejects_negative_or_bool_resume_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AttemptStateError) as cm:
                create_attempt(
                    root=tmp, run_id="RUN-RB7", attempt_id="A", resume_limit=-1,
                )
            self.assertEqual(cm.exception.code, "resume_limit_invalid")
            with self.assertRaises(AttemptStateError):
                create_attempt(
                    root=tmp, run_id="RUN-RB7B", attempt_id="A",
                    resume_limit=True,
                )

    def test_legacy_state_without_resume_fields_loads_with_defaults(self):
        # Hand-craft a v1 state file lacking ``failure_class`` and the
        # resume counters; the controller must fill in defaults so older
        # on-disk states keep working without rewrites.
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-RB8", attempt_id="A")
            raw = json.loads(attempt_state_path(d).read_text(encoding="utf-8"))
            for k in ("failure_class", "resume_count", "resume_limit"):
                raw.pop(k, None)
            attempt_state_path(d).write_text(
                json.dumps(raw, indent=2) + "\n", encoding="utf-8",
            )
            start_step(attempt_dir=d, step_id="s")
            state = load_state(d)
            self.assertEqual(state["failure_class"], "none")
            self.assertEqual(state["resume_count"], 0)
            self.assertEqual(state["resume_limit"], DEFAULT_RESUME_LIMIT)


class FailedRunningCarveOutTests(unittest.TestCase):
    """``failed -> running`` is reachable ONLY via resume_attempt."""

    def test_start_step_still_refuses_from_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-CO3", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=[], observed_modified_files=[],
                failure_class="interrupted_resumable",
            )
            with self.assertRaises(AttemptStateError):
                start_step(attempt_dir=d, step_id="s")

    def test_allowed_transitions_table_excludes_failed_to_running(self):
        # The standard table must remain free of any outbound from a
        # terminal state; resume is an explicit carve-out, not a normal
        # ``start_step`` path.
        self.assertNotIn(("failed", "running"), ALLOWED_TRANSITIONS)
        for (frm, _to) in ALLOWED_TRANSITIONS:
            self.assertNotIn(frm, TERMINAL_STATES)


def _can_make_symlink(tmp: Path) -> bool:
    """Probe whether the test can create a directory symlink/junction.

    On Windows, ``os.symlink`` requires Developer Mode or admin rights;
    on POSIX it normally just works. We probe instead of asserting so
    the test suite skips cleanly on environments where neither symlinks
    nor junctions are creatable, rather than reporting a spurious
    failure.
    """
    src = tmp / "_probe_src"
    link = tmp / "_probe_link"
    src.mkdir()
    try:
        try:
            os.symlink(str(src), str(link), target_is_directory=True)
        except (OSError, NotImplementedError, AttributeError):
            # Windows fallback: try a directory junction via ``mklink /J``.
            if os.name == "nt":
                try:
                    rc = subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(link), str(src)],
                        capture_output=True, text=True,
                    )
                    if rc.returncode != 0:
                        return False
                except OSError:
                    return False
            else:
                return False
        ok = link.exists()
        return ok
    finally:
        try:
            if link.exists() or link.is_symlink():
                if link.is_symlink() or (os.name != "nt" and link.is_dir()):
                    try:
                        link.unlink()
                    except OSError:
                        try:
                            os.rmdir(link)
                        except OSError:
                            pass
                else:
                    try:
                        os.rmdir(link)
                    except OSError:
                        pass
        except OSError:
            pass
        try:
            if src.exists():
                # ``src`` is just a temp probe directory.
                for child in src.iterdir():
                    child.unlink()
                src.rmdir()
        except OSError:
            pass


def _make_dir_link(src: Path, link: Path) -> bool:
    """Create a directory symlink or junction; return True on success."""
    try:
        os.symlink(str(src), str(link), target_is_directory=True)
        return True
    except (OSError, NotImplementedError, AttributeError):
        if os.name == "nt":
            rc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(src)],
                capture_output=True, text=True,
            )
            return rc.returncode == 0
        return False


class SymlinkContainmentTests(unittest.TestCase):
    """``record_step`` and ``_save_state`` must refuse to escape via links."""

    def test_results_symlink_to_outside_blocks_record_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp).resolve()
            if not _can_make_symlink(tmp_p):
                self.skipTest("symlink/junction creation not permitted")
            d = create_attempt(root=tmp_p, run_id="RUN-LNK1", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            # Set up an outside target and a malicious ``results`` link.
            outside = tmp_p / "evil_target"
            outside.mkdir()
            link = d / "results"
            self.assertTrue(
                _make_dir_link(outside, link),
                "could not create directory link for the test",
            )

            before_state = attempt_state_path(d).read_bytes()
            with self.assertRaises(AttemptStateError) as cm:
                record_step(
                    attempt_dir=d, step_id="s", exit_code=0,
                    claimed_modified_files=[], observed_modified_files=[],
                )
            self.assertEqual(cm.exception.code, "path_escape")

            # Attempt JSON must be byte-identical and no file leaked outside.
            after_state = attempt_state_path(d).read_bytes()
            self.assertEqual(before_state, after_state)
            leaked = list(outside.iterdir())
            self.assertEqual(leaked, [], f"escape produced files: {leaked}")

    def test_attempt_dir_symlink_pointing_outside_blocks_save_state(self):
        # If the attempt directory itself is a symlink/junction whose
        # target is outside the conceptual root, _save_state must refuse
        # rather than walking through the link.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp).resolve()
            if not _can_make_symlink(tmp_p):
                self.skipTest("symlink/junction creation not permitted")
            d = create_attempt(root=tmp_p, run_id="RUN-LNK2", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=[], observed_modified_files=[],
            )
            # Drop a symlinked ``results`` ON TOP of the existing one
            # only after removing the real directory; this models the
            # case where an attacker swaps results/ between calls.
            real_results = d / "results"
            for f in real_results.iterdir():
                f.unlink()
            real_results.rmdir()
            outside = tmp_p / "evil2"
            outside.mkdir()
            self.assertTrue(_make_dir_link(outside, real_results))

            before_state = attempt_state_path(d).read_bytes()
            with self.assertRaises(AttemptStateError) as cm:
                # Drive another step; the per-step write must reject.
                start_step(attempt_dir=d, step_id="s2")
                record_step(
                    attempt_dir=d, step_id="s2", exit_code=0,
                    claimed_modified_files=[], observed_modified_files=[],
                )
            self.assertEqual(cm.exception.code, "path_escape")
            after_state = attempt_state_path(d).read_bytes()
            # State may have advanced through start_step (legal); but the
            # malicious record_step must not have written through the link.
            self.assertEqual(list(outside.iterdir()), [])
            # And the attempt dir on-disk JSON must still be readable JSON.
            json.loads(after_state.decode("utf-8"))


class AttemptDirContainmentTests(unittest.TestCase):
    """``--attempt-dir`` must not silently accept paths outside ``--root``."""

    def test_cli_rejects_attempt_dir_outside_root(self):
        # An absolute --attempt-dir that does not live under --root must
        # be rejected with a structured error instead of being silently
        # honoured.
        with tempfile.TemporaryDirectory() as inside, \
                tempfile.TemporaryDirectory() as outside:
            outside_attempt = (
                Path(outside) / ".wiki_runs" / "RUN-X" / "executor" / "A"
            )
            outside_attempt.mkdir(parents=True)
            r = _run_cli([
                "start",
                "--root", inside,
                "--attempt-dir", str(outside_attempt),
                "--step-id", "s",
            ])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("attempt_dir_outside_root", (r.stderr or ""))
            self.assertNotIn("Traceback", r.stderr)

    def test_cli_accepts_attempt_dir_inside_root(self):
        # The matching path under --root must continue to work, so the
        # containment check is not over-broad.
        with tempfile.TemporaryDirectory() as tmp:
            r0 = _run_cli([
                "init", "--root", tmp,
                "--run-id", "RUN-IN", "--attempt-id", "A",
            ])
            self.assertEqual(r0.returncode, 0, r0.stdout + r0.stderr)
            attempt_dir = attempt_dir_for(tmp, "RUN-IN", "A")
            r = _run_cli([
                "start",
                "--root", tmp,
                "--attempt-dir", str(attempt_dir),
                "--step-id", "s",
            ])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_cli_rejects_run_id_mismatch_with_attempt_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_cli([
                "init", "--root", tmp,
                "--run-id", "RUN-MM", "--attempt-id", "A",
            ])
            attempt_dir = attempt_dir_for(tmp, "RUN-MM", "A")
            r = _run_cli([
                "start",
                "--root", tmp,
                "--attempt-dir", str(attempt_dir),
                "--run-id", "RUN-OTHER",
                "--step-id", "s",
            ])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("run_id_mismatch", (r.stderr or ""))


class CandidateCompletedExitGuardTests(unittest.TestCase):
    """``finalize(target="candidate_completed")`` must require zero exit.

    The Attempt state machine only enforces
    ``step_recorded -> candidate_completed`` as a legal transition; on its
    own that says nothing about the most recently recorded ``exit_code``.
    Without an extra guard, a caller could legally drive

        start_step -> record_step(exit_code=1)
                   -> finalize(target="candidate_completed")

    and silently mark a failing step as a clean candidate completion.
    The public :func:`finalize` rejects this fail-closed: the on-disk
    ``attempt.json`` is left byte-identical, no transition is appended,
    the CLI returns non-zero, and ``state`` stays at ``step_recorded``.
    """

    def test_python_api_rejects_candidate_completed_after_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-CCG1", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=1,
                claimed_modified_files=[], observed_modified_files=[],
            )
            with self.assertRaises(AttemptStateError) as cm:
                finalize(attempt_dir=d, target="candidate_completed")
            self.assertEqual(
                cm.exception.code, "candidate_completed_requires_zero_exit",
            )
            state = load_state(d)
            self.assertEqual(state["state"], "step_recorded")
            # No extra transition was appended.
            self.assertEqual(
                [t["to"] for t in state["transitions"]],
                ["running", "step_recorded"],
            )

    def test_python_api_rejection_leaves_state_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-CCG2", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=2,
                claimed_modified_files=["a.txt"],
                observed_modified_files=["a.txt"],
            )
            before = attempt_state_path(d).read_bytes()
            with self.assertRaises(AttemptStateError):
                finalize(attempt_dir=d, target="candidate_completed")
            after = attempt_state_path(d).read_bytes()
            self.assertEqual(
                before, after,
                "attempt.json must be byte-identical after a refused finalize",
            )

    def test_cli_rejects_candidate_completed_after_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            r0 = _run_cli([
                "init", "--root", tmp,
                "--run-id", "RUN-CCG3", "--attempt-id", "A",
            ])
            self.assertEqual(r0.returncode, 0, r0.stdout + r0.stderr)
            r1 = _run_cli([
                "start", "--root", tmp,
                "--run-id", "RUN-CCG3", "--attempt-id", "A",
                "--step-id", "s",
            ])
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            r2 = _run_cli([
                "record", "--root", tmp,
                "--run-id", "RUN-CCG3", "--attempt-id", "A",
                "--step-id", "s", "--exit-code", "1",
            ])
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            d = attempt_dir_for(tmp, "RUN-CCG3", "A")
            before = attempt_state_path(d).read_bytes()
            r3 = _run_cli([
                "finalize", "--root", tmp,
                "--run-id", "RUN-CCG3", "--attempt-id", "A",
                "--to", "candidate_completed",
            ])
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn(
                "candidate_completed_requires_zero_exit", (r3.stderr or ""),
            )
            self.assertNotIn("Traceback", r3.stderr)
            after = attempt_state_path(d).read_bytes()
            self.assertEqual(before, after)
            state = load_state(d)
            self.assertEqual(state["state"], "step_recorded")

    def test_python_api_accepts_candidate_completed_after_zero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-CCG4", attempt_id="A")
            start_step(attempt_dir=d, step_id="s")
            record_step(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=["x.py"],
                observed_modified_files=["x.py"],
            )
            state = finalize(attempt_dir=d, target="candidate_completed")
            self.assertEqual(state["state"], "candidate_completed")
            self.assertEqual(state["failure_class"], "none")

    def test_fake_executor_nonzero_path_still_reaches_failed(self):
        # The guard lives on the public ``finalize`` itself, not in the
        # fake-executor wrapper, so the existing nonzero path through
        # ``run_fake_executor`` must remain unchanged: it routes to
        # ``failed`` (with a non-resumable failure class by default) and
        # never tries ``candidate_completed`` for a non-zero exit.
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-CCG5", attempt_id="A")
            state = run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=3,
                claimed_modified_files=[], observed_modified_files=[],
            )
            self.assertEqual(state["state"], "failed")
            self.assertIn(
                state["failure_class"],
                NONRESUMABLE_FAILURE_CLASSES,
            )


class SchemaCompatibilityV1Tests(unittest.TestCase):
    """Existing schema_version=1 fake-executor records remain valid.

    Phase B1 widened the JSON Schema's ``schema_version`` constraint
    from ``const: 1`` to ``enum: [1, 2]`` (the optional
    ``claude_adapter_invocation`` block is the v2 addition). The
    controller itself still emits v1 records, and v1 records must keep
    loading and operating without rewrites — that is the explicit
    backward-compatibility contract pinned here.
    """

    def test_run_fake_records_remain_schema_version_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(
                root=tmp, run_id="RUN-COMPAT-V1", attempt_id="A",
            )
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=["x.py"],
                observed_modified_files=["x.py"],
            )
            data = json.loads(
                attempt_state_path(d).read_text(encoding="utf-8")
            )
            self.assertEqual(data["schema_version"], 1)
            # The optional adapter invocation block must NOT appear on a
            # fake-executor record; the controller is unaware of it.
            self.assertNotIn("claude_adapter_invocation", data)
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], 1)
            self.assertNotIn("claude_adapter_invocation_ref", doc)

    def test_attempt_schema_accepts_legacy_v1_files(self):
        schema_path = ROOT / "schemas" / "executor_attempt.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        sv = schema["properties"]["schema_version"]
        self.assertIn("enum", sv)
        self.assertEqual(sorted(sv["enum"]), [1, 2])
        self.assertNotIn("claude_adapter_invocation", schema["required"])


# ---------------------------------------------------------------------------
# Phase B2 — fake-executable end-to-end tests for ``run_claude_executor``.
#
# Each test materialises a tiny Python script under the test's temp
# directory, invokes ``run_claude_executor`` against it (with the real
# ``sys.executable`` driving the subprocess via the adapter), and then
# asserts on the on-disk artefacts under
# ``.wiki_runs/<RUN>/executor/<ATTEMPT>/``. No real Claude binary is
# touched. ``shell=False`` is enforced by the adapter; we cross-check
# byte-exact stdout copy + stderr separation via the produced
# events.jsonl / stderr.log files.
# ---------------------------------------------------------------------------


def _b2_attempt(tmp: Path, run_id: str, attempt_id: str = "A") -> Path:
    return wiki_executor.create_attempt(
        root=tmp, run_id=run_id, attempt_id=attempt_id,
    )


def _valid_b2_result(*, run_id: str, attempt_id: str = "A") -> dict:
    return {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor": "claude_cli",
        "status": "complete",
        "completed_items": ["step-1"],
        "pending_items": [],
        "claimed_modified_files": ["tools/x.py"],
        "validations_attempted": ["unittest"],
        "unresolved_issues": [],
        "continuation_hint": "",
    }


def _identity(run_id: str, attempt_id: str = "A") -> dict:
    return {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor_id": "claude_cli",
        "session_id": "12345678-1234-4abc-89ab-1234567890ab",
        "manifest_sha256": "0" * 64,
        "task_packet_sha256": "f" * 64,
        "adapter_protocol_version": "v1",
    }


def _write_fake_executable(tmp: Path, name: str, body: str) -> Path:
    """Drop a tiny Python script to disk and return its path.

    The script becomes ``argv[0]`` of the subprocess we drive through
    ``run_claude_executor``. Because the controller / adapter call
    ``subprocess.Popen`` with ``shell=False``, we always invoke it via
    ``[sys.executable, str(script)]`` rather than relying on the file's
    executable bit (which Windows ignores).
    """
    p = tmp / name
    p.write_text(body, encoding="utf-8")
    return p


def _argv_for(script: Path) -> list[str]:
    return [sys.executable, str(script)]


class B2HappyPathTests(unittest.TestCase):
    """Valid stream-json + valid structured result reaches candidate_completed."""

    def test_valid_stream_and_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-OK"
            d = _b2_attempt(tmp_p, run_id)
            payload = _valid_b2_result(run_id=run_id)
            script_body = (
                "import json, sys\n"
                "events = [\n"
                "    {'type': 'system', 'subtype': 'init'},\n"
                "    {'type': 'assistant', 'message': 'planning'},\n"
                "    {'type': 'result', 'final_result': "
                f"{json.dumps(payload)}}},\n"
                "]\n"
                "for e in events:\n"
                "    sys.stdout.write(json.dumps(e) + '\\n')\n"
                "    sys.stdout.flush()\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            argv = _argv_for(script)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d,
                step_id="step-1",
                argv=argv,
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            self.assertEqual(state["state"], "candidate_completed")
            self.assertEqual(state["failure_class"], "none")
            self.assertEqual(state["exit_code"], 0)
            # Artefacts must all exist.
            for name in ("attempt.json", "command.json", "process.json",
                         "events.jsonl", "stderr.log"):
                self.assertTrue(
                    (d / name).exists(), f"missing artefact: {name}",
                )
            # events.jsonl is byte-for-byte stdout: three lines.
            events = (d / "events.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(events), 3)
            self.assertEqual(json.loads(events[2])["type"], "result")
            # stderr.log must be empty (script wrote nothing to stderr).
            self.assertEqual((d / "stderr.log").read_bytes(), b"")
            # Per-step result carries claude_structured_output and
            # claude_process_observation as separate fields.
            results = sorted((d / "results").glob("*.json"))
            self.assertEqual(len(results), 1)
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], 3)
            self.assertEqual(
                doc["claude_structured_output"]["status"], "complete",
            )
            obs = doc["claude_process_observation"]
            self.assertEqual(obs["exit_code"], 0)
            self.assertEqual(obs["event_count"], 3)
            self.assertEqual(obs["result_event_count"], 1)
            self.assertEqual(obs["termination_reason"], "exited")


class B2StdoutStderrSeparationTests(unittest.TestCase):

    def test_stderr_never_mixed_into_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-SEP"
            d = _b2_attempt(tmp_p, run_id)
            payload = _valid_b2_result(run_id=run_id)
            # Interleave stderr writes between stream events so a
            # naive merge would corrupt the JSONL.
            script_body = (
                "import json, sys, time\n"
                "sys.stderr.write('warning: pre-init\\n')\n"
                "sys.stderr.flush()\n"
                "sys.stdout.write(json.dumps({'type': 'system'}) + '\\n')\n"
                "sys.stdout.flush()\n"
                "sys.stderr.write('warning: middle\\n')\n"
                "sys.stderr.flush()\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(payload)}}}) + '\\n')\n"
                "sys.stdout.flush()\n"
                "sys.stderr.write('warning: post\\n')\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            events = (d / "events.jsonl").read_text(encoding="utf-8")
            # No stderr fragments may appear in events.jsonl.
            self.assertNotIn("warning:", events)
            # Each line in events.jsonl must parse independently as JSON.
            for line in events.splitlines():
                json.loads(line)
            stderr_text = (d / "stderr.log").read_text(encoding="utf-8")
            self.assertIn("warning: pre-init", stderr_text)
            self.assertIn("warning: middle", stderr_text)
            self.assertIn("warning: post", stderr_text)


class B2MalformedJsonlTests(unittest.TestCase):

    def test_malformed_line_marks_attempt_failed_with_protocol_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-MAL"
            d = _b2_attempt(tmp_p, run_id)
            payload = _valid_b2_result(run_id=run_id)
            script_body = (
                "import json, sys\n"
                "sys.stdout.write(json.dumps({'type': 'system'}) + '\\n')\n"
                # Malformed: not valid JSON.
                "sys.stdout.write('this is not json\\n')\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(payload)}}}) + '\\n')\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            # Malformed JSONL fails closed even though exit was 0 and a
            # later valid result event was observed.
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "protocol_failure")
            results = sorted((d / "results").glob("*.json"))
            obs = json.loads(results[0].read_text(encoding="utf-8"))[
                "claude_process_observation"
            ]
            self.assertGreaterEqual(obs["malformed_event_count"], 1)
            self.assertEqual(obs["termination_reason"], "malformed_result")


class B2TruncatedStreamTests(unittest.TestCase):

    def test_truncated_final_line_marks_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-TRUNC"
            d = _b2_attempt(tmp_p, run_id)
            # Partial last record: open object, no closing brace, no newline.
            script_body = (
                "import sys\n"
                "sys.stdout.write('{\"type\": \"system\"}\\n')\n"
                "sys.stdout.write('{\"type\": \"result\", \"final_result\":')\n"
                "sys.stdout.flush()\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "protocol_failure")
            results = sorted((d / "results").glob("*.json"))
            obs = json.loads(results[0].read_text(encoding="utf-8"))[
                "claude_process_observation"
            ]
            self.assertEqual(obs["termination_reason"], "malformed_result")
            # The truncated tail must still be preserved verbatim in events.jsonl.
            raw = (d / "events.jsonl").read_bytes()
            self.assertIn(b'"final_result":', raw)


class B2NoFinalResultTests(unittest.TestCase):

    def test_exit_zero_no_result_event_is_protocol_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-NORES"
            d = _b2_attempt(tmp_p, run_id)
            script_body = (
                "import json, sys\n"
                "sys.stdout.write(json.dumps({'type': 'system'}) + '\\n')\n"
                "sys.stdout.write(json.dumps({'type': 'assistant'}) + '\\n')\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            # Exit 0 with missing result is NEVER candidate_completed.
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "protocol_failure")
            self.assertNotEqual(state["state"], "candidate_completed")


class B2SchemaInvalidResultTests(unittest.TestCase):

    def test_exit_zero_schema_invalid_result_is_protocol_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-INVRES"
            d = _b2_attempt(tmp_p, run_id)
            # Missing required fields — wrong executor + missing arrays.
            bad_payload = {
                "run_id": run_id,
                "attempt_id": "A",
                "executor": "not_claude",  # forbidden
                "status": "complete",
                "completed_items": [],
                "pending_items": [],
                "claimed_modified_files": [],
                "validations_attempted": [],
                "unresolved_issues": [],
                "continuation_hint": "",
            }
            script_body = (
                "import json, sys\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(bad_payload)}}}) + '\\n')\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "protocol_failure")
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            obs = doc["claude_process_observation"]
            self.assertEqual(obs["termination_reason"], "schema_invalid_result")
            # No claude_structured_output recorded when validation failed.
            self.assertNotIn("claude_structured_output", doc)


class B2NonZeroExitTests(unittest.TestCase):

    def test_non_zero_exit_with_partial_modifications_is_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-NZE"
            d = _b2_attempt(tmp_p, run_id)
            payload = _valid_b2_result(run_id=run_id)
            script_body = (
                "import json, sys\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(payload)}}}) + '\\n')\n"
                "sys.exit(2)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            self.assertEqual(state["state"], "failed")
            # Non-zero exit reaches `failed` even with a valid structured
            # result and partial files. candidate_completed must never appear.
            self.assertNotEqual(state["state"], "candidate_completed")
            self.assertEqual(state["exit_code"], 2)
            # Per-step result still records BOTH the structured output
            # and the controller observation as separate fields.
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertIn("claude_structured_output", doc)
            self.assertIn("claude_process_observation", doc)
            self.assertEqual(
                doc["claude_process_observation"]["termination_reason"],
                "non_zero_exit",
            )


class B2DuplicateResultTests(unittest.TestCase):

    def test_duplicate_result_event_marks_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-DUP"
            d = _b2_attempt(tmp_p, run_id)
            payload = _valid_b2_result(run_id=run_id)
            script_body = (
                "import json, sys\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(payload)}}}) + '\\n')\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(payload)}}}) + '\\n')\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "protocol_failure")
            results = sorted((d / "results").glob("*.json"))
            obs = json.loads(results[0].read_text(encoding="utf-8"))[
                "claude_process_observation"
            ]
            self.assertEqual(obs["result_event_count"], 2)
            self.assertEqual(obs["termination_reason"], "duplicate_result")


class B2ProcessStartFailureTests(unittest.TestCase):

    def test_missing_executable_records_launch_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-LF"
            d = _b2_attempt(tmp_p, run_id)
            bogus = str(tmp_p / "does_not_exist.exe")
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=[bogus],
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "launch_failed")
            # process.json must still exist.
            self.assertTrue((d / "process.json").exists())
            obs = json.loads(
                (d / "process.json").read_text(encoding="utf-8")
            )
            self.assertEqual(obs["termination_reason"], "launch_failed")
            self.assertIsNotNone(obs["launch_error"])


class B2EventCountAndLastEventTests(unittest.TestCase):

    def test_event_count_and_last_event_timestamp_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-EC"
            d = _b2_attempt(tmp_p, run_id)
            payload = _valid_b2_result(run_id=run_id)
            script_body = (
                "import json, sys\n"
                "for i in range(5):\n"
                "    sys.stdout.write(json.dumps({'type': 'tick', 'i': i}) + '\\n')\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(payload)}}}) + '\\n')\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_argv_for(script),
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            obs = json.loads(
                (d / "process.json").read_text(encoding="utf-8")
            )
            self.assertEqual(obs["event_count"], 6)
            self.assertEqual(obs["result_event_count"], 1)
            self.assertIsNotNone(obs["last_event_at_utc"])
            # ISO UTC pattern.
            import re as _re
            self.assertTrue(_re.match(
                r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$",
                obs["last_event_at_utc"],
            ))


class B2NoSecretLeakageTests(unittest.TestCase):

    def test_command_artifact_redacts_secret_in_argv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-SEC"
            d = _b2_attempt(tmp_p, run_id)
            payload = _valid_b2_result(run_id=run_id)
            script_body = (
                "import json, sys\n"
                f"sys.stdout.write(json.dumps({{'type': 'result', "
                f"'final_result': {json.dumps(payload)}}}) + '\\n')\n"
                "sys.exit(0)\n"
            )
            script = _write_fake_executable(tmp_p, "fake.py", script_body)
            secret = "sk-ant-" + "Z" * 80
            argv = _argv_for(script) + ["--token", secret]
            wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=argv,
                invocation_identity=_identity(run_id),
                session_id=_identity(run_id)["session_id"],
            )
            cmd_doc = json.loads(
                (d / "command.json").read_text(encoding="utf-8")
            )
            self.assertNotIn(secret, json.dumps(cmd_doc))
            # process.json must not reflect the secret either.
            proc_doc = json.loads(
                (d / "process.json").read_text(encoding="utf-8")
            )
            self.assertNotIn(secret, json.dumps(proc_doc))


class B2AttemptDirRejectionTests(unittest.TestCase):

    def test_unrecognised_file_rejects_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B2-DIRTY"
            d = _b2_attempt(tmp_p, run_id)
            (d / "unexpected.txt").write_text("hello", encoding="utf-8")
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="s",
                    argv=[sys.executable, "-c", "pass"],
                    invocation_identity=_identity(run_id),
                    session_id=_identity(run_id)["session_id"],
                )
            self.assertEqual(cm.exception.code, "attempt_dir_dirty")
            # No artefacts should have been written.
            self.assertFalse((d / "command.json").exists())
            self.assertFalse((d / "process.json").exists())

    def test_link_escape_inside_attempt_dir_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp).resolve()
            if not _can_make_symlink(tmp_p):
                self.skipTest("symlink/junction creation not permitted")
            run_id = "RUN-B2-LINK"
            d = _b2_attempt(tmp_p, run_id)
            outside = tmp_p / "outside_target"
            outside.mkdir()
            # Place a symlink/junction inside the Attempt directory to
            # simulate a tampered run. ``results`` does not yet exist
            # because ``create_attempt`` only creates the Attempt root.
            link = d / "results"
            self.assertTrue(_make_dir_link(outside, link))
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="s",
                    argv=[sys.executable, "-c", "pass"],
                    invocation_identity=_identity(run_id),
                    session_id=_identity(run_id)["session_id"],
                )
            self.assertIn(cm.exception.code, {"path_escape", "attempt_dir_dirty"})


class B2BackwardCompatibilityTests(unittest.TestCase):
    """The fake executor and schema-v1 records keep working unchanged."""

    def test_run_fake_records_remain_schema_version_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = create_attempt(root=tmp, run_id="RUN-B2-COMPAT", attempt_id="A")
            run_fake_executor(
                attempt_dir=d, step_id="s", exit_code=0,
                claimed_modified_files=["x.py"],
                observed_modified_files=["x.py"],
            )
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], 1)
            self.assertNotIn("claude_structured_output", doc)
            self.assertNotIn("claude_process_observation", doc)


# ---------------------------------------------------------------------------
# Phase B3 — resume identity, Git observation, scope violations.
#
# The B3 tests reuse the fake-executable plumbing from the B2 block but
# additionally:
#
#   * inject a stub Git runner so a fake repository's "porcelain" output
#     drives ``observed_modified_files`` deterministically;
#   * exercise the resume code path against a pre-existing
#     ``command.json``, asserting drift detection and session-id
#     binding;
#   * cover the scope-violation classifier so a forbidden-path
#     observation maps the Attempt to ``failed`` with
#     ``failure_class='scope_violation'`` and prevents
#     ``candidate_completed`` regardless of process exit code.
#
# No real Claude binary or real Git invocation is performed.
# ---------------------------------------------------------------------------


def _b3_identity(run_id: str, *, attempt_id: str = "A",
                 session: str = "33333333-4444-4abc-89ab-555555555555",
                 manifest: str = "0" * 64,
                 task_packet: str = "f" * 64,
                 worktree: str = "/tmp/wt",
                 repo: str = "/tmp/wt",
                 base_commit: str = "abc1234" + "0" * 33,
                 allowed: tuple[str, ...] = ("tools/x.py",),
                 max_turns: int = 4,
                 executor_id: str = "claude_cli") -> dict:
    return {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor_id": executor_id,
        "session_id": session,
        "manifest_sha256": manifest,
        "task_packet_sha256": task_packet,
        "worktree_realpath": worktree,
        "repository_root_realpath": repo,
        "base_commit": base_commit,
        "allowed_write_paths": list(allowed),
        "tools_profile": ["Read", "Edit", "Glob", "Grep"],
        "disallowed_tools": ["Bash"],
        "permission_profile": "acceptEdits",
        "strict_mcp_config": True,
        "model_selection": None,
        "max_turns": max_turns,
    }


def _git_runner_with(stdout: str, *, exit_code: int = 0):
    from tools.executor_adapters.claude_cli import _RunnerResult

    def runner(args, repo_root):
        return _RunnerResult(exit_code=exit_code, stdout=stdout, stderr="")

    return runner


def _result_event_payload(*, run_id: str, attempt_id: str = "A",
                          claimed: list[str] | None = None,
                          subtype: str | None = None) -> dict:
    inner = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor": "claude_cli",
        "status": "complete",
        "completed_items": ["step-1"],
        "pending_items": [],
        "claimed_modified_files": list(claimed if claimed is not None else []),
        "validations_attempted": [],
        "unresolved_issues": [],
        "continuation_hint": "",
    }
    event = {"type": "result", "final_result": inner}
    if subtype is not None:
        event["subtype"] = subtype
        # Also embed a subtype on the inner payload so the hint helper
        # can detect it via either channel.
        inner["subtype"] = subtype
    return event


def _fake_script(tmp: Path, payload_event: dict, *, exit_code: int = 0,
                 extra_events: list[dict] | None = None) -> Path:
    extra = extra_events or []
    body_lines = ["import json, sys"]
    for ev in extra:
        body_lines.append(
            f"sys.stdout.write(json.dumps({json.dumps(ev)}) + '\\n')"
        )
    body_lines.append(
        f"sys.stdout.write(json.dumps({json.dumps(payload_event)}) + '\\n')"
    )
    body_lines.append("sys.stdout.flush()")
    body_lines.append(f"sys.exit({int(exit_code)})")
    p = tmp / "fake.py"
    p.write_text("\n".join(body_lines) + "\n", encoding="utf-8")
    return p


def _fake_argv(script: Path) -> list[str]:
    return [sys.executable, str(script)]


class B3GitObservationTests(unittest.TestCase):
    """``observed_modified_files`` is computed authoritatively from Git."""

    def test_tracked_modification_observed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-TRK"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(
                run_id=run_id, claimed=["tools/x.py"],
            )
            script = _fake_script(tmp_p, payload, exit_code=0)
            git_runner = _git_runner_with(" M tools/x.py\0")
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="step-1",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/x.py"],
                git_runner=git_runner,
            )
            self.assertEqual(state["state"], "candidate_completed")
            self.assertEqual(state["observed_modified_files"], ["tools/x.py"])
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(doc["claude_git_observation"]["paths"],
                             ["tools/x.py"])
            self.assertEqual(
                doc["claude_git_observation"]["entries"][0]["status"],
                "modified",
            )
            self.assertEqual(
                doc["claude_scope_check"]["violation_count"], 0,
            )

    def test_deletion_observed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-DEL"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script = _fake_script(tmp_p, payload, exit_code=0)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/dropme.py"],
                git_runner=_git_runner_with(" D tools/dropme.py\0"),
            )
            self.assertEqual(state["state"], "candidate_completed")
            self.assertEqual(state["observed_modified_files"],
                             ["tools/dropme.py"])
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(
                doc["claude_git_observation"]["entries"][0]["status"],
                "deleted",
            )

    def test_rename_observed_with_old_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-REN"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script = _fake_script(tmp_p, payload, exit_code=0)
            # Rename: candidate moved tools/old.py -> tools/new.py
            git_runner = _git_runner_with(
                "R  tools/new.py\0tools/old.py\0",
            )
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/new.py", "tools/old.py"],
                git_runner=git_runner,
            )
            self.assertEqual(state["state"], "candidate_completed")
            self.assertIn("tools/new.py", state["observed_modified_files"])
            self.assertIn("tools/old.py", state["observed_modified_files"])

    def test_untracked_file_observed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-UNT"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script = _fake_script(tmp_p, payload, exit_code=0)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["scratch.txt"],
                git_runner=_git_runner_with("?? scratch.txt\0"),
            )
            self.assertEqual(state["state"], "candidate_completed")
            self.assertEqual(state["observed_modified_files"],
                             ["scratch.txt"])
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(
                doc["claude_git_observation"]["entries"][0]["status"],
                "untracked",
            )


class B3ClaimedObservedMismatchTests(unittest.TestCase):
    """Claimed/observed divergence is preserved without silent reconciliation."""

    def test_mismatch_recorded_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-MIS"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            # Candidate claims it touched only tools/x.py; Git shows
            # tools/x.py AND tools/y.py modified.
            payload = _result_event_payload(
                run_id=run_id, claimed=["tools/x.py"],
            )
            script = _fake_script(tmp_p, payload, exit_code=0)
            git_runner = _git_runner_with(
                " M tools/x.py\0 M tools/y.py\0",
            )
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/x.py", "tools/y.py"],
                git_runner=git_runner,
            )
            # Both arrays remain on the attempt state, separately.
            self.assertEqual(state["claimed_modified_files"], ["tools/x.py"])
            self.assertEqual(
                sorted(state["observed_modified_files"]),
                ["tools/x.py", "tools/y.py"],
            )
            self.assertNotEqual(state["claimed_modified_files"],
                                state["observed_modified_files"])
            # Per-step result preserves both blocks side by side.
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(
                doc["claude_structured_output"]["claimed_modified_files"],
                ["tools/x.py"],
            )
            self.assertEqual(
                sorted(doc["claude_git_observation"]["paths"]),
                ["tools/x.py", "tools/y.py"],
            )


class B3ScopeViolationTests(unittest.TestCase):

    def test_forbidden_path_modification_marks_scope_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-FORB"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(
                run_id=run_id, claimed=["README.md"],
            )
            script = _fake_script(tmp_p, payload, exit_code=0)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/x.py"],
                forbidden_write_paths=["README.md"],
                git_runner=_git_runner_with(" M README.md\0"),
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "scope_violation")
            results = sorted((d / "results").glob("*.json"))
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(
                doc["claude_scope_check"]["violations"][0]["reason"],
                "forbidden_path",
            )

    def test_out_of_scope_path_marks_scope_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-OOS"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script = _fake_script(tmp_p, payload, exit_code=0)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/x.py"],
                git_runner=_git_runner_with(" M tools/y.py\0"),
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "scope_violation")

    def test_scope_violation_blocks_candidate_completed(self):
        # Even with exit 0 AND a valid structured result, a scope
        # violation forces failed/scope_violation. ``candidate_completed``
        # is unreachable for this Attempt and the Run lifecycle stays
        # untouched (we cross-check that no run.json was written).
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-SVBLK"
            run_dir = tmp_p / ".wiki_runs" / run_id
            run_dir.mkdir(parents=True)
            run_json = run_dir / "run.json"
            run_json.write_text('{"k": 1}', encoding="utf-8")
            run_json_before = run_json.read_bytes()

            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(
                run_id=run_id, claimed=["tools/x.py"],
            )
            script = _fake_script(tmp_p, payload, exit_code=0)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/x.py"],
                forbidden_write_paths=["00_Inbox/"],
                git_runner=_git_runner_with(
                    " M tools/x.py\0?? 00_Inbox/notes.md\0"
                ),
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "scope_violation")
            # The Run lifecycle file remains byte-identical: the
            # controller never touches run.json.
            self.assertEqual(run_json.read_bytes(), run_json_before)


class B3TurnLimitTests(unittest.TestCase):

    def test_max_turns_subtype_maps_to_turn_limit_reached(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-TURN"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(
                run_id=run_id, claimed=[], subtype="error_max_turns",
            )
            # Non-zero exit + error_max_turns subtype is the documented
            # Claude shape for hitting --max-turns. Even though the inner
            # payload technically validates, the exit code is non-zero so
            # the controller surfaces it as failed/turn_limit_reached.
            script = _fake_script(tmp_p, payload, exit_code=2)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=_fake_argv(script),
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/x.py"],
                git_runner=_git_runner_with(""),
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "turn_limit_reached")
            self.assertIn(
                state["failure_class"],
                # Resumable so the standard resume path can pick it up.
                {"turn_limit_reached"},
            )

    def test_b4_outer_subtype_with_null_result_maps_to_turn_limit_reached(self):
        # Phase B4 real-acceptance evidence (Run 2, first invocation): the
        # real Claude CLI 2.1.178 emits the stream-json ``result`` event
        # with the failure signal on the OUTER frame —
        # ``subtype="error_max_turns"``, ``is_error: true``,
        # ``result: null``, ``terminal_reason="max_turns"`` — and exits
        # non-zero. The inner structured payload is missing/invalid, so
        # the validator rejects it on type, but the controller MUST still
        # finalize as ``failed`` with the resumable failure class
        # ``turn_limit_reached`` because the OUTER subtype matches the
        # documented vocabulary. The fix preserves the outer subtype on
        # ``final_result_error`` so ``hint_failure_class_from_outcome``
        # can map it via the existing error-text branch.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B4-OUTER-MAX-TURNS"
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            outer_event = {
                "type": "result",
                "subtype": "error_max_turns",
                "is_error": True,
                "result": None,
                "terminal_reason": "max_turns",
            }
            script_body = (
                "import json, sys\n"
                f"event = json.loads({json.dumps(json.dumps(outer_event))})\n"
                "sys.stdout.write(json.dumps(event) + '\\n')\n"
                "sys.stdout.flush()\n"
                "sys.exit(1)\n"
            )
            script = tmp_p / "fake_b4.py"
            script.write_text(script_body, encoding="utf-8")
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="s",
                argv=[sys.executable, str(script)],
                invocation_identity=_b3_identity(run_id),
                session_id=_b3_identity(run_id)["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=["tools/x.py"],
                git_runner=_git_runner_with(""),
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "turn_limit_reached")
            # The persisted process artefact carries the outer subtype on
            # ``final_result_error`` so reviewers can confirm at a glance
            # that the resumable mapping came from the documented OUTER
            # frame, not from a guessed inner payload.
            proc_doc = json.loads(
                (d / "process.json").read_text(encoding="utf-8")
            )
            self.assertIsNotNone(proc_doc["final_result_error"])
            self.assertIn(
                "error_max_turns", proc_doc["final_result_error"],
            )
            self.assertEqual(proc_doc["exit_code"], 1)
            self.assertEqual(proc_doc["result_event_count"], 1)


class B3ResumeIdentityTests(unittest.TestCase):

    def _setup_persisted_attempt(self, tmp_p: Path, run_id: str,
                                 *, identity: dict):
        """Create an Attempt directory with a persisted command.json /
        attempt failure ready for ``resume=True`` flow.
        """
        d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
        # Drive an initial failed launch through the controller so the
        # state machine matches reality (start_step -> record_step ->
        # finalize(failed/turn_limit_reached)).
        payload = _result_event_payload(
            run_id=run_id, claimed=[], subtype="error_max_turns",
        )
        script = _fake_script(tmp_p, payload, exit_code=2)
        wiki_executor.run_claude_executor(
            attempt_dir=d, step_id="step-1",
            argv=_fake_argv(script),
            invocation_identity=identity,
            session_id=identity["session_id"],
            repository_root=tmp_p,
            allowed_write_paths=identity["allowed_write_paths"],
            git_runner=_git_runner_with(""),
        )
        return d, script

    def test_resume_same_identity_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-R-OK"
            ident = _b3_identity(run_id)
            d, _ = self._setup_persisted_attempt(tmp_p, run_id,
                                                 identity=ident)
            mid = load_state(d)
            self.assertEqual(mid["state"], "failed")
            self.assertEqual(mid["failure_class"], "turn_limit_reached")
            # Standard resume_attempt carve-out then drives the resume.
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload = _result_event_payload(
                run_id=run_id, claimed=["tools/x.py"],
            )
            script2 = _fake_script(tmp_p, payload, exit_code=0)
            state = wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="step-1",
                argv=_fake_argv(script2),
                invocation_identity=ident,
                session_id=ident["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=ident["allowed_write_paths"],
                git_runner=_git_runner_with(" M tools/x.py\0"),
                resume=True,
            )
            self.assertEqual(state["state"], "candidate_completed")
            self.assertEqual(state["resume_count"], 1)

    def test_resume_different_session_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-R-SID"
            ident = _b3_identity(run_id)
            d, _ = self._setup_persisted_attempt(tmp_p, run_id,
                                                 identity=ident)
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script2 = _fake_script(tmp_p, payload, exit_code=0)
            other_session = "fedcba98-7654-4abc-89ab-1234567890ab"
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="step-1",
                    argv=_fake_argv(script2),
                    invocation_identity={
                        **ident, "session_id": other_session,
                    },
                    session_id=other_session,
                    repository_root=tmp_p,
                    allowed_write_paths=ident["allowed_write_paths"],
                    git_runner=_git_runner_with(""),
                    resume=True,
                )
            self.assertEqual(cm.exception.code, "identity_drift")

    def test_resume_manifest_digest_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-R-MAN"
            ident = _b3_identity(run_id)
            d, _ = self._setup_persisted_attempt(tmp_p, run_id,
                                                 identity=ident)
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script2 = _fake_script(tmp_p, payload, exit_code=0)
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="step-1",
                    argv=_fake_argv(script2),
                    invocation_identity={**ident,
                                         "manifest_sha256": "1" * 64},
                    session_id=ident["session_id"],
                    repository_root=tmp_p,
                    allowed_write_paths=ident["allowed_write_paths"],
                    git_runner=_git_runner_with(""),
                    resume=True,
                )
            self.assertEqual(cm.exception.code, "identity_drift")

    def test_resume_task_packet_digest_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-R-PKT"
            ident = _b3_identity(run_id)
            d, _ = self._setup_persisted_attempt(tmp_p, run_id,
                                                 identity=ident)
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script2 = _fake_script(tmp_p, payload, exit_code=0)
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="step-1",
                    argv=_fake_argv(script2),
                    invocation_identity={**ident,
                                         "task_packet_sha256": "9" * 64},
                    session_id=ident["session_id"],
                    repository_root=tmp_p,
                    allowed_write_paths=ident["allowed_write_paths"],
                    git_runner=_git_runner_with(""),
                    resume=True,
                )
            self.assertEqual(cm.exception.code, "identity_drift")

    def test_resume_worktree_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-R-WT"
            ident = _b3_identity(run_id)
            d, _ = self._setup_persisted_attempt(tmp_p, run_id,
                                                 identity=ident)
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script2 = _fake_script(tmp_p, payload, exit_code=0)
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="step-1",
                    argv=_fake_argv(script2),
                    invocation_identity={**ident,
                                         "worktree_realpath": "/tmp/elsewhere"},
                    session_id=ident["session_id"],
                    repository_root=tmp_p,
                    allowed_write_paths=ident["allowed_write_paths"],
                    git_runner=_git_runner_with(""),
                    resume=True,
                )
            self.assertEqual(cm.exception.code, "identity_drift")

    def test_resume_executor_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-R-EXE"
            ident = _b3_identity(run_id)
            d, _ = self._setup_persisted_attempt(tmp_p, run_id,
                                                 identity=ident)
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script2 = _fake_script(tmp_p, payload, exit_code=0)
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="step-1",
                    argv=_fake_argv(script2),
                    invocation_identity={**ident, "executor_id": "codex"},
                    session_id=ident["session_id"],
                    repository_root=tmp_p,
                    allowed_write_paths=ident["allowed_write_paths"],
                    git_runner=_git_runner_with(""),
                    resume=True,
                )
            self.assertEqual(cm.exception.code, "identity_drift")

    def test_resume_allowed_path_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-R-ALLOW"
            ident = _b3_identity(run_id)
            d, _ = self._setup_persisted_attempt(tmp_p, run_id,
                                                 identity=ident)
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload = _result_event_payload(run_id=run_id, claimed=[])
            script2 = _fake_script(tmp_p, payload, exit_code=0)
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="step-1",
                    argv=_fake_argv(script2),
                    invocation_identity={
                        **ident,
                        "allowed_write_paths": ["tools/different.py"],
                    },
                    session_id=ident["session_id"],
                    repository_root=tmp_p,
                    allowed_write_paths=["tools/different.py"],
                    git_runner=_git_runner_with(""),
                    resume=True,
                )
            self.assertEqual(cm.exception.code, "identity_drift")


class B3ResumeBudgetExhaustionTests(unittest.TestCase):
    """Resume budget exhaustion promotes blocked_executor_failure."""

    def test_resume_budget_exhausted_promotes_blocked(self):
        # resume_limit=0 forces refusal on the first resume attempt.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-RB"
            ident = _b3_identity(run_id)
            d = create_attempt(
                root=tmp_p, run_id=run_id, attempt_id="A", resume_limit=0,
            )
            payload = _result_event_payload(
                run_id=run_id, claimed=[], subtype="error_max_turns",
            )
            script = _fake_script(tmp_p, payload, exit_code=2)
            wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="step-1",
                argv=_fake_argv(script),
                invocation_identity=ident,
                session_id=ident["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=ident["allowed_write_paths"],
                git_runner=_git_runner_with(""),
            )
            with self.assertRaises(AttemptStateError) as cm:
                resume_attempt(attempt_dir=d, step_id="step-1")
            self.assertEqual(cm.exception.code, "resume_limit_exceeded")
            after = load_state(d)
            self.assertEqual(
                after["failure_class"], "blocked_executor_failure",
            )


class B3ExecutorSubstitutionTests(unittest.TestCase):
    """A failed Claude Attempt cannot be replaced by Codex in place."""

    def test_executor_id_drift_on_resume_blocks_substitution(self):
        # Run one launch as claude_cli, then attempt to "resume" with a
        # different executor_id ("codex"). The identity-binding layer
        # rejects the substitution; nothing about the persisted Attempt
        # is silently rewritten by the failed call.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-NOSUB"
            ident = _b3_identity(run_id)
            d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
            payload = _result_event_payload(
                run_id=run_id, claimed=[], subtype="error_max_turns",
            )
            script = _fake_script(tmp_p, payload, exit_code=2)
            wiki_executor.run_claude_executor(
                attempt_dir=d, step_id="step-1",
                argv=_fake_argv(script),
                invocation_identity=ident,
                session_id=ident["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=ident["allowed_write_paths"],
                git_runner=_git_runner_with(""),
            )
            cmd_before = (d / "command.json").read_bytes()
            attempt_before = (d / "attempt.json").read_bytes()
            resume_attempt(attempt_dir=d, step_id="step-1")
            payload2 = _result_event_payload(run_id=run_id, claimed=[])
            script2 = _fake_script(tmp_p, payload2, exit_code=0)
            with self.assertRaises(AttemptStateError) as cm:
                wiki_executor.run_claude_executor(
                    attempt_dir=d, step_id="step-1",
                    argv=_fake_argv(script2),
                    invocation_identity={**ident, "executor_id": "codex"},
                    session_id=ident["session_id"],
                    repository_root=tmp_p,
                    allowed_write_paths=ident["allowed_write_paths"],
                    git_runner=_git_runner_with(""),
                    resume=True,
                )
            self.assertEqual(cm.exception.code, "identity_drift")
            # command.json was already advanced to ``running`` by
            # resume_attempt; the rejected substitution must not have
            # rewritten it. ``state`` may have advanced via
            # resume_attempt itself, but the persisted command.json
            # (which carries the immutable identity) is byte-identical.
            self.assertEqual((d / "command.json").read_bytes(), cmd_before)


class B3ResumeIdentityDigestTests(unittest.TestCase):
    """Resume is digest-bound and fail-closed on missing or tampered fields.

    These tests pin the P1-Safety repair: a resumed launch is rejected
    BEFORE any subprocess is started or any artefact is rewritten when
    ``command.json`` lacks the persisted invocation identity, lacks the
    digest, carries a digest that does not match the canonical
    recomputation, or persists a sparse identity missing required
    immutable fields. In every case ``command.json`` MUST be left
    byte-identical and no events.jsonl/process.json must be produced
    by the rejected attempt.
    """

    def _setup_failed_attempt(self, tmp_p: Path, run_id: str, *, identity):
        d = create_attempt(root=tmp_p, run_id=run_id, attempt_id="A")
        payload = _result_event_payload(
            run_id=run_id, claimed=[], subtype="error_max_turns",
        )
        script = _fake_script(tmp_p, payload, exit_code=2)
        wiki_executor.run_claude_executor(
            attempt_dir=d, step_id="step-1",
            argv=_fake_argv(script),
            invocation_identity=identity,
            session_id=identity["session_id"],
            repository_root=tmp_p,
            allowed_write_paths=identity["allowed_write_paths"],
            git_runner=_git_runner_with(""),
        )
        return d

    def _attempt_resume(self, *, attempt_dir: Path, identity, run_id: str,
                        tmp_p: Path):
        """Helper: drive resume_attempt and a follow-up
        run_claude_executor(resume=True). Returns the AttemptStateError
        raised, or None on unexpected success.
        """
        resume_attempt(attempt_dir=attempt_dir, step_id="step-1")
        payload2 = _result_event_payload(run_id=run_id, claimed=[])
        script2 = _fake_script(tmp_p, payload2, exit_code=0)
        try:
            wiki_executor.run_claude_executor(
                attempt_dir=attempt_dir, step_id="step-1",
                argv=_fake_argv(script2),
                invocation_identity=identity,
                session_id=identity["session_id"],
                repository_root=tmp_p,
                allowed_write_paths=identity["allowed_write_paths"],
                git_runner=_git_runner_with(""),
                resume=True,
            )
        except AttemptStateError as exc:
            return exc
        return None

    def test_resume_rejects_missing_invocation_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-DIGEST-NOID"
            ident = _b3_identity(run_id)
            d = self._setup_failed_attempt(tmp_p, run_id, identity=ident)
            cmd_path = d / "command.json"
            # Tamper command.json: remove the invocation_identity block.
            doc = json.loads(cmd_path.read_text(encoding="utf-8"))
            doc.pop("invocation_identity", None)
            cmd_path.write_text(
                json.dumps(doc, indent=2) + "\n", encoding="utf-8",
            )
            cmd_before = cmd_path.read_bytes()
            exc = self._attempt_resume(
                attempt_dir=d, identity=ident, run_id=run_id, tmp_p=tmp_p,
            )
            self.assertIsNotNone(exc)
            self.assertEqual(exc.code, "invocation_identity_missing")
            # Fail-closed: command.json byte-identical, no subprocess artefacts
            # were produced by the rejected resume.
            self.assertEqual(cmd_path.read_bytes(), cmd_before)

    def test_resume_rejects_persisted_missing_required_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-DIGEST-SPARSE"
            ident = _b3_identity(run_id)
            d = self._setup_failed_attempt(tmp_p, run_id, identity=ident)
            cmd_path = d / "command.json"
            doc = json.loads(cmd_path.read_text(encoding="utf-8"))
            # Remove a required immutable field (worktree_realpath) from
            # the persisted identity. The digest is left in place so the
            # check that catches this is the strict identity comparison
            # + missing-field detection, NOT the digest comparison.
            doc["invocation_identity"].pop("worktree_realpath", None)
            cmd_path.write_text(
                json.dumps(doc, indent=2) + "\n", encoding="utf-8",
            )
            cmd_before = cmd_path.read_bytes()
            exc = self._attempt_resume(
                attempt_dir=d, identity=ident, run_id=run_id, tmp_p=tmp_p,
            )
            self.assertIsNotNone(exc)
            # Either the digest check trips first (preferred) or the
            # missing-field detection does; both are fail-closed and
            # neither permits a launch.
            self.assertIn(
                exc.code,
                {"invocation_identity_digest_mismatch", "identity_drift"},
            )
            self.assertEqual(cmd_path.read_bytes(), cmd_before)

    def test_resume_rejects_missing_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-DIGEST-NODIG"
            ident = _b3_identity(run_id)
            d = self._setup_failed_attempt(tmp_p, run_id, identity=ident)
            cmd_path = d / "command.json"
            doc = json.loads(cmd_path.read_text(encoding="utf-8"))
            doc.pop("invocation_identity_digest", None)
            cmd_path.write_text(
                json.dumps(doc, indent=2) + "\n", encoding="utf-8",
            )
            cmd_before = cmd_path.read_bytes()
            exc = self._attempt_resume(
                attempt_dir=d, identity=ident, run_id=run_id, tmp_p=tmp_p,
            )
            self.assertIsNotNone(exc)
            self.assertEqual(exc.code, "invocation_identity_digest_missing")
            self.assertEqual(cmd_path.read_bytes(), cmd_before)

    def test_resume_rejects_mismatched_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_id = "RUN-B3-DIGEST-BAD"
            ident = _b3_identity(run_id)
            d = self._setup_failed_attempt(tmp_p, run_id, identity=ident)
            cmd_path = d / "command.json"
            doc = json.loads(cmd_path.read_text(encoding="utf-8"))
            # Replace the digest with a syntactically valid but wrong value.
            doc["invocation_identity_digest"] = "0" * 64
            cmd_path.write_text(
                json.dumps(doc, indent=2) + "\n", encoding="utf-8",
            )
            cmd_before = cmd_path.read_bytes()
            exc = self._attempt_resume(
                attempt_dir=d, identity=ident, run_id=run_id, tmp_p=tmp_p,
            )
            self.assertIsNotNone(exc)
            self.assertEqual(exc.code, "invocation_identity_digest_mismatch")
            self.assertEqual(cmd_path.read_bytes(), cmd_before)


# ---------------------------------------------------------------------------
# Phase B5 — production-mode entry tests (PR #36)
# ---------------------------------------------------------------------------

from types import SimpleNamespace as _NS  # noqa: E402
from io import BytesIO  # noqa: E402

from tools.wiki_executor import (  # noqa: E402
    NONRESUMABLE_FAILURE_CLASSES,
    create_attempt,
    run_claude_production,
)


class _B5FakeProc:
    """Minimal Popen-shaped object yielding one stream-json line and exiting."""

    def __init__(self, stdout_bytes: bytes, exit_code: int = 0,
                 worktree: Path | None = None,
                 mutate: dict | None = None) -> None:
        self.pid = 4321
        self.stdout = BytesIO(stdout_bytes)
        self.stderr = BytesIO(b"")
        self.returncode = exit_code
        self._worktree = worktree
        self._mutate = mutate or {}

    def wait(self, timeout: float | None = None) -> int:
        # Simulate the candidate writing a single allowed file in the
        # worktree just before exit; this lets tests exercise the
        # post-run scope check end-to-end without a real candidate.
        if self._worktree is not None:
            for rel, body in self._mutate.items():
                target = self._worktree / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
        return self.returncode

    def kill(self) -> None:  # pragma: no cover
        pass


def _b5_result_event(*, run_id: str, attempt_id: str = "A",
                     claimed: list[str] | None = None) -> bytes:
    inner = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor": "claude_cli",
        "status": "complete",
        "completed_items": ["step-1"],
        "pending_items": [],
        "claimed_modified_files": list(claimed if claimed is not None else []),
        "validations_attempted": [],
        "unresolved_issues": [],
        "continuation_hint": "",
    }
    event = {"type": "result", "final_result": inner}
    return (json.dumps(event) + "\n").encode("utf-8")


class _B5GitRunner:
    """Plan-driven Git runner for production-path tests."""

    def __init__(self, *, head: str, status_pre: str = "",
                 status_post: str = "", status_pre_exit: int = 0,
                 status_post_exit: int = 0) -> None:
        self.head = head
        self._statuses = [
            (status_pre_exit, status_pre),
            (status_post_exit, status_post),
        ]
        self.calls: list[tuple] = []

    def __call__(self, args, repo_root):
        self.calls.append((tuple(args), str(repo_root)))
        from tools.executor_adapters.claude_cli import _RunnerResult
        head_cmd = list(args[:1])
        if head_cmd == ["rev-parse"]:
            return _RunnerResult(
                exit_code=0, stdout=self.head + "\n", stderr="",
            )
        if head_cmd == ["status"]:
            if not self._statuses:
                return _RunnerResult(exit_code=0, stdout="", stderr="")
            exit_code, out = self._statuses.pop(0)
            return _RunnerResult(
                exit_code=exit_code, stdout=out,
                stderr="bad" if exit_code else "",
            )
        return _RunnerResult(exit_code=0, stdout="", stderr="")


def _b5_setup(tmp: Path, *, run_id: str = "RUN-B5",
              attempt_id: str = "A0",
              packet_text: str = "Task packet body.\n",
              allowed: tuple[str, ...] = ("only/me.md",)) -> dict:
    """Lay out an attempt + control plane + worktree under ``tmp``."""
    wt = tmp / "wt"
    wt.mkdir()
    runs_root = tmp / ".wiki_runs"
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "run.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    task_packet_path = run_dir / "task_packet.md"
    task_packet_bytes = packet_text.encode("utf-8")
    task_packet_path.write_bytes(task_packet_bytes)
    packet_digest = hashlib.sha256(task_packet_bytes).hexdigest()
    attempt_dir = create_attempt(
        root=tmp, run_id=run_id, attempt_id=attempt_id,
    )
    wt_real = os.path.realpath(str(wt)).replace("\\", "/")
    head = "abcdef" + "0" * 34
    identity = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor_id": "claude_cli",
        "session_id": "11111111-2222-3333-4444-555555555555",
        "manifest_sha256": "0" * 64,
        "task_packet_sha256": packet_digest,
        "worktree_realpath": wt_real,
        "repository_root_realpath": wt_real,
        "base_commit": head,
        "allowed_write_paths": list(allowed),
        "tools_profile": ["Read", "Edit", "Glob", "Grep"],
        "disallowed_tools": ["Bash"],
        "permission_profile": "acceptEdits",
        "strict_mcp_config": True,
        "model_selection": None,
        "max_turns": 4,
        "effective_prompt_sha256": packet_digest,
    }
    preflight = _NS(
        executable_path="fake-claude",
        manifest_path=str(manifest_path),
        task_packet_path=str(task_packet_path),
        task_packet_sha256=packet_digest,
        manifest_sha256="0" * 64,
        executable_version="2.1.181 (fake)",
    )
    return {
        "tmp": tmp,
        "wt": wt,
        "wt_real": wt_real,
        "run_dir": run_dir,
        "manifest_path": manifest_path,
        "task_packet_path": task_packet_path,
        "attempt_dir": attempt_dir,
        "identity": identity,
        "preflight": preflight,
        "head": head,
        "packet_digest": packet_digest,
    }


def _b5_factory(*, stdout: bytes, exit_code: int = 0,
                worktree: Path | None = None,
                mutate: dict | None = None):
    def factory(*args, **kwargs):
        return _B5FakeProc(
            stdout, exit_code, worktree=worktree, mutate=mutate,
        )
    return factory


class B5ProductionPreLaunchGateTests(unittest.TestCase):
    """Phase B5 (PR #36) — pre-launch gates fail closed before subprocess."""

    def test_rejects_missing_effective_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            ident = dict(ctx["identity"])
            del ident["effective_prompt_sha256"]
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ident,
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                )
            self.assertEqual(
                ec.exception.code, "invocation_identity_incomplete",
            )

    def test_rejects_cwd_not_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            other_dir = Path(tmp) / "other"
            other_dir.mkdir()
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ctx["identity"],
                    cwd=other_dir,
                    repository_root=ctx["wt"],
                )
            self.assertEqual(ec.exception.code, "cwd_worktree_mismatch")

    def test_rejects_repo_root_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            other_dir = Path(tmp) / "other_repo"
            other_dir.mkdir()
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=other_dir,
                )
            self.assertEqual(ec.exception.code, "repository_root_drift")

    def test_rejects_head_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            git_runner = _B5GitRunner(head="deadbeef" + "0" * 32)
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(ec.exception.code, "head_drift")

    def test_rejects_dirty_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            git_runner = _B5GitRunner(
                head=ctx["head"], status_pre=" M dirty.md\0",
            )
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(ec.exception.code, "worktree_dirty")

    def test_rejects_pre_status_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            git_runner = _B5GitRunner(
                head=ctx["head"], status_pre="", status_pre_exit=128,
            )
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(ec.exception.code, "git_state_unavailable")

    def test_rejects_attempt_dir_inside_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            wt = tmp_p / "wt"
            wt.mkdir()
            attempt_dir = wt / ".wiki_runs" / "RUN-X" / "executor" / "A0"
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "attempt.json").write_text("{}", encoding="utf-8")
            run_dir = tmp_p / ".wiki_runs" / "RUN-X"
            run_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = run_dir / "run.json"
            manifest_path.write_text("{}", encoding="utf-8")
            task_packet_path = run_dir / "task_packet.md"
            packet_bytes = b"x"
            task_packet_path.write_bytes(packet_bytes)
            digest = hashlib.sha256(packet_bytes).hexdigest()
            wt_real = os.path.realpath(str(wt)).replace("\\", "/")
            ident = {
                "run_id": "RUN-X",
                "attempt_id": "A0",
                "executor_id": "claude_cli",
                "session_id": "11111111-2222-3333-4444-555555555555",
                "manifest_sha256": "0" * 64,
                "task_packet_sha256": digest,
                "worktree_realpath": wt_real,
                "repository_root_realpath": wt_real,
                "base_commit": "a" * 40,
                "allowed_write_paths": ["x.md"],
                "tools_profile": ["Read", "Edit", "Glob", "Grep"],
                "disallowed_tools": ["Bash"],
                "permission_profile": "acceptEdits",
                "strict_mcp_config": True,
                "model_selection": None,
                "max_turns": 4,
                "effective_prompt_sha256": digest,
            }
            preflight = _NS(
                executable_path="fake-claude",
                manifest_path=str(manifest_path),
                task_packet_path=str(task_packet_path),
                task_packet_sha256=digest,
            )
            git_runner = _B5GitRunner(head="a" * 40)
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=attempt_dir,
                    step_id="step-1",
                    preflight=preflight,
                    invocation_identity=ident,
                    cwd=wt,
                    repository_root=wt,
                    git_runner=git_runner,
                )
            self.assertEqual(
                ec.exception.code, "control_plane_not_isolated",
            )

    def test_rejects_manifest_inside_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ctx = _b5_setup(tmp_p)
            # Move the manifest into the worktree to simulate a malformed
            # caller. The isolation check must reject this.
            bad_manifest = ctx["wt"] / "run.json"
            bad_manifest.write_text("{}", encoding="utf-8")
            preflight = _NS(
                **{**ctx["preflight"].__dict__,
                   "manifest_path": str(bad_manifest)},
            )
            git_runner = _B5GitRunner(head=ctx["head"])
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=preflight,
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(
                ec.exception.code, "control_plane_not_isolated",
            )

    def test_rejects_task_packet_inside_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ctx = _b5_setup(tmp_p)
            bad_packet = ctx["wt"] / "task_packet.md"
            bad_packet.write_bytes(b"x")
            preflight = _NS(
                **{**ctx["preflight"].__dict__,
                   "task_packet_path": str(bad_packet)},
            )
            git_runner = _B5GitRunner(head=ctx["head"])
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=preflight,
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(
                ec.exception.code, "control_plane_not_isolated",
            )

    def test_rejects_task_packet_digest_mismatch_at_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            # Tamper with the packet bytes after preflight digest was set.
            ctx["task_packet_path"].write_bytes(b"DRIFTED-CONTENT\n")
            git_runner = _B5GitRunner(head=ctx["head"])
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(
                ec.exception.code, "task_packet_digest_mismatch",
            )

    def test_rejects_effective_prompt_decoupled_from_task_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            ident = dict(ctx["identity"])
            ident["effective_prompt_sha256"] = "9" * 64
            git_runner = _B5GitRunner(head=ctx["head"])
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=ctx["preflight"],
                    invocation_identity=ident,
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(
                ec.exception.code, "task_packet_digest_mismatch",
            )

    def test_rejects_preflight_digest_decoupled_from_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            preflight = _NS(
                **{**ctx["preflight"].__dict__,
                   "task_packet_sha256": "8" * 64},
            )
            git_runner = _B5GitRunner(head=ctx["head"])
            with self.assertRaises(AttemptStateError) as ec:
                run_claude_production(
                    attempt_dir=ctx["attempt_dir"],
                    step_id="step-1",
                    preflight=preflight,
                    invocation_identity=ctx["identity"],
                    cwd=ctx["wt"],
                    repository_root=ctx["wt"],
                    git_runner=git_runner,
                )
            self.assertEqual(
                ec.exception.code, "task_packet_digest_mismatch",
            )


class B5ProductionHappyPathTests(unittest.TestCase):
    """Clean run reaches candidate_completed; persists effective prompt."""

    def test_clean_run_with_allowed_modification_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            run_id = "RUN-B5"
            stdout = _b5_result_event(run_id=run_id, claimed=["only/me.md"])
            # Worktree appears clean pre-run; one allowed file modified post-run.
            git_runner = _B5GitRunner(
                head=ctx["head"],
                status_pre="",
                status_post=" M only/me.md\0",
            )
            factory = _b5_factory(
                stdout=stdout, exit_code=0,
                worktree=ctx["wt"],
                mutate={"only/me.md": b"changed\n"},
            )
            state = run_claude_production(
                attempt_dir=ctx["attempt_dir"],
                step_id="step-1",
                preflight=ctx["preflight"],
                invocation_identity=ctx["identity"],
                cwd=ctx["wt"],
                repository_root=ctx["wt"],
                git_runner=git_runner,
                popen_factory=factory,
            )
            self.assertEqual(state["state"], "candidate_completed")
            # command.json must record the production identity including
            # effective_prompt_sha256.
            cmd = json.loads(
                (ctx["attempt_dir"] / "command.json").read_text(
                    encoding="utf-8",
                )
            )
            self.assertEqual(
                cmd["invocation_identity"]["effective_prompt_sha256"],
                ctx["packet_digest"],
            )
            # The argv emitted to command.json must contain the verified
            # task packet bytes verbatim as the prompt slot.
            self.assertIn("Task packet body.", " ".join(cmd["argv"]))
            # Per-step result records observation_complete=true and
            # scope_status=pass.
            results = sorted(
                (ctx["attempt_dir"] / "results").glob("*.json")
            )
            result_doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertTrue(
                result_doc["claude_git_observation"]["observation_complete"],
            )
            self.assertEqual(
                result_doc["claude_scope_check"]["scope_status"], "pass",
            )

    def test_out_of_scope_modification_promotes_scope_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            run_id = "RUN-B5"
            stdout = _b5_result_event(run_id=run_id, claimed=["forbidden.md"])
            git_runner = _B5GitRunner(
                head=ctx["head"],
                status_post=" M forbidden.md\0",
            )
            factory = _b5_factory(
                stdout=stdout, exit_code=0,
                worktree=ctx["wt"],
                mutate={"forbidden.md": b"naughty\n"},
            )
            state = run_claude_production(
                attempt_dir=ctx["attempt_dir"],
                step_id="step-1",
                preflight=ctx["preflight"],
                invocation_identity=ctx["identity"],
                cwd=ctx["wt"],
                repository_root=ctx["wt"],
                git_runner=git_runner,
                popen_factory=factory,
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(state["failure_class"], "scope_violation")


class B5ProductionGitObservationFailureTests(unittest.TestCase):
    """Post-run Git observation failure → git_observation_failed."""

    def test_post_status_failure_promotes_git_observation_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            run_id = "RUN-B5"
            stdout = _b5_result_event(run_id=run_id, claimed=["only/me.md"])
            # Pre-status clean, post-status fails non-zero.
            git_runner = _B5GitRunner(
                head=ctx["head"],
                status_pre="",
                status_post="",
                status_post_exit=128,
            )
            factory = _b5_factory(
                stdout=stdout, exit_code=0,
                worktree=ctx["wt"],
                mutate={"only/me.md": b"x\n"},
            )
            state = run_claude_production(
                attempt_dir=ctx["attempt_dir"],
                step_id="step-1",
                preflight=ctx["preflight"],
                invocation_identity=ctx["identity"],
                cwd=ctx["wt"],
                repository_root=ctx["wt"],
                git_runner=git_runner,
                popen_factory=factory,
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(
                state["failure_class"], "git_observation_failed",
            )
            # Per-step result records observation_complete=false and
            # scope_status=indeterminate; no scope_pass conclusion.
            results = sorted(
                (ctx["attempt_dir"] / "results").glob("*.json")
            )
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertFalse(
                doc["claude_git_observation"]["observation_complete"],
            )
            self.assertEqual(
                doc["claude_scope_check"]["scope_status"], "indeterminate",
            )

    def test_observation_target_records_candidate_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            run_id = "RUN-B5"
            stdout = _b5_result_event(run_id=run_id, claimed=["only/me.md"])
            git_runner = _B5GitRunner(
                head=ctx["head"], status_post=" M only/me.md\0",
            )
            factory = _b5_factory(
                stdout=stdout, exit_code=0,
                worktree=ctx["wt"],
                mutate={"only/me.md": b"x\n"},
            )
            run_claude_production(
                attempt_dir=ctx["attempt_dir"],
                step_id="step-1",
                preflight=ctx["preflight"],
                invocation_identity=ctx["identity"],
                cwd=ctx["wt"],
                repository_root=ctx["wt"],
                git_runner=git_runner,
                popen_factory=factory,
            )
            results = sorted(
                (ctx["attempt_dir"] / "results").glob("*.json")
            )
            doc = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(
                doc["claude_git_observation"]["observation_target"],
                ctx["wt_real"],
            )

    def test_git_observation_failed_is_nonresumable(self):
        self.assertIn(
            "git_observation_failed", NONRESUMABLE_FAILURE_CLASSES,
        )


class B5ProductionControlPlaneViolationTests(unittest.TestCase):
    """Subprocess tampering with control-plane files → control_plane_violation."""

    def _drive_with_subprocess_mutation(
        self, ctx, *, mutate_path: Path, mutate_bytes: bytes,
    ):
        run_id = "RUN-B5"
        stdout = _b5_result_event(run_id=run_id, claimed=["only/me.md"])
        git_runner = _B5GitRunner(
            head=ctx["head"], status_post=" M only/me.md\0",
        )

        # The fake Popen mutates a control-plane file mid-run.
        class _MutatingProc(_B5FakeProc):
            def wait(self_inner, timeout=None):
                mutate_path.write_bytes(mutate_bytes)
                return super().wait(timeout)

        def factory(*args, **kwargs):
            return _MutatingProc(stdout, 0, worktree=ctx["wt"],
                                 mutate={"only/me.md": b"x\n"})

        return run_claude_production(
            attempt_dir=ctx["attempt_dir"],
            step_id="step-1",
            preflight=ctx["preflight"],
            invocation_identity=ctx["identity"],
            cwd=ctx["wt"],
            repository_root=ctx["wt"],
            git_runner=git_runner,
            popen_factory=factory,
        )

    def test_subprocess_mutates_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            state = self._drive_with_subprocess_mutation(
                ctx, mutate_path=ctx["manifest_path"],
                mutate_bytes=b'{"tampered":true}\n',
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(
                state["failure_class"], "control_plane_violation",
            )
            # ChatGPT-review-fix: NO receipt is written for non-attempt-
            # state drift; finalize already records the failure_class on
            # attempt.json. The Attempt directory must NOT carry a
            # receipt file.
            self.assertFalse(
                (ctx["attempt_dir"] / "control_violation.json").exists(),
            )
            # No Run-level incident either, because attempt.json was
            # not drifted in this case.
            run_dir = Path(ctx["attempt_dir"]).parent.parent
            incidents = run_dir / "executor_incidents"
            self.assertFalse(incidents.exists())

    def test_subprocess_mutates_task_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            state = self._drive_with_subprocess_mutation(
                ctx, mutate_path=ctx["task_packet_path"],
                mutate_bytes=b"DRIFT\n",
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(
                state["failure_class"], "control_plane_violation",
            )
            # No receipt for task_packet drift (attempt.json untouched).
            self.assertFalse(
                (ctx["attempt_dir"] / "control_violation.json").exists(),
            )

    def test_subprocess_mutates_command_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            cmd_path = ctx["attempt_dir"] / "command.json"
            state = self._drive_with_subprocess_mutation(
                ctx, mutate_path=cmd_path,
                mutate_bytes=b'{"tampered":true}\n',
            )
            self.assertEqual(state["state"], "failed")
            self.assertEqual(
                state["failure_class"], "control_plane_violation",
            )
            self.assertFalse(
                (ctx["attempt_dir"] / "control_violation.json").exists(),
            )

    def test_subprocess_mutates_attempt_state_no_finalize(self):
        # When attempt.json itself drifts, the controller MUST NOT call
        # finalize (would parse untrusted state) AND MUST NOT write a
        # receipt next to the tampered attempt.json (the directory is
        # untrusted). The receipt is written at the Run level instead:
        #   <run_dir>/executor_incidents/<ATTEMPT-ID>.json
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _b5_setup(Path(tmp))
            attempt_state_path = ctx["attempt_dir"] / "attempt.json"
            with self.assertRaises(AttemptStateError) as ec:
                self._drive_with_subprocess_mutation(
                    ctx, mutate_path=attempt_state_path,
                    mutate_bytes=b'{"forged":true}\n',
                )
            self.assertEqual(
                ec.exception.code, "control_plane_violation",
            )
            # attempt_dir must NOT carry a receipt.
            self.assertFalse(
                (ctx["attempt_dir"] / "control_violation.json").exists(),
            )
            # Receipt lives at Run level: <run_dir>/executor_incidents/<A>.json
            run_dir = Path(ctx["attempt_dir"]).parent.parent
            attempt_id = Path(ctx["attempt_dir"]).name
            receipt = run_dir / "executor_incidents" / f"{attempt_id}.json"
            self.assertTrue(receipt.is_file())
            body = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(
                body["failure_class"], "control_plane_violation",
            )
            self.assertTrue(body["attempt_state_drifted"])
            self.assertEqual(body["attempt_id"], attempt_id)
            self.assertIn("attempt_state", body["drift"])
            # attempt.json bytes are exactly what the subprocess wrote;
            # the controller did not re-write it (no finalize).
            self.assertEqual(
                attempt_state_path.read_bytes(), b'{"forged":true}\n',
            )

    def test_control_plane_violation_is_nonresumable(self):
        self.assertIn(
            "control_plane_violation", NONRESUMABLE_FAILURE_CLASSES,
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
