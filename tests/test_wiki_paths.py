"""Tests for the shared relative-path helpers in :mod:`tools.wiki_paths`.

Pins the syntactic behaviour both consumers rely on, plus two cross-module
regression tests proving they actually delegate to the shared module.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import wiki_executor, wiki_paths, wiki_supervisor  # noqa: E402
from tools.wiki_paths import (  # noqa: E402
    InvalidRelativePathError,
    is_relative_posix_path,
    normalize_repo_relative_path,
    path_matches_prefix,
)


class NormalizeRepoRelativePathTests(unittest.TestCase):
    """Executor-side normaliser: tolerant of ``\\`` / ``./`` / repeated ``/``."""

    def test_accepts(self):
        cases = [
            ("tools/wiki_paths.py", "tools/wiki_paths.py"),
            ("./tools/x.py", "tools/x.py"),
            ("a//b///c.txt", "a/b/c.txt"),
            ("tools\\wiki_paths.py", "tools/wiki_paths.py"),
            (".\\tools\\x.py", "tools/x.py"),
            (".", "."),  # legacy: ``.`` survives normalisation as-is
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_repo_relative_path(raw), expected)

    def test_rejects(self):
        cases = [
            ("/etc/passwd", "path_absolute"),
            ("C:/Temp/out.txt", "path_absolute"),
            ("C:\\Temp\\out.txt", "path_absolute"),
            ("C:relative", "path_absolute"),
            ("../escape", "path_parent_traversal"),
            ("a/../b", "path_parent_traversal"),
            ("..", "path_parent_traversal"),
            ("", "path_invalid"),
            ("   ", "path_invalid"),
            ("\t", "path_invalid"),
        ]
        for raw, code in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(InvalidRelativePathError) as cm:
                    normalize_repo_relative_path(raw)
                self.assertEqual(cm.exception.code, code)

    def test_rejects_non_string(self):
        for bad in (None, 1, ["x"], {"x": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidRelativePathError) as cm:
                    normalize_repo_relative_path(bad)  # type: ignore[arg-type]
                self.assertEqual(cm.exception.code, "path_invalid")


class IsRelativePosixPathTests(unittest.TestCase):
    """Supervisor-side strict POSIX predicate."""

    def test_matrix(self):
        # (value, allow_trailing_slash, expected)
        cases = [
            ("tools/wiki_paths.py", False, True),
            ("99_Audit_Logs/x.md", False, True),
            ("02_Compiled_Wiki/", False, False),       # no opt-in
            ("02_Compiled_Wiki/", True, True),         # opt-in
            ("/", True, False),                        # bare slash even w/ opt-in
            ("", False, False),
            ("/etc/passwd", False, False),
            ("C:/Temp", False, False),
            ("C:relative", False, False),
            ("tools\\x.py", False, False),             # backslash forbidden
            ("..", False, False),
            ("a/..", False, False),
            (".", False, False),
            ("./x", False, False),
            ("a//b", False, False),                    # consecutive separators
        ]
        for value, opt_in, expected in cases:
            with self.subTest(value=value, opt_in=opt_in):
                self.assertEqual(
                    is_relative_posix_path(
                        value, allow_trailing_slash=opt_in,
                    ),
                    expected,
                )

    def test_non_string_rejected(self):
        for bad in (None, 1, ["x"], {"x": 1}):
            with self.subTest(bad=bad):
                self.assertFalse(is_relative_posix_path(bad))


class PathMatchesPrefixTests(unittest.TestCase):
    def test_matrix(self):
        # (path, prefix, expected)
        cases = [
            ("README.md", "README.md", True),                              # exact
            ("05_Index/x.md", "05_Index/", True),                          # dir/
            ("tools/executor_adapters/x.py", "tools/", True),              # deeper
            ("05_Index/sub/x.md", "05_Index", True),                       # boundary
            ("05_Index/FooBar.md", "05_Index/Foo", False),                 # FooBar guard
            ("FooBar/x.md", "Foo", False),
            ("tools/x.py", "tests/", False),
        ]
        for path, prefix, expected in cases:
            with self.subTest(path=path, prefix=prefix):
                self.assertEqual(
                    path_matches_prefix(path, prefix), expected,
                )


class CrossModuleRegressionTests(unittest.TestCase):
    """Pin that both consumers actually delegate to the shared module."""

    def test_supervisor_aliases_share_identity(self):
        # ``assertIs`` is the strongest possible "no separate copy" guarantee.
        self.assertIs(
            wiki_supervisor._is_relative_posix_path,
            wiki_paths.is_relative_posix_path,
        )
        self.assertIs(
            wiki_supervisor._path_matches_prefix,
            wiki_paths.path_matches_prefix,
        )

    def test_executor_wrapper_preserves_type_code_and_message(self):
        # Success path round-trips through the shared normaliser.
        self.assertEqual(
            wiki_executor.normalize_relative_path(".\\a\\b.txt", label="x"),
            "a/b.txt",
        )
        # Failure paths: same exception type, original code, original
        # label-aware message preserved across the refactor.
        cases = [
            ("/abs", "path_absolute",
             "x contains an absolute path: '/abs'"),
            ("../up", "path_parent_traversal",
             "x contains parent directory traversal: '../up'"),
            ("", "path_invalid",
             "x contains an empty or whitespace-only entry"),
            ("./", "path_invalid",
             "x normalised to empty path: './'"),
        ]
        for raw, code, message in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(wiki_executor.AttemptStateError) as cm:
                    wiki_executor.normalize_relative_path(raw, label="x")
                self.assertIsInstance(cm.exception, wiki_executor.AttemptStateError)
                self.assertEqual(cm.exception.code, code)
                self.assertEqual(cm.exception.message, message)


if __name__ == "__main__":
    unittest.main()
