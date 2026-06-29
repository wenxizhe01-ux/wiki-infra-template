"""Shared relative-path syntax helpers for :mod:`tools.wiki_executor` and
:mod:`tools.wiki_supervisor`. Pure: no filesystem, no policy, no third-party
imports. Callers map :class:`InvalidRelativePathError.code` to their own
error taxonomy.
"""

from __future__ import annotations


class InvalidRelativePathError(ValueError):
    """Codes: ``path_invalid``, ``path_absolute``, ``path_parent_traversal``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _is_absolute(p: str) -> bool:
    # POSIX root or Windows drive prefix (``C:foo`` and ``C:/foo`` alike).
    return p.startswith("/") or (len(p) >= 2 and p[1] == ":" and p[0].isalpha())


def normalize_repo_relative_path(path: str) -> str:
    """Executor-side normaliser: tolerates ``\\``, ``./``, repeated ``/``."""
    if not isinstance(path, str) or not path.strip():
        raise InvalidRelativePathError("path_invalid")
    norm = path.replace("\\", "/").strip()
    if _is_absolute(norm):
        raise InvalidRelativePathError("path_absolute")
    while norm.startswith("./"):
        norm = norm[2:]
    if ".." in norm.split("/"):
        raise InvalidRelativePathError("path_parent_traversal")
    segments = [s for s in norm.split("/") if s]
    if not segments:
        raise InvalidRelativePathError("path_invalid")
    return "/".join(segments)


def is_relative_posix_path(
    value: object, *, allow_trailing_slash: bool = False,
) -> bool:
    """Supervisor-side strict POSIX predicate; rejects ``\\`` and any ``:`` drive form outright."""
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    if value.startswith("/") or (len(value) >= 2 and value[1] == ":"):
        return False
    if value.endswith("/"):
        if not allow_trailing_slash:
            return False
        value = value[:-1]
        if not value:
            return False
    return all(part not in ("", ".", "..") for part in value.split("/"))


def path_matches_prefix(path: str, prefix: str) -> bool:
    """Exact file or directory child; ``Foo`` does not match ``FooBar``."""
    if path == prefix:
        return True
    if prefix.endswith("/"):
        return path.startswith(prefix)
    return path.startswith(prefix + "/")
