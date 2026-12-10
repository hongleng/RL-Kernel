"""Disable PEP 660 finders before a frozen checkout imports any candidate module."""

import sys

sys.meta_path[:] = [
    finder
    for finder in sys.meta_path
    if not getattr(finder, "__module__", type(finder).__module__).startswith(
        ("__editable__", "editables.")
    )
]
