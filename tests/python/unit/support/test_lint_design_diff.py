"""Tests for selecting functions from zero-context Git diffs"""

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    "hunk, expected",
    [
        ("@@ -1 +0,0 @@\n-@decorator", ["first"]),
        ("@@ -2 +1,0 @@\n-@decorator", ["first", "second"]),
        ("@@ -3 +2,0 @@\n-# trailing note", ["second"]),
        ("@@ -1 +1 @@", ["first"]),
    ],
)
def test_changed_function_selection(request, monkeypatch, hunk, expected):
    """Review both sides of a deletion but only changed lines otherwise"""
    monkeypatch.syspath_prepend(request.config.rootpath / "support" / "lint")
    module = importlib.import_module("lint_design_llm")
    monkeypatch.setattr(module, "_changes", lambda _ref: {"sample.py": hunk})
    args = SimpleNamespace(intent=None, llm_config=Path(__file__), diff="HEAD")
    reviewer = module.Reviewer(args)
    text = "def first(): pass\ndef second(): pass\n"
    functions = [(node.name, node) for node in ast.parse(text).body]

    reviewer.collect("sample.py", text, functions)

    assert [target.name for target in reviewer.targets] == expected


def test_deletion_bounds(request, monkeypatch):
    """Clamp deletion ranges to surviving source lines"""
    monkeypatch.syspath_prepend(request.config.rootpath / "support" / "lint")
    module = importlib.import_module("lint_design_diff")
    patch = "@@ -1 +0,0 @@\n-@decorator\n@@ -4 +2,0 @@\n-# trailing note"

    assert module.changed_line_ranges(patch, 2) == [(1, 1), (2, 2)]
    assert module.changed_line_ranges("@@ -1 +0,0 @@\n-# note", 0) == []


if __name__ == "__main__":
    pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])
