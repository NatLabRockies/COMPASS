"""Review function design without importing scanned code."""

import argparse
import ast
import importlib
import os
import stat
import sys
import tokenize
from collections import Counter
from pathlib import Path
from typing import NamedTuple

if __package__:
    from .lint_design_rules import CLASS_RULES, FUNCTIONS, RULES, body_nodes
else:
    from lint_design_rules import CLASS_RULES, FUNCTIONS, RULES, body_nodes


class Finding(NamedTuple):
    """One review suggestion, ordered by source location and rule."""

    path: str
    line: int
    column: int
    rule: str
    name: str
    message: str
    suggestion: str
    why: str = ""
    end_line: int = 0

    @property
    def location(self):
        """str: Editor-friendly source location"""
        return f"{self.path}:{self.line}:{self.column}"

    def __str__(self):
        detail = f"{self.message} {self.suggestion}"
        if self.why:
            detail = f"{self.message} {self.why} Suggestion: {self.suggestion}"
            if self.end_line:
                detail = f"lines {self.line}-{self.end_line}: {detail}"
            detail = " ".join(detail.split())
        return f"{self.location}: {self.rule} {self.name} {detail}"


def main(argv=None):
    """Return 0 for a clean scan, 1 for findings, or 2 for errors"""
    args = _arguments(argv)
    try:
        reviewer = None
        if args.llm_config:
            reviewer = _import_sibling_module("lint_design_llm").Reviewer(args)
        findings = [
            finding
            for path in _discover(args.paths or [Path("compass")])
            for finding in _scan(path, reviewer)
        ]
    except (ImportError, OSError, ValueError) as error:
        print(f"lint-design: {error}", file=sys.stderr)
        return 2

    try:
        if reviewer:
            findings.extend(reviewer.run(Finding))
    except (OSError, ValueError) as error:
        print(f"lint-design: {error}", file=sys.stderr)
        _report(findings, args)
        return 2
    extra = reviewer.rules if reviewer and not args.dry_run else ()
    _report(findings, args, extra)
    return 1 if findings else 0


def _report(findings, args, extra_rules=()):
    """Render findings as Markdown, terminal output or plain text"""
    findings = sorted(findings)
    counts = Counter(finding.rule for finding in findings)
    if not args.simple_print:
        report = _import_sibling_module("lint_design_report")
        static_only = bool(args.llm_config and not extra_rules)
        if args.pr:
            report.print_pr_report(findings, static_only=static_only)
            return
        if report.RICH_AVAILABLE:
            report.print_report(findings, counts, static_only=static_only)
            return
    for finding in findings:
        print(finding)
    rules = [*RULES, *CLASS_RULES, *extra_rules]
    print(" | ".join(f"{rule}: {counts[rule]}" for rule in rules))


def _import_sibling_module(name):
    """Load a sibling module for script or package execution"""
    if __package__:
        name = f"{__package__}.{name}"
    return importlib.import_module(name)


def _arguments(argv):
    """Compile available arguments for lint CLI"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--simple-print",
        action="store_true",
        help="print one line per finding and rule totals without Rich",
    )
    output.add_argument(
        "--pr",
        action="store_true",
        help="print a Markdown checklist for a pull request review",
    )
    parser.add_argument(
        "--llm-config",
        type=Path,
        metavar="CONFIG",
        help="send selected functions to a configured model for CMP005-008",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--diff",
        metavar="REF",
        help="review tracked changes since the merge base with REF",
    )
    scope.add_argument(
        "--all",
        action="store_true",
        help="review every function (default with explicit paths)",
    )
    parser.add_argument(
        "--intent",
        metavar="TEXT",
        help="also review the selected diff against this goal (CMP009; "
        "implies --diff HEAD unless another ref is supplied)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="preview LLM inputs and estimated tokens without calling a model",
    )
    parser.add_argument(
        "--max-functions",
        type=int,
        help="abort above this count (default: 25 unless --all)",
    )
    args = parser.parse_args(argv)
    if args.intent is not None:
        if not args.intent.strip():
            parser.error("--intent requires a nonempty goal")
        if args.all:
            parser.error("--intent cannot be used with --all")
        args.diff = args.diff or "HEAD"
    if args.max_functions is not None and args.max_functions < 1:
        parser.error("--max-functions must be positive")
    if not args.llm_config and (
        args.diff or args.all or args.dry_run or args.max_functions
    ):
        parser.error("LLM review options require --llm-config")
    if not args.all and args.max_functions is None:
        args.max_functions = 25
    return args


def _discover(paths):
    """Look for python sources"""
    files = {file.resolve() for path in paths for file in _python_files(path)}
    sources = sorted(
        path for path in files if path.parts[-2:] != ("compass", "_version.py")
    )
    if not sources:
        message = f"{', '.join(map(str, paths))}: no Python sources found"
        raise ValueError(message)
    return sources


def _python_files(path):
    """Find specifically python files in the path"""
    mode = path.stat().st_mode
    if stat.S_ISDIR(mode):
        for root, _, names in path.walk(on_error=_raise_walk_error):
            yield from (root / name for name in names if name.endswith(".py"))
    elif stat.S_ISREG(mode) and path.suffix == ".py":
        yield path
    else:
        message = f"{path}: expected a Python file or directory"
        raise ValueError(message)


def _raise_walk_error(error):
    """Helper for handling errors during directory walk"""
    raise error


def _scan(path, reviewer=None):
    """Lint a python file"""
    try:
        display_path = Path(os.path.relpath(path)).as_posix()
    except ValueError:
        display_path = path.as_posix()
    text, tree = _load_source(path, display_path)
    definitions = list(_definitions(tree))
    if reviewer:
        functions = [
            (name, node)
            for name, node in definitions
            if isinstance(node, FUNCTIONS)
        ]
        reviewer.collect(display_path, text, functions)
    for name, node in definitions:
        if isinstance(node, ast.ClassDef):
            yield from _check_class(display_path, name, node)
        else:
            yield from _check_function(display_path, name, node)


def _load_source(path, relative):
    """Load source code and parse it into an AST"""
    try:
        with tokenize.open(path) as source:
            text = source.read()
        return text, ast.parse(text, filename=relative)
    except (SyntaxError, UnicodeError) as error:
        message = f"{relative}: {error}"
        raise ValueError(message) from error


def _definitions(node, prefix=""):
    """Yield qualified class and function definitions"""
    for child in ast.iter_child_nodes(node):
        scope = prefix
        if isinstance(child, (*FUNCTIONS, ast.ClassDef)):
            name = prefix + child.name
            yield name, child
            scope = name + "."
        yield from _definitions(child, scope)


def _check_class(relative, name, cls):
    """Apply checks that compare methods within a class"""
    for rule, check in CLASS_RULES.items():
        for method, node, message, suggestion in check(cls):
            yield Finding(
                relative,
                node.lineno,
                node.col_offset + 1,
                rule,
                f"{name}.{method}",
                message,
                suggestion,
                end_line=node.end_lineno,
            )


def _check_function(relative, name, function):
    """Apply lints to function"""
    body = list(body_nodes(function.body))
    for rule, check in RULES.items():
        result = check(function, body)
        if result:
            node, end_line, message, suggestion = result
            yield Finding(
                relative,
                node.lineno,
                node.col_offset + 1,
                rule,
                name,
                message,
                suggestion,
                end_line=end_line,
            )


if __name__ == "__main__":
    sys.exit(main())
