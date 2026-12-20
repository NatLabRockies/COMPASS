"""Review function design without importing scanned code."""

import argparse
import ast
import builtins
import importlib
import os
import stat
import sys
import tokenize
from collections import Counter
from pathlib import Path
from typing import NamedTuple


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (*_FUNCTIONS, ast.ClassDef, ast.Lambda)
_BLOCKS = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
)
_MAX_DEPTH = 3
_MIN_STATEMENTS = 3
_MIN_DELEGATIONS = 2
_MAX_INPUTS = 3
_MIN_TRANSFORMS = 3
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_TRANSFORMS = (ast.BinOp, ast.Subscript, ast.JoinedStr, *_COMPREHENSIONS)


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
            reviewer = _lint_module("lint_design_llm").Reviewer(args)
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
        report = _lint_module("lint_design_report")
        static_only = bool(args.llm_config and not extra_rules)
        if args.pr:
            report.print_pr_report(findings, static_only=static_only)
            return
        if report.RICH_AVAILABLE:
            report.print_report(findings, counts, static_only=static_only)
            return
    for finding in findings:
        print(finding)
    rules = [*_RULES, *extra_rules]
    print(" | ".join(f"{rule}: {counts[rule]}" for rule in rules))


def _lint_module(name):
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
    relative = Path(os.path.relpath(path)).as_posix()
    text, tree = _load_source(path, relative)
    functions = list(_functions(tree))
    if reviewer:
        reviewer.collect(relative, text, functions)
    for name, function in functions:
        yield from _check_function(relative, name, function)


def _load_source(path, relative):
    """Load source code and parse it into an AST"""
    try:
        with tokenize.open(path) as source:
            text = source.read()
        return text, ast.parse(text, filename=relative)
    except (SyntaxError, UnicodeError) as error:
        message = f"{relative}: {error}"
        raise ValueError(message) from error


def _functions(node, prefix=""):
    """Pick out all of the functions within the AST node"""
    for child in ast.iter_child_nodes(node):
        scope = prefix
        if isinstance(child, (*_FUNCTIONS, ast.ClassDef)):
            name = prefix + child.name
            if isinstance(child, _FUNCTIONS):
                yield name, child
            scope = name + "."
        yield from _functions(child, scope)


def _check_function(relative, name, function):
    """Apply lints to function"""
    body = list(_body_nodes(function.body))
    for rule, check in _RULES.items():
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


def _body_nodes(nodes, depth=0):
    """Yield nodes within the function body"""
    for node in nodes:
        if isinstance(node, _SCOPES):
            continue
        level = depth + isinstance(node, _BLOCKS)
        yield node, level
        for child in ast.iter_child_nodes(node):
            child_depth = depth if _is_elif(node, child) else level
            yield from _body_nodes([child], child_depth)


def _is_elif(parent, child):
    """Check for elif statement"""
    return (
        isinstance(parent, ast.If)
        and isinstance(child, ast.If)
        and child.col_offset == parent.col_offset
    )


def _accessor_name_violation(function, _body):
    """Check if function name violates accessor naming convention"""
    name = function.name
    if name.startswith("__") and name.endswith("__"):
        return None
    if name.lstrip("_").partition("_")[0] in {"get", "set"}:
        return (
            function,
            function.lineno,
            "starts with get/set.",
            "Name the specific action.",
        )
    return None


def _deep_nesting(_function, body):
    """Check for excessive nesting in the function body"""
    for node, depth in body:
        if depth > _MAX_DEPTH:
            return (
                node,
                node.lineno,
                f"reaches depth {depth}.",
                "Review this nested block.",
            )
    return None


class _Step(NamedTuple):
    """Data dependencies and structural evidence for one statement."""

    statement: ast.stmt
    reads: set[str]
    writes: set[str]
    transforms: int
    delegates: bool
    detailed: bool
    statement_count: int


def _mixed_abstraction(function, body):
    """Look for a connected run of detail inside a larger workflow."""
    if sum(_workflow_step(stmt) for stmt in function.body) < _MIN_DELEGATIONS:
        return None
    if any(isinstance(node, (ast.Global, ast.Nonlocal)) for node, _ in body):
        return None
    steps = [_analyze_step(stmt) for stmt in function.body]
    local = _local_names(function, steps)
    for block, following in _candidate_blocks(steps):
        suggestion = _extraction_suggestion(block, following, local)
        if suggestion:
            return (
                block[0].statement,
                block[-1].statement.end_lineno,
                *suggestion,
            )
    return None


def _workflow_step(stmt):
    """Count calls in context managers, not inside loops or branches."""
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return any(_workflow_step(child) for child in stmt.body)
    return _delegates(stmt)


def _delegates(node):
    """Recognize calls that are complete steps, not subexpressions."""
    if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)):
        return False
    value = node.value
    if isinstance(value, ast.Await):
        value = value.value
    return isinstance(value, ast.Call) and (
        _is_nonbuiltin_named_call(value)
        or (
            isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
        )
    )


def _analyze_step(statement):
    """Keep comprehension targets out of the surrounding scope."""
    nodes = [node for node, _ in _body_nodes([statement])]
    bound = _comprehension_targets(nodes)
    names = [node for node in nodes if isinstance(node, ast.Name)]
    return _Step(
        statement,
        {node.id for node in names if isinstance(node.ctx, ast.Load)} - bound,
        {node.id for node in names if isinstance(node.ctx, ast.Store)} - bound,
        sum(_is_transform_candidate(node) for node in nodes),
        _workflow_step(statement),
        any(_embedded_detail(node) for node in nodes),
        sum(isinstance(node, ast.stmt) for node in nodes),
    )


def _comprehension_targets(nodes):
    """Collect comprehension target names from the given nodes"""
    return {
        name.id
        for node in nodes
        if isinstance(node, ast.comprehension)
        for name in ast.walk(node.target)
        if isinstance(name, ast.Name)
    }


def _is_nonbuiltin_named_call(node):
    """Check the callee name without resolving shadowed builtins."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id not in vars(builtins)
    )


def _is_transform_candidate(node):
    """Recognize possible transforms, including all attribute calls"""
    return isinstance(node, _TRANSFORMS) or (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    )


def _embedded_detail(node):
    """Check if the node contains embedded detail"""
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        return isinstance(node.value, ast.Call)
    if isinstance(node, ast.Call):
        return any(isinstance(arg, ast.Call) for arg in node.args)
    return isinstance(node, (ast.BinOp, ast.JoinedStr, *_COMPREHENSIONS))


def _local_names(function, steps):
    """Collect local variable names including function parameters"""
    parameters = {
        arg.arg
        for arg in ast.iter_child_nodes(function.args)
        if isinstance(arg, ast.arg)
    }
    return parameters.union(*(step.writes for step in steps))


def _candidate_blocks(steps):
    """Identify candidate blocks of steps for linting"""
    for start, step in enumerate(steps):
        if not step.writes or not isinstance(
            step.statement, (ast.Assign, ast.AnnAssign)
        ):
            continue
        block = list(_connected_steps(steps[start:]))
        end = start + len(block)
        if (
            step.delegates
            and not step.detailed
            and len(block) > _MIN_STATEMENTS
        ):
            continue
        if _contrasts_with_workflow(block, steps[:start] + steps[end:]):
            yield block, steps[end:]


def _connected_steps(steps):
    """Stop at unrelated work, control flow or the next delegation."""
    defined = set()
    for step in steps:
        if defined and not step.reads & defined:
            break
        stmt = step.statement
        if not _continues_block(step, defined):
            break
        yield step
        if isinstance(stmt, ast.If):
            break
        defined.update(step.writes)


def _validation_guard(stmt, defined):
    """Recognize a check on a temporary that can reject the result."""
    reads = {
        node.id
        for node, _ in _body_nodes([stmt.test])
        if isinstance(node, ast.Name)
    }
    if stmt.orelse or not reads & defined:
        return False
    nodes = [node for node, _ in _body_nodes([stmt])]
    return any(isinstance(node, ast.Raise) for node in nodes) and not any(
        isinstance(node, ast.If) and _complex_test(node.test) for node in nodes
    )


def _continues_block(step, defined):
    """Determine if the step continues the current block"""
    match step.statement:
        case ast.If():
            return _validation_guard(step.statement, defined)
        case ast.Assign(value=value) | ast.AnnAssign(value=value):
            return _assignment_continues_block(value, step, defined)
        case ast.Expr(
            value=ast.Call(func=ast.Attribute(value=ast.Name() as obj))
        ):
            return obj.id in defined
        case _:
            return False


def _assignment_continues_block(value, step, defined):
    """Don't absorb a later call that consumes the prepared result."""
    if _is_nonbuiltin_named_call(value) or isinstance(
        value, (ast.Await, ast.Yield, ast.YieldFrom)
    ):
        return False
    match value:
        case ast.Call(func=ast.Attribute(value=ast.Name() as obj)) if defined:
            return (
                obj.id in defined
                or step.detailed
                or bool(step.writes & defined)
            )
        case _:
            return True


def _contrasts_with_workflow(block, outside):
    """Determine if the block contrasts with the surrounding workflow"""
    if not block or sum(step.delegates for step in outside) < _MIN_DELEGATIONS:
        return False
    return (
        sum(step.statement_count for step in block) >= _MIN_STATEMENTS
        and sum(step.transforms for step in block) >= _MIN_TRANSFORMS
        and (
            any(step.detailed for step in block)
            or isinstance(block[-1].statement, ast.If)
        )
    )


def _extraction_suggestion(block, following, local):
    """Describe a narrow interface rather than prescribing a rename."""
    inputs, defined = _block_inputs_and_definitions(block, local)
    live = _used_after(defined, following)
    internal = defined - live - inputs
    if not internal or len(inputs) > _MAX_INPUTS:
        return None
    last = block[-1].statement
    advice = _helper_result(last, live, following)
    if not advice:
        return None
    message = (
        "mixes workflow steps with inline logic on lines "
        f"{block[0].statement.lineno}-{last.end_lineno} "
        f"(inputs: {', '.join(sorted(inputs)) or 'none'}; "
        f"internal: {', '.join(sorted(internal))})."
    )
    return message, f"Consider extracting a helper {advice}."


def _block_inputs_and_definitions(block, local):
    """Count local reads as inputs only before their first write."""
    inputs = set()
    defined = set()
    for step in block:
        inputs.update((step.reads & local) - defined)
        defined.update(step.writes)
    return inputs, defined


def _used_after(defined, following):
    """Stop tracking a value when an assignment replaces it."""
    remaining = defined.copy()
    live = set()
    for step in following:
        live.update(remaining & step.reads)
        if isinstance(step.statement, (ast.Assign, ast.AnnAssign)):
            remaining.difference_update(step.writes)
    return live


def _helper_result(last, live, following):
    """Determine the appropriate helper result"""
    if isinstance(last, ast.If):
        if live:
            return None
        return "for validation; preserve any early return in the caller"
    if live:
        return _describe_return_value(live, following)
    if isinstance(last, ast.Assign) and isinstance(
        last.targets[0], ast.Attribute
    ):
        target = ast.unparse(last.targets[0])
        return f"to compute the value assigned to {target}"
    if isinstance(last, ast.Expr):
        return "for these related operations"
    return None


def _describe_return_value(live, following):
    """Allow several names only when used together in one argument."""
    if len(live) == 1:
        return f"returning {next(iter(live))}"
    grouped = _find_grouped_argument(live, following)
    if grouped is not None:
        return f"returning {ast.unparse(grouped)}"
    return None


def _find_grouped_argument(live, following):
    """Find a grouped argument that matches the live variables"""
    nodes = [
        node for step in following for node, _ in _body_nodes([step.statement])
    ]
    uses = [
        node
        for node in nodes
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in live
    ]
    for arg in _call_arguments(nodes):
        if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts == uses:
            return arg
    return None


def _call_arguments(nodes):
    """Yield all arguments from call nodes within the given nodes"""
    for node in nodes:
        if isinstance(node, ast.Call):
            yield from node.args
            yield from (kw.value for kw in node.keywords)


def _inline_decision(_function, body):
    """Find a decision with embedded computations and separate calls."""
    if not any(_delegates(node) for node, _ in body):
        return None
    for node, _ in body:
        if not isinstance(node, ast.If) or not _complex_test(node.test):
            continue
        test = node.test
        location = f"line {test.lineno}"
        if test.end_lineno != test.lineno:
            location = f"lines {test.lineno}-{test.end_lineno}"
        return (
            node,
            test.end_lineno,
            f"embeds transformations in the decision on {location}.",
            (
                "Consider extracting a named predicate that describes "
                "what is being checked."
            ),
        )
    return None


def _complex_test(test):
    """Determine if the test expression is complex"""
    nodes = [node for node, _ in _body_nodes([test])]
    return (
        any(isinstance(node, (ast.BoolOp, ast.Compare)) for node in nodes)
        and sum(
            _is_transform_candidate(node) or _is_nonbuiltin_named_call(node)
            for node in nodes
        )
        >= _MIN_TRANSFORMS
        and any(_embedded_detail(node) for node in nodes)
    )


_RULES = {
    "CMP001": _accessor_name_violation,
    "CMP002": _deep_nesting,
    "CMP003": _mixed_abstraction,
    "CMP004": _inline_decision,
}


if __name__ == "__main__":
    sys.exit(main())
