"""Find extractable blocks of detail in higher-level workflows"""

import ast
from typing import NamedTuple

from .common import (
    MIN_TRANSFORMS,
    RULES,
    body_nodes,
    complex_test,
    delegates,
    embedded_detail,
    is_nonbuiltin_named_call,
    is_transform_candidate,
)


_MIN_STATEMENTS = 3
_MIN_DELEGATIONS = 2
_MAX_INPUTS = 3


class _Step(NamedTuple):
    """Data dependencies and structural evidence for one statement"""

    statement: ast.stmt
    reads: set[str]
    writes: set[str]
    transforms: int
    delegates: bool
    detailed: bool
    statement_count: int


@RULES(name="CMP003")
def _mixed_abstraction(function, body):
    """Look for a connected run of detail inside a larger workflow"""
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
    """Count calls in context managers, not inside loops or branches"""
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return any(_workflow_step(child) for child in stmt.body)
    return delegates(stmt)


def _analyze_step(statement):
    """Keep comprehension targets out of the surrounding scope"""
    nodes = [node for node, _ in body_nodes([statement])]
    bound = _comprehension_targets(nodes)
    names = [node for node in nodes if isinstance(node, ast.Name)]
    return _Step(
        statement,
        {node.id for node in names if isinstance(node.ctx, ast.Load)} - bound,
        {node.id for node in names if isinstance(node.ctx, ast.Store)} - bound,
        sum(is_transform_candidate(node) for node in nodes),
        _workflow_step(statement),
        any(embedded_detail(node) for node in nodes),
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
    """Stop at unrelated work, control flow or the next delegation"""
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
    """Recognize a check on a temporary that can reject the result"""
    reads = {
        node.id
        for node, _ in body_nodes([stmt.test])
        if isinstance(node, ast.Name)
    }
    if stmt.orelse or not reads & defined:
        return False
    nodes = [node for node, _ in body_nodes([stmt])]
    return any(isinstance(node, ast.Raise) for node in nodes) and not any(
        isinstance(node, ast.If) and complex_test(node.test) for node in nodes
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
    """Don't absorb a later call that consumes the prepared result"""
    if is_nonbuiltin_named_call(value) or isinstance(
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
        and sum(step.transforms for step in block) >= MIN_TRANSFORMS
        and (
            any(step.detailed for step in block)
            or isinstance(block[-1].statement, ast.If)
        )
    )


def _extraction_suggestion(block, following, local):
    """Describe a narrow interface rather than prescribing a rename"""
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
    """Count local reads as inputs only before their first write"""
    inputs = set()
    defined = set()
    for step in block:
        inputs.update((step.reads & local) - defined)
        defined.update(step.writes)
    return inputs, defined


def _used_after(defined, following):
    """Stop tracking a value when an assignment replaces it"""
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
    """Allow several names only when used together in one argument"""
    if len(live) == 1:
        return f"returning {next(iter(live))}"
    grouped = _find_grouped_argument(live, following)
    if grouped is not None:
        return f"returning {ast.unparse(grouped)}"
    return None


def _find_grouped_argument(live, following):
    """Find a grouped argument that matches the live variables"""
    nodes = [
        node for step in following for node, _ in body_nodes([step.statement])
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
