"""Share the registry and AST helpers across static rules"""

import ast
import builtins

from autoregistry import Registry


RULES = Registry(case_sensitive=True)
CLASS_RULES = Registry(case_sensitive=True)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (*FUNCTIONS, ast.ClassDef, ast.Lambda)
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
MIN_TRANSFORMS = 3
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_TRANSFORMS = (ast.BinOp, ast.Subscript, ast.JoinedStr, *_COMPREHENSIONS)


def body_nodes(nodes, depth=0):
    """Yield nodes within the function body"""
    for node in nodes:
        if isinstance(node, _SCOPES):
            continue
        level = depth + isinstance(node, _BLOCKS)
        yield node, level
        for child in ast.iter_child_nodes(node):
            child_depth = depth if _is_elif(node, child) else level
            yield from body_nodes([child], child_depth)


def _is_elif(parent, child):
    """Check for elif statement"""
    return (
        isinstance(parent, ast.If)
        and isinstance(child, ast.If)
        and child.col_offset == parent.col_offset
    )


def delegates(node):
    """Recognize calls that are complete steps, not subexpressions"""
    if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)):
        return False
    value = node.value
    if isinstance(value, ast.Await):
        value = value.value
    return isinstance(value, ast.Call) and (
        is_nonbuiltin_named_call(value)
        or (
            isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
        )
    )


def is_nonbuiltin_named_call(node):
    """Check the callee name without resolving shadowed builtins"""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id not in vars(builtins)
    )


def is_transform_candidate(node):
    """Recognize possible transforms, including all attribute calls"""
    return isinstance(node, _TRANSFORMS) or (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    )


def embedded_detail(node):
    """Check if the node contains embedded detail"""
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        return isinstance(node.value, ast.Call)
    if isinstance(node, ast.Call):
        return any(isinstance(arg, ast.Call) for arg in node.args)
    return isinstance(node, (ast.BinOp, ast.JoinedStr, *_COMPREHENSIONS))


def complex_test(test):
    """Determine if the test expression is complex"""
    nodes = [node for node, _ in body_nodes([test])]
    return (
        any(isinstance(node, (ast.BoolOp, ast.Compare)) for node in nodes)
        and sum(
            is_transform_candidate(node) or is_nonbuiltin_named_call(node)
            for node in nodes
        )
        >= MIN_TRANSFORMS
        and any(embedded_detail(node) for node in nodes)
    )
