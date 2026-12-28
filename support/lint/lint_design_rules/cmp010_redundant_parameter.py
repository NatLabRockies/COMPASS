"""Flag instance state forwarded to methods on the same object"""

import ast
from collections import defaultdict

from .common import CLASS_RULES, FUNCTIONS, body_nodes


@CLASS_RULES(name="CMP010")
def _redundant_parameters(cls):
    """Find parameters consistently supplied from the same instance"""
    methods = {
        node.name: node for node in cls.body if _is_instance_method(node)
    }
    for name, sites in _method_calls(methods).items():
        method = methods[name]
        for parameter, attribute in _forwarded_parameters(method, sites):
            if attribute in methods:
                continue
            yield (
                name,
                parameter,
                f"receives self.{attribute} through '{parameter.arg}'.",
                (
                    f"Read self.{attribute} in the method and remove the "
                    "parameter, preserving any conditions on the value."
                ),
            )


def _is_instance_method(node):
    """Recognize ordinary methods whose first parameter is self"""
    if not isinstance(node, FUNCTIONS):
        return False
    positional = node.args.posonlyargs + node.args.args
    if not positional or positional[0].arg != "self":
        return False
    return not any(
        isinstance(decorator, ast.Name)
        and decorator.id in {"staticmethod", "classmethod"}
        for decorator in node.decorator_list
    )


def _method_calls(methods):
    """Group direct self calls by the method they invoke"""
    calls = defaultdict(list)
    for caller in methods.values():
        for node, _ in body_nodes(caller.body):
            if not isinstance(node, ast.Call):
                continue
            name = _self_attribute(node.func)
            if name in methods:
                calls[name].append(node)
    return calls


def _forwarded_parameters(method, sites):
    """Compare each explicit parameter across all visible call sites"""
    positional = (method.args.posonlyargs + method.args.args)[1:]
    bindings = [_arguments_by_name(call, positional) for call in sites]
    for parameter in positional + method.args.kwonlyargs:
        first = bindings[0].get(parameter.arg)
        attribute = _forwarded_attribute(first, parameter.arg)
        if not attribute:
            continue
        expression = ast.dump(first)
        always_forwarded = all(
            parameter.arg in binding
            and ast.dump(binding[parameter.arg]) == expression
            for binding in bindings[1:]
        )
        if always_forwarded:
            yield parameter, attribute


def _forwarded_attribute(value, name):
    """Recognize direct state or a same-named flag with a guard"""
    if isinstance(value, ast.BoolOp) and any(
        _self_attribute(operand) == name for operand in value.values
    ):
        return name
    return _self_attribute(value)


def _arguments_by_name(call, positional):
    """Bind explicit arguments up to positional unpacking"""
    bindings = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    for parameter, value in zip(positional, call.args, strict=False):
        if isinstance(value, ast.Starred):
            break
        bindings[parameter.arg] = value
    return bindings


def _self_attribute(node):
    """Return the attribute name for a direct self reference"""
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return node.attr
    return None
