"""Flag instance state forwarded to methods on the same object"""

import ast
from collections import defaultdict

from .common import CLASS_RULES, COMPREHENSIONS, FUNCTIONS


_CLOSURES = (*FUNCTIONS, ast.Lambda)
_PROPERTY_DECORATORS = {
    "property",
    "cached_property",
    "getter",
    "setter",
    "deleter",
}


@CLASS_RULES(name="CMP010")
def _redundant_parameters(cls):
    """Find parameters consistently supplied from the same instance"""
    callers, methods, callbacks = _class_members(cls)
    for name, sites in _method_calls(callers, methods).items():
        method = methods[name]
        for parameter, attribute in _forwarded_parameters(method, sites):
            if attribute in callbacks:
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


def _class_members(cls):
    """Separate instance callers, eligible callees and callback names"""
    callers = []
    methods = {}
    callbacks = set()
    for node in cls.body:
        if not isinstance(node, FUNCTIONS):
            continue
        decorators = _decorator_names(node)
        is_property = bool(decorators & _PROPERTY_DECORATORS)
        if not is_property:
            callbacks.add(node.name)
        if not _is_instance_method(node, decorators):
            continue
        callers.append(node)
        if not is_property:
            methods[node.name] = node
    return callers, methods, callbacks


def _decorator_names(node):
    """Recognize both bare and qualified decorator names"""
    return {
        decorator.id if isinstance(decorator, ast.Name) else decorator.attr
        for decorator in node.decorator_list
        if isinstance(decorator, (ast.Name, ast.Attribute))
    }


def _is_instance_method(node, decorators):
    """Recognize methods whose first parameter receives the instance"""
    if decorators & {"staticmethod", "classmethod"}:
        return False
    positional = node.args.posonlyargs + node.args.args
    return bool(positional) and positional[0].arg == "self"


def _method_calls(callers, methods):
    """Group direct self calls by the method they invoke"""
    calls = defaultdict(list)
    for caller in callers:
        for node in _calls_in_scope(caller.body):
            name = _self_attribute(node.func)
            if name in methods:
                calls[name].append(node)
    return calls


def _calls_in_scope(nodes):
    """Follow calls into closure bodies that capture the same self"""
    for node in _scope_nodes(nodes):
        if isinstance(node, ast.Call):
            yield node
        elif isinstance(node, _CLOSURES) and not _binds_self(node):
            yield from _calls_in_scope(_closure_body(node))


def _scope_nodes(nodes):
    """Visit closure headers and expressions sharing the outer self"""
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            continue
        yield node
        yield from _scope_nodes(_scope_children(node))


def _scope_children(node):
    """Select child expressions evaluated with the enclosing self"""
    children = ast.iter_child_nodes(node)
    if isinstance(node, _CLOSURES):
        body = set(_closure_body(node))
        return (child for child in children if child not in body)
    if isinstance(node, COMPREHENSIONS) and _comprehension_binds_self(node):
        return [node.generators[0].iter]
    return children


def _comprehension_binds_self(node):
    """Check all generator targets, including unpacked names"""
    return any(
        _assigns_self(target)
        for generator in node.generators
        for target in ast.walk(generator.target)
    )


def _closure_body(closure):
    """Represent a lambda expression or function suite as nodes"""
    return [closure.body] if isinstance(closure, ast.Lambda) else closure.body


def _assigns_self(node):
    """Identify a binding of self rather than an attribute write"""
    return (
        isinstance(node, ast.Name)
        and node.id == "self"
        and isinstance(node.ctx, ast.Store)
    )


def _binds_self(closure):
    """Check for a self parameter or local assignment in this scope"""
    if any(
        isinstance(arg, ast.arg) and arg.arg == "self"
        for arg in ast.iter_child_nodes(closure.args)
    ):
        return True
    body = _closure_body(closure)
    return any(_assigns_self(node) for node in _scope_nodes(body))


def _forwarded_parameters(method, sites):
    """Compare each explicit parameter across all visible call sites"""
    positional = (method.args.posonlyargs + method.args.args)[1:]
    keywords = {arg.arg for arg in method.args.args + method.args.kwonlyargs}
    bindings = [
        _arguments_by_name(call, positional, keywords) for call in sites
    ]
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


def _arguments_by_name(call, positional, keywords):
    """Bind explicit arguments up to positional unpacking"""
    bindings = {kw.arg: kw.value for kw in call.keywords if kw.arg in keywords}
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
