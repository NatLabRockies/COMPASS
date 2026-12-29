"""Flag decisions that embed multiple transformations"""

import ast

from .common import RULES, complex_test, delegates


@RULES(name="CMP004")
def _inline_decision(_function, body):
    """Find a decision with embedded computations and separate calls"""
    if not any(delegates(node) for node, _ in body):
        return None
    for node, _ in body:
        if not isinstance(node, ast.If) or not complex_test(node.test):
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
