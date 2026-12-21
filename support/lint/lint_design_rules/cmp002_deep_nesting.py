"""Flag deeply nested control flow"""

from .common import RULES


_MAX_DEPTH = 3


@RULES(name="CMP002")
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
