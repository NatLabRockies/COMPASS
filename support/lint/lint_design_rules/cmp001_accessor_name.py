"""Flag get/set prefixes on ordinary functions"""

from .common import RULES


@RULES(name="CMP001")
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
