"""Load the static function design checks in rule order"""

from . import (
    cmp001_accessor_name,
    cmp002_deep_nesting,
    cmp003_mixed_abstraction,
    cmp004_inline_decision,
    cmp010_redundant_parameter,
)
from .common import CLASS_RULES, FUNCTIONS, RULES, body_nodes
