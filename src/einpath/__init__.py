"""einpath: Fast C99 and pure-Python tensor contraction path optimizer.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from einpath.cotengra_bridge import cotengra_reconfigure, to_cotengra_tree
from einpath.optimizer import Optimizer, SearchStats, find_path

__version__ = "0.2.0"

__all__ = [
    "Optimizer",
    "SearchStats",
    "__version__",
    "cotengra_reconfigure",
    "find_path",
    "to_cotengra_tree",
]
