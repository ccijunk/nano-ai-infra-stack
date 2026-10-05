"""nano-aibrix: platform line (T5).

The Go module at the component root is the delivery (gateway decision core +
HTTP orchestration, V1–V9); the Python side retains ONLY the mock engine —
the C2-conformant stub engine (PLAN T5: the platform line develops against
engines that do not exist yet). stdlib-only by design.
"""

from . import mock_engine

__all__ = ["mock_engine"]
