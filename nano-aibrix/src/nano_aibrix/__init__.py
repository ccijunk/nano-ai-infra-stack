"""nano-aibrix: gateway / routing / autoscaler for the nano AI infra stack.

Core decision modules are stdlib-only (C5 LV1-a); the fastapi/httpx serving
layer lives in gateway.py (phase 2, C5 LV1-b).
"""

from . import autoscaler, metrics, mock_engine, router

__all__ = ["autoscaler", "metrics", "mock_engine", "router"]
