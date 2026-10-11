"""L2: shared-filesystem connector, C6 layout (aibrix l2/connectors/shfs isomorph).

Path scheme: <root>/<model_id>/<hash:016x>.bin, atomic via tmp+os.replace.
Corrupt/missing files are cache misses (C6 §4), never exceptions.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from . import format


class FileSystemL2:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def _block_path(self, model_id: str, h: int, suffix: str = ".bin") -> Path:
        return self._root / model_id / f"{h:016x}{suffix}"

    def put(self, model_id: str, h: int, arr: np.ndarray) -> None:
        dest = self._block_path(model_id, h)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # unique tmp name: two writers racing the same hash on the shared FS
        # must never share a tmp file — a deterministic <hash>.bin.tmp lets
        # them interleave bytes and publish a corrupt block (issue #4).
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f"{h:016x}.", suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(format.encode(arr))
        # os.replace is atomic on the same filesystem — readers never see a
        # partial .bin even if this process dies between the two calls (C6 §4).
        os.replace(tmp, dest)

    def get(self, model_id: str, h: int) -> np.ndarray | None:
        path = self._block_path(model_id, h)
        try:
            return format.decode(path.read_bytes())
        except (OSError, format.FormatError):
            return None

    def exists(self, model_id: str, h: int) -> bool:
        return self._block_path(model_id, h).is_file()
