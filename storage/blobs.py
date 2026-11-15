from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from domain.base import digest


class FileBlobStore:
    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, ref: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{64}", ref):
            raise ValueError("Invalid blob digest")
        return self.root / ref[:2] / ref

    def put(self, data: bytes) -> str:
        ref = digest(data)
        target = self._path(ref)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".write-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            # Publish once without replacing a file another reader has open.
            # Hard-link creation is atomic on the same volume (including NTFS).
            try:
                os.link(tmp, target)
            except FileExistsError:
                if self.get(ref) != data:
                    raise ValueError("Existing blob content mismatch")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return ref

    def get(self, blob_ref: str) -> bytes:
        data = self._path(blob_ref).read_bytes()
        if digest(data) != blob_ref:
            raise ValueError("Corrupt content-addressed blob")
        return data
