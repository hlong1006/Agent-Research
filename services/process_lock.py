from pathlib import Path


class ProcessLock:
    """OS-released singleton lock for local v1; not a distributed worker protocol."""
    def __init__(self,path):self.path=Path(path);self.stream=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open("a+b");self.stream.seek(0)
        if self.path.stat().st_size==0:self.stream.write(b"0");self.stream.flush()
        self.stream.seek(0)
        try:
            import os
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError("Hybrid local runtime already has an active process; use one server worker") from None
        return self
    def __exit__(self,*args):
        if self.stream:self.stream.close()
