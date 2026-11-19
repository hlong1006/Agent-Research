import os
import time

import pytest

from domain.tasks import Resources,RunSpec
from services.maintenance import backup,restore,cleanup_orphan_blobs
from services.process_lock import ProcessLock
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore,StoreError
from tests.test_hybrid_research import FixtureModel,engine,paper


def test_backup_restore_and_orphan_retention(tmp_path,monkeypatch):
    from config import config
    monkeypatch.setattr(config,"REPORTS_DIR",tmp_path/"reports");config.REPORTS_DIR.mkdir()
    store=SQLiteStore(tmp_path/"live/research.sqlite",FileBlobStore(tmp_path/"live/blobs"))
    state=engine(store).run({"selected_papers":[paper()]},"backup")
    backup(store,tmp_path/"backup")
    restored=restore(tmp_path/"backup",tmp_path/"restored")
    assert restored.binding("published:"+state["report_id"])["state"]["final_report"]==state["final_report"]
    orphan=store.blobs.put(b"unreferenced temporary source")
    path=store.blobs._path(orphan);old=time.time()-90000;os.utime(path,(old,old))
    assert cleanup_orphan_blobs(store)==[orphan] and path.exists()
    assert cleanup_orphan_blobs(store,dry_run=False)==[orphan] and not path.exists()
    with pytest.raises(ValueError):restore(tmp_path/"backup",tmp_path/"restored")


def test_maintenance_refuses_active_runs_and_process_lock_is_exclusive(tmp_path):
    store=SQLiteStore(tmp_path/"research.sqlite",FileBlobStore(tmp_path/"blobs"))
    store.create_run(RunSpec(budget=Resources()))
    with pytest.raises(StoreError):backup(store,tmp_path/"backup")
    with pytest.raises(StoreError):cleanup_orphan_blobs(store)
    with ProcessLock(tmp_path/"research.lock"):
        with pytest.raises(RuntimeError):
            with ProcessLock(tmp_path/"research.lock"):pass
    with ProcessLock(tmp_path/"research.lock"):pass
