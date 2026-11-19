"""Offline local maintenance: quiescent backup/restore and orphan blob cleanup."""
from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path

from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore,StoreError


def backup(store:SQLiteStore,destination:Path,*,threads_dir:Path|None=None):
    destination=destination.resolve()
    if destination.exists():raise ValueError("Backup destination must be new")
    with store.transaction() as db:
        if db.execute("SELECT COUNT(*) FROM runs WHERE status='running'").fetchone()[0]:
            raise StoreError("Stop or finish active runs before offline maintenance")
    destination.mkdir(parents=True)
    with sqlite3.connect(store.path) as source,sqlite3.connect(destination/"research.sqlite") as target:
        source.backup(target)
    shutil.copytree(store.blobs.root,destination/"blobs",ignore=shutil.ignore_patterns(".write-*"))
    if threads_dir and threads_dir.exists():shutil.copytree(threads_dir,destination/"threads")
    manifest={"schema":3,"created_at":time.time(),"sqlite":"research.sqlite","blob_directory":"blobs"}
    (destination/"backup.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


def restore(source:Path,destination:Path):
    if destination.exists():raise ValueError("Restore destination must be new")
    manifest=json.loads((source/"backup.json").read_text(encoding="utf-8"))
    if manifest.get("schema")!=3:raise ValueError("Unsupported backup schema")
    shutil.copytree(source,destination)
    store=SQLiteStore(destination/"research.sqlite",FileBlobStore(destination/"blobs"))
    with store.transaction() as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0]!="ok":raise StoreError("Backup database is corrupt")
        refs=[json.loads(r[0])["blob_ref"] for r in db.execute("SELECT payload FROM objects WHERE kind='source'")]
    for ref in refs:store.blobs.get(ref)
    return store


def cleanup_orphan_blobs(store:SQLiteStore,*,older_than_seconds=86400,dry_run=True):
    if older_than_seconds<3600:raise ValueError("Orphan grace period must be at least one hour")
    with store.transaction() as db:
        if db.execute("SELECT COUNT(*) FROM runs WHERE status='running'").fetchone()[0]:raise StoreError("Maintenance requires no active runs")
        referenced={json.loads(r[0])["blob_ref"] for r in db.execute("SELECT payload FROM objects WHERE kind='source'")}
    cutoff=time.time()-older_than_seconds;orphans=[]
    root=store.blobs.root.resolve()
    for file in root.glob("*/*"):
        if file.name in referenced or not file.is_file() or file.stat().st_mtime>=cutoff:continue
        resolved=file.resolve()
        if root not in resolved.parents:raise ValueError("Blob path escapes store")
        orphans.append(file.name)
        if not dry_run:file.unlink()
    return orphans
