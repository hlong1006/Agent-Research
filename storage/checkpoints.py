"""SQLite LangGraph checkpoint adapter for the pinned M2 compatibility versions.

Full checkpoint payloads are stored together (including channel values), unlike
InMemorySaver's blob optimization. Pending writes retain LangGraph's write indices.
"""
from __future__ import annotations

import asyncio

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple, WRITES_IDX_MAP, get_checkpoint_metadata


class SQLiteGraphSaver(BaseCheckpointSaver):
    def __init__(self, store, *, serde=None):
        super().__init__(serde=serde)
        self.store = store

    @staticmethod
    def _config(thread, ns, checkpoint_id):
        return {"configurable":{"thread_id":thread,"checkpoint_ns":ns,"checkpoint_id":checkpoint_id}}

    def put(self, config, checkpoint, metadata, new_versions):
        cfg = config["configurable"]
        thread, ns = str(cfg["thread_id"]), cfg.get("checkpoint_ns", "")
        ct, cb = self.serde.dumps_typed(checkpoint)
        mt, mb = self.serde.dumps_typed(get_checkpoint_metadata(config,metadata))
        with self.store.transaction() as db:
            db.execute("""INSERT INTO graph_checkpoints VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(thread_id,ns,id) DO UPDATE SET checkpoint=excluded.checkpoint,
                checkpoint_type=excluded.checkpoint_type,metadata=excluded.metadata,
                metadata_type=excluded.metadata_type""",
                       (thread,ns,checkpoint["id"],cfg.get("checkpoint_id"),cb,ct,mb,mt))
        return self._config(thread,ns,checkpoint["id"])

    def get_tuple(self, config):
        cfg = config["configurable"]
        thread, ns = str(cfg["thread_id"]), cfg.get("checkpoint_ns", "")
        with self.store.transaction() as db:
            if cfg.get("checkpoint_id"):
                row = db.execute("SELECT * FROM graph_checkpoints WHERE thread_id=? AND ns=? AND id=?",
                                 (thread,ns,cfg["checkpoint_id"])).fetchone()
            else:
                row = db.execute("SELECT * FROM graph_checkpoints WHERE thread_id=? AND ns=? ORDER BY id DESC LIMIT 1",
                                 (thread,ns)).fetchone()
            if row is None:
                return None
            writes = [(w["task_id"],w["channel"],self.serde.loads_typed((w["value_type"],w["value"]))) for w in db.execute(
                "SELECT * FROM graph_writes WHERE thread_id=? AND ns=? AND checkpoint_id=? ORDER BY task_path,task_id,idx",
                (thread,ns,row["id"]))]
            return CheckpointTuple(config=self._config(thread,ns,row["id"]),
                checkpoint=self.serde.loads_typed((row["checkpoint_type"],row["checkpoint"])),
                metadata=self.serde.loads_typed((row["metadata_type"],row["metadata"])),
                parent_config=self._config(thread,ns,row["parent_id"]) if row["parent_id"] else None,
                pending_writes=writes)

    def list(self, config, *, filter=None, before=None, limit=None):
        with self.store.transaction() as db:
            rows = db.execute("SELECT thread_id,ns,id FROM graph_checkpoints ORDER BY id DESC").fetchall()
        count = 0
        for row in rows:
            if config:
                cfg = config["configurable"]
                if row["thread_id"] != str(cfg["thread_id"]) or ("checkpoint_ns" in cfg and row["ns"] != cfg["checkpoint_ns"]):
                    continue
                if cfg.get("checkpoint_id") and row["id"] != cfg["checkpoint_id"]:
                    continue
            if before and row["id"] >= before["configurable"]["checkpoint_id"]:
                continue
            item = self.get_tuple(self._config(row["thread_id"],row["ns"],row["id"]))
            if filter and any(item.metadata.get(k) != v for k,v in filter.items()):
                continue
            if limit is not None and count >= limit:
                break
            count += 1
            yield item

    def put_writes(self, config, writes, task_id, task_path=""):
        cfg = config["configurable"]
        with self.store.transaction() as db:
            for index,(channel,value) in enumerate(writes):
                index = WRITES_IDX_MAP.get(channel,index)
                typ, payload = self.serde.dumps_typed(value)
                sql = "INSERT INTO graph_writes VALUES(?,?,?,?,?,?,?,?,?)"
                if index >= 0:
                    sql = sql.replace("INSERT", "INSERT OR IGNORE",1)
                else:
                    sql += " ON CONFLICT(thread_id,ns,checkpoint_id,task_id,idx) DO UPDATE SET channel=excluded.channel,value=excluded.value,value_type=excluded.value_type,task_path=excluded.task_path"
                db.execute(sql,(str(cfg["thread_id"]),cfg.get("checkpoint_ns",""),cfg["checkpoint_id"],
                                task_id,index,channel,payload,typ,task_path))

    def delete_thread(self, thread_id):
        with self.store.transaction() as db:
            db.execute("DELETE FROM graph_writes WHERE thread_id=?",(str(thread_id),))
            db.execute("DELETE FROM graph_checkpoints WHERE thread_id=?",(str(thread_id),))

    async def aget_tuple(self, config):
        return await asyncio.to_thread(self.get_tuple,config)

    async def alist(self, config, *, filter=None, before=None, limit=None):
        items = await asyncio.to_thread(lambda:list(self.list(config,filter=filter,before=before,limit=limit)))
        for item in items:
            yield item

    async def aput(self, config, checkpoint, metadata, new_versions):
        return await asyncio.to_thread(self.put,config,checkpoint,metadata,new_versions)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        await asyncio.to_thread(self.put_writes,config,writes,task_id,task_path)

    async def adelete_thread(self, thread_id):
        await asyncio.to_thread(self.delete_thread,thread_id)
