"""Durable legacy-compatible API projection; SQLite snapshots include their event cursor."""
from __future__ import annotations

from datetime import datetime

import api


class DurableRunRegistry(api.RunRegistry):
    def __init__(self,store,*,persist_dir,max_active=1):
        super().__init__(persist_dir=persist_dir)
        self.store,self.max_active=store,max_active

    def _save(self,run_id):
        with self.lock:
            r=self.runs.get(run_id)
            if r is None:return
            payload={"run_id":r.run_id,"input":r.input.model_dump(mode="json",by_alias=True),
                "provider":r.provider,"model":r.model,"state":api._jsonable(r.state),"thread_id":r.thread_id,
                "conversation_context":r.conversation_context,"status":r.status,"current_node":r.current_node,
                "error":r.error,"trace_events":[e.model_dump(mode="json",by_alias=True) for e in r.trace_events],
                "started_at":r.started_at.isoformat(),"updated_at":r.updated_at.isoformat(),
                "finished_at":r.finished_at.isoformat() if r.finished_at else None,
                "assistant_answer":r.assistant_answer,"assistant_message_added":r.assistant_message_added}
            thread=self.threads.get(r.thread_id)
            if thread:
                payload["thread_snapshot"]={"thread_id":thread.thread_id,"title":thread.title,
                    "created_at":thread.created_at.isoformat(),"updated_at":thread.updated_at.isoformat(),
                    "run_ids":list(thread.run_ids),"messages":[m.model_dump(mode="json",by_alias=True) for m in thread.messages],
                    "artifacts":[a.model_dump(mode="json",by_alias=True) for a in thread.artifacts]}
            self.store.bind("api-run:"+run_id,payload)

    def create(self,*args,**kwargs):
        # Base class gate becomes configurable only for this durable registry.
        record=super().create(*args,**kwargs)
        self.store.bind("api-input:"+record.run_id,api._jsonable(record.state))
        self._save(record.run_id)
        return record

    def set_state(self,run_id,*args,**kwargs):
        with self.lock:
            super().set_state(run_id,*args,**kwargs);self._save(run_id)

    def set_assistant_answer(self,run_id,*args,**kwargs):
        with self.lock:
            super().set_assistant_answer(run_id,*args,**kwargs);self._save(run_id)

    def set_terminal(self,run_id,*args,**kwargs):
        with self.lock:
            super().set_terminal(run_id,*args,**kwargs);self._save(run_id)

    def append_event(self,run_id,*args,**kwargs):
        with self.lock:
            event=super().append_event(run_id,*args,**kwargs);self._save(run_id);return event

    def add_user_message(self,thread_id,**kwargs):
        with self.lock:
            result=super().add_user_message(thread_id,**kwargs)
            self._persist_thread_unlocked(self.threads[thread_id])
            self._save(kwargs["run_id"])
            return result

    def load_threads(self):
        count=super().load_threads()
        with self.lock:
            for payload in self.store.bindings("api-run:").values():
                data=dict(payload)
                thread_data=data.pop("thread_snapshot",None)
                if thread_data:
                    for name in ("created_at","updated_at"):thread_data[name]=datetime.fromisoformat(thread_data[name])
                    thread_data["messages"]=[api.ThreadMessage.model_validate(m) for m in thread_data["messages"]]
                    thread_data["artifacts"]=[api.ArtifactDTO.model_validate(m) for m in thread_data["artifacts"]]
                    existing=self.threads.get(thread_data["thread_id"])
                    if existing is None or existing.updated_at<=thread_data["updated_at"]:
                        self.threads[thread_data["thread_id"]]=api._ThreadRecord(**thread_data)
                data["input"]=api.RunInput.model_validate(data["input"])
                data["trace_events"]=[api.TraceEvent.model_validate(e) for e in data["trace_events"]]
                for name in ("started_at","updated_at","finished_at"):
                    if data.get(name):data[name]=datetime.fromisoformat(data[name])
                record=api._RunRecord(**data)
                self.runs[record.run_id]=record
                thread=self.threads.get(record.thread_id)
                if thread and record.run_id not in thread.run_ids:thread.run_ids.append(record.run_id)
        return count

    def _snapshot_unlocked(self,record):
        snapshot=super()._snapshot_unlocked(record)
        snapshot.execution=execution_view(self.store,record.run_id)
        snapshot.schema_version=2
        return snapshot


def execution_view(store,run_id):
    from storage.sqlite import StoreError
    try:
        budget=store.budget(run_id)
        rows=store.tasks(run_id)
        with store.transaction() as db:
            attempts={}
            all_attempts=list(db.execute("SELECT a.task_id,a.mode,a.usage,a.decision FROM attempts a JOIN tasks t ON t.id=a.task_id WHERE t.run_id=? ORDER BY a.number",(run_id,)))
            for row in all_attempts:
                attempts[row["task_id"]]=dict(row)
        manager_ids={r["id"] for r in rows if store.get_task(r["id"]).role=="manager"}
        manager_attempts=[r for r in all_attempts if r["task_id"] in manager_ids]
        import json
        reasons={"plan":"topic_without_supplied_papers","manager":"coverage_gap","fixed":"fixed_ablation"}
        context=store.binding("context-decision:"+run_id)
        return {"domainStatus":store.run_status(run_id),"tasks":[{
            "taskId":r["id"],"role":store.get_task(r["id"]).role,"kind":store.get_task(r["id"]).task_kind,
            "status":r["status"],"mode":attempts.get(r["id"],{}).get("mode","reuse" if r["result"] else None)
        } for r in rows],"budget":{k:v.model_dump() for k,v in budget.items()},
            "managerInvocations":sum(json.loads(r["usage"] or "{}").get("llm_calls",0) for r in manager_attempts),
            "managerReasons":sorted({reasons.get(store.get_task(r["task_id"]).task_kind,"specialist_trigger") for r in manager_attempts}),
            "contextMode":("report_followup" if context["reuse"] else "new_research") if context else None}
    except StoreError:return {"domainStatus":"pending","tasks":[]}
