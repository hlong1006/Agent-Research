"""Offline M1/M2 smoke demo. No providers, credentials or network requests.

Run from the repository root: python -m bench.runtime_demo --out tmp/runtime-demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from domain.tasks import Mode, Resources, RunSpec, TaskFacts, TaskSpec
from domain.tools import ToolResult
from runtime.executors import Handler, HandlerRegistry, ModelResponse
from runtime.scheduler import Scheduler
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore


class DemoOutput(BaseModel):
    message: str


class FakeGateway:
    def generate(self, request, *, limit):
        state = request.get("state")
        if state is None:
            output = {"message":"Fake structured extraction, not scientific analysis"}
        elif not state["observations"]:
            output = {"action":"tool","tool":"read_fixture","arguments":{}}
        else:
            output = {"action":"finish","output":{"message":"Read fixture through bounded agent loop"}}
        return ModelResponse(output,Resources(tokens=20,llm_calls=1))


def run_demo(out: Path):
    store = SQLiteStore(out/"runtime.sqlite",FileBlobStore(out/"blobs"))
    run = RunSpec(budget=Resources(tokens=500,llm_calls=5,tool_calls=5))
    store.create_run(run)
    source = store.add_source(b"Offline source fixture",paper_id="demo-paper",source_type="abstract")
    registry = HandlerRegistry()
    registry.register(Handler(kind="demo",modes=frozenset(Mode),output_schema=DemoOutput,
                              code=lambda task,ctx:{"message":"Code path: no LLM call"},
                              allowed_tools=frozenset({"read_fixture"})))
    parent = None
    for facts in (TaskFacts(deterministic=True),TaskFacts(),TaskFacts(input_sufficient=False,actionable_gap=True)):
        task = TaskSpec(run_id=run.run_id,role="analyst",task_kind="demo",objective="Exercise offline runtime",
                        facts=facts,input_refs=(source.ref,),dependency_ids=(parent,) if parent else (),
                        allowed_capabilities=("read_fixture",),attempt_budget=Resources(tokens=100,llm_calls=2,tool_calls=1))
        store.add_task(task)
        parent = task.task_id
    scheduler = Scheduler(store,registry,model=FakeGateway(),tools={
        "read_fixture":lambda:ToolResult(tool="read_fixture",status="ok",data="Fixture table context")})
    scheduler.tick(run.run_id)
    return {"run_id":run.run_id,"database":str(store.path),
            "tasks":[{"id":row["id"],"status":row["status"]} for row in store.tasks(run.run_id)],
            "decisions":[event.data for event in store.events(run.run_id) if event.type=="policy.selected"],
            "budget":{k:v.model_dump() for k,v in store.budget(run.run_id).items()},
            "note":"M2 task demo only; no report publication or live research agents"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("tmp/runtime-demo"))
    args = parser.parse_args()
    print(json.dumps(run_demo(args.out),indent=2,ensure_ascii=True))


if __name__ == "__main__":
    main()
