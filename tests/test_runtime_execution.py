from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from pydantic import BaseModel

from domain.artifacts import Artifact
from domain.tasks import Mode, Resources, RunSpec, TaskFacts, TaskResult, TaskSpec
from domain.tools import ToolResult
from runtime.executors import Handler, HandlerRegistry, ModelResponse
from runtime.policy import decide
from runtime.scheduler import Scheduler
from runtime.templates import direct_paper, followup
from storage.blobs import FileBlobStore
from storage.sqlite import BudgetExceeded, LeaseLost, SQLiteStore, StoreError


class Answer(BaseModel):
    value: int


class FakeModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, request, *, limit):
        self.calls.append((request,limit))
        output = next(self.outputs)
        if isinstance(output,Exception):
            raise output
        return ModelResponse(output,Resources(tokens=10,llm_calls=1))


@pytest.fixture
def env(tmp_path):
    now = [1000.0]
    store = SQLiteStore(tmp_path/"runtime.sqlite",FileBlobStore(tmp_path/"blobs"),clock=lambda:now[0])
    run = RunSpec(budget=Resources(tokens=1000,llm_calls=20,tool_calls=20))
    store.create_run(run)
    return store,run,now


def register(kind="work", modes=(Mode.CODE,Mode.SINGLE_LLM,Mode.AGENT_LOOP), code=None, allowed_tools=()):
    registry = HandlerRegistry()
    registry.register(Handler(kind=kind,modes=frozenset(modes),output_schema=Answer,
                              code=code or (lambda task,ctx:{"value":42}),allowed_tools=frozenset(allowed_tools)))
    return registry


def task_for(run, **kwargs):
    defaults = dict(run_id=run.run_id,role="analyst",task_kind="work",objective="Extract",
                    attempt_budget=Resources(tokens=100,llm_calls=3,tool_calls=3))
    defaults.update(kwargs)
    return TaskSpec(**defaults)


def test_code_executor_never_calls_model_and_reopen_preserves_result(env):
    store,run,_ = env
    task = task_for(run,facts=TaskFacts(deterministic=True))
    store.add_task(task)
    model = FakeModel([])
    result = Scheduler(store,register(),model=model).run_task(task.task_id)
    assert result.status == "completed" and result.usage == Resources()
    assert model.calls == []
    reopened = SQLiteStore(store.path,store.blobs,clock=store.clock)
    assert reopened.result(task.task_id) == result
    assert reopened.get_artifact(result.artifact_refs[0]).quality == "unverified"


def test_single_llm_one_call_no_tool_loop(env):
    store,run,_ = env
    task = task_for(run)
    store.add_task(task)
    model = FakeModel([{"value":7}])
    tools = {"read":lambda:pytest.fail("single_llm must not call tools")}
    result = Scheduler(store,register(allowed_tools=("read",)),model=model,tools=tools).run_task(task.task_id)
    assert result.status == "completed" and len(model.calls) == 1
    assert result.usage.llm_calls == 1 and result.usage.tool_calls == 0
    assert store.budget(run.run_id)["spent"].tokens == 10


def test_model_cannot_smuggle_tool_call_into_single_output(env):
    store,run,_ = env
    task = task_for(run)
    store.add_task(task)
    model = FakeModel([{"action":"tool","tool":"read"}])
    result = Scheduler(store,register(),model=model).run_task(task.task_id)
    assert result.status == "failed" and result.error_code == "INVALID_OUTPUT_SCHEMA"
    assert len(model.calls) == 1 and result.usage.tool_calls == 0


def test_agent_loop_calls_only_allowed_tool_and_saves_checkpoint(env):
    store,run,_ = env
    task = task_for(run,facts=TaskFacts(input_sufficient=False,actionable_gap=True),allowed_capabilities=("read",))
    store.add_task(task)
    model = FakeModel([{"action":"tool","tool":"read","arguments":{"page":3}},
                       {"action":"finish","output":{"value":9}}])
    calls = []
    tool = lambda page:(calls.append(page) or ToolResult(tool="read",status="ok",data="source"))
    result = Scheduler(store,register(allowed_tools=("read",)),model=model,tools={"read":tool}).run_task(task.task_id)
    assert result.status == "completed" and calls == [3]
    assert (result.usage.llm_calls,result.usage.tool_calls) == (2,1)
    assert store.latest_task_checkpoint(task.task_id)["steps"] == 2


def test_forbidden_tool_never_runs(env):
    store,run,_ = env
    task = task_for(run,facts=TaskFacts(input_sufficient=False,actionable_gap=True))
    store.add_task(task)
    model = FakeModel([{"action":"tool","tool":"shell"}])
    result = Scheduler(store,register(),model=model,tools={"shell":lambda:pytest.fail("forbidden")}).run_task(task.task_id)
    assert result.error_code == "PERMISSION_DENIED" and result.usage.tool_calls == 0


def test_no_progress_and_step_limit_stop_loop(env):
    store,run,_ = env
    task = task_for(run,facts=TaskFacts(input_sufficient=False,actionable_gap=True),allowed_capabilities=("read",))
    store.add_task(task)
    action = {"action":"tool","tool":"read"}
    model = FakeModel([action,action])
    result = Scheduler(store,register(allowed_tools=("read",)),model=model,
                       tools={"read":lambda:ToolResult(tool="read",status="not_found",data=[])}).run_task(task.task_id)
    assert result.error_code == "NO_PROGRESS" and result.usage.tool_calls == 1


def test_retry_has_separate_attempt_and_usage(env):
    store,run,_ = env
    task = task_for(run,max_attempts=2)
    store.add_task(task)
    model = FakeModel([{"invalid":1},{"value":4}])
    scheduler = Scheduler(store,register(),model=model)
    first = scheduler.run_task(task.task_id)
    assert first.status == "failed" and store.task_status(task.task_id) == "retry_wait"
    second = scheduler.run_task(task.task_id)
    assert second.status == "completed" and first.attempt_id != second.attempt_id
    assert store.budget(run.run_id)["spent"].llm_calls == 2
    assert store.budget(run.run_id)["spent"].tokens == 20
    assert store.attempt_count(task.task_id) == 2


def test_timeout_keeps_unknown_reservation_until_explicit_reconcile(env):
    store,run,_ = env
    task = task_for(run)
    store.add_task(task)
    result = Scheduler(store,register(),model=FakeModel([TimeoutError()])).run_task(task.task_id)
    assert result.usage_unknown and store.budget(run.run_id)["reserved"].tokens == 100
    assert store.budget(run.run_id)["spent"].llm_calls == 1
    store.reconcile_unknown(result.attempt_id,Resources(tokens=20,llm_calls=1))
    assert store.budget(run.run_id)["reserved"] == Resources()
    assert store.budget(run.run_id)["spent"] == Resources(tokens=20,llm_calls=1)


def test_dependency_scheduler_no_manager_calls(env):
    store,run,_ = env
    parent = task_for(run,facts=TaskFacts(deterministic=True))
    child = task_for(run,facts=TaskFacts(deterministic=True),dependency_ids=(parent.task_id,))
    store.add_task(parent); store.add_task(child)
    model = FakeModel([])
    scheduler = Scheduler(store,register(),model=model)
    assert scheduler.run_task(child.task_id).disposition == "defer"
    scheduler.tick(run.run_id)
    assert store.task_status(child.task_id) == "completed" and model.calls == []
    assert [e.seq for e in store.events(run.run_id)] == list(range(1,len(store.events(run.run_id))+1))


def test_failed_dependency_blocks_child_instead_of_wait_forever(env):
    store,run,_ = env
    parent = task_for(run,task_kind="missing")
    child = task_for(run,dependency_ids=(parent.task_id,))
    store.add_task(parent);store.add_task(child)
    Scheduler(store,register()).tick(run.run_id)
    assert store.task_status(parent.task_id) == "failed"
    assert store.task_status(child.task_id) == "blocked"


def test_atomic_budget_reservation_across_independent_connections(env):
    store,_,_ = env
    run = RunSpec(budget=Resources(tokens=100,llm_calls=1),provider_concurrency=5)
    store.create_run(run)
    tasks = [task_for(run,attempt_budget=Resources(tokens=100,llm_calls=1)) for _ in range(6)]
    for task in tasks: store.add_task(task)
    def reserve(task):
        connection = SQLiteStore(store.path,store.blobs,clock=store.clock)
        try:
            return connection.claim_attempt(task.task_id,decide(task,frozenset(Mode)))
        except BudgetExceeded:
            return None
    with ThreadPoolExecutor(max_workers=6) as pool:
        attempts = list(pool.map(reserve,tasks))
    assert sum(x is not None for x in attempts) == 1
    assert store.budget(run.run_id)["reserved"] == run.budget


def test_expired_lease_crash_recovery_fences_late_worker(env):
    store,run,now = env
    task = task_for(run,max_attempts=2)
    store.add_task(task)
    decision = decide(task,frozenset(Mode))
    attempt = store.claim_attempt(task.task_id,decision,lease_seconds=10)
    store.save_checkpoint(task.task_id,attempt,{"steps":1,"observations":[],"fingerprints":[]})
    now[0] += 11
    reopened = SQLiteStore(store.path,store.blobs,clock=store.clock)
    assert reopened.recover_expired() == 1 and reopened.recover_expired() == 0
    with pytest.raises(LeaseLost):
        reopened.commit_result(TaskResult(task_id=task.task_id,attempt_id=attempt,status="completed"))
    assert reopened.latest_task_checkpoint(task.task_id)["steps"] == 1
    assert reopened.budget(run.run_id)["reserved"] == task.attempt_budget
    reopened.reconcile_unknown(attempt,Resources(llm_calls=1,tokens=10))
    result = Scheduler(reopened,register(),model=FakeModel([{"value":1}])).run_task(task.task_id)
    assert result.status == "completed" and result.attempt_id != attempt


def test_idempotent_commit_survives_restart_no_second_call_or_event(env):
    store,run,_ = env
    task = task_for(run)
    store.add_task(task)
    model = FakeModel([{"value":1}])
    result = Scheduler(store,register(),model=model).run_task(task.task_id)
    count = len(store.events(run.run_id))
    reopened = SQLiteStore(store.path,store.blobs,clock=store.clock)
    assert reopened.commit_result(result) is False
    assert Scheduler(reopened,register(),model=model).run_task(task.task_id) is None
    assert len(model.calls) == 1 and len(reopened.events(run.run_id)) == count


def test_cancel_during_model_call_accounts_usage_without_publishing(env):
    store,run,_ = env
    task = task_for(run)
    store.add_task(task)
    class Cancels:
        def generate(self,request,*,limit):
            store.cancel_run(run.run_id)
            return ModelResponse({"value":1},Resources(tokens=12,llm_calls=1))
    result = Scheduler(store,register(),model=Cancels()).run_task(task.task_id)
    assert result.status == "cancelled" and not result.artifact_refs
    assert store.budget(run.run_id)["spent"].tokens == 12


def test_deadline_prevents_provider_dispatch(env):
    store,_,_ = env
    run = RunSpec(budget=Resources(tokens=100,llm_calls=1),deadline=datetime.fromtimestamp(999,timezone.utc))
    store.create_run(run)
    task = task_for(run)
    store.add_task(task)
    model = FakeModel([])
    decision = Scheduler(store,register(),model=model).run_task(task.task_id)
    assert decision.reason_codes == ("DEADLINE_EXCEEDED",) and model.calls == []


def test_reuse_cannot_skip_quality_or_objective_validation(env):
    store,run,_ = env
    task = task_for(run)
    artifact = Artifact(run_id=run.run_id,kind="work",quality="unverified",cache_key=task.cache_key)
    store.put_artifact(artifact)
    unverified = task.model_copy(update={"facts":TaskFacts(reuse_ref=artifact.ref)})
    assert not store.reuse_valid(unverified)
    accepted = artifact.model_copy(update={"artifact_id":"accepted","quality":"accepted"})
    store.put_artifact(accepted)
    reusable = task.model_copy(update={"facts":TaskFacts(reuse_ref=accepted.ref)})
    store.add_task(reusable)
    assert store.reuse_valid(reusable)
    assert not store.reuse_valid(reusable.model_copy(update={"objective":"Different question"}))
    model = FakeModel([])
    decision = Scheduler(store,register(),model=model).run_task(reusable.task_id)
    assert decision.disposition == "reuse" and model.calls == []


def test_repair_lineage_limit_cannot_be_reset_by_new_ids(env):
    store,run,_ = env
    original = task_for(run,claim_lineage_ids=("claim-a",),max_repairs=1)
    store.add_task(original)
    first = task_for(run,repair_of=original.task_id,claim_lineage_ids=("claim-a",),max_repairs=999)
    store.add_task(first)
    with pytest.raises(StoreError,match="lineage budget"):
        store.add_task(task_for(run,repair_of=first.task_id,claim_lineage_ids=("claim-a",),max_repairs=999))


def test_templates_skip_manager_and_discovery(env):
    store,run,_ = env
    source = store.add_source(b"paper",paper_id="p")
    tasks = direct_paper(run.run_id,source.ref)
    assert all(t.role not in {"manager","discovery"} for t in tasks)
    for task in tasks: store.add_task(task)
    assert [t.task_kind for t in followup(run.run_id,"artifact:a:v1")] == ["answer_followup"]


def test_unknown_acceptance_criterion_does_not_complete_task(env):
    store,run,_ = env
    task = task_for(run,acceptance_criteria=("SEMANTIC_REVIEW_REQUIRED",))
    store.add_task(task)
    result = Scheduler(store,register(),model=FakeModel([{"value":1}])).run_task(task.task_id)
    assert result.status == "failed" and result.error_code == "ACCEPTANCE_FAILED"


def test_provider_limit_is_shared_across_runs(env):
    original,_,_ = env
    store = SQLiteStore(original.path,original.blobs,clock=original.clock,provider_limits={"default":1})
    runs = [RunSpec(budget=Resources(tokens=500,llm_calls=5,tool_calls=5)) for _ in range(2)]
    tasks = []
    for run in runs:
        store.create_run(run)
        task = task_for(run)
        store.add_task(task)
        tasks.append(task)
    store.claim_attempt(tasks[0].task_id,decide(tasks[0],frozenset(Mode)))
    with pytest.raises(StoreError,match="Provider concurrency"):
        store.claim_attempt(tasks[1].task_id,decide(tasks[1],frozenset(Mode)))


def test_failed_commit_rolls_back_artifact_and_event_atomically(env):
    store,run,_ = env
    task = task_for(run)
    store.add_task(task)
    attempt = store.claim_attempt(task.task_id,decide(task,frozenset(Mode)))
    artifact = Artifact(run_id=run.run_id,producer_task_id=task.task_id,producer_attempt_id=attempt,kind="analysis")
    before = len(store.events(run.run_id))
    result = TaskResult(task_id=task.task_id,attempt_id=attempt,status="completed",artifact_refs=(artifact.ref,"missing-ref"))
    with pytest.raises(StoreError):
        store.commit_result(result,artifacts=(artifact,))
    with pytest.raises(StoreError):
        store.get_artifact(artifact.ref)
    assert store.task_status(task.task_id)=="running" and len(store.events(run.run_id))==before


def test_resume_loop_uses_checkpoint_without_repeating_completed_tool(env):
    store,run,now = env
    task = task_for(run,max_attempts=2,facts=TaskFacts(input_sufficient=False,actionable_gap=True),allowed_capabilities=("read",))
    store.add_task(task)
    old_attempt = store.claim_attempt(task.task_id,decide(task,frozenset(Mode)),lease_seconds=1)
    store.save_checkpoint(task.task_id,old_attempt,{"steps":1,"fingerprints":["old-action"],
                          "observations":[{"tool":"read","status":"ok","data":"already read"}]})
    now[0]+=2
    store.recover_expired()
    store.reconcile_unknown(old_attempt,Resources(llm_calls=1,tool_calls=1,tokens=10))
    model = FakeModel([{"action":"finish","output":{"value":5}}])
    result = Scheduler(store,register(allowed_tools=("read",)),model=model,
                       tools={"read":lambda:pytest.fail("completed tool must not repeat")}).run_task(task.task_id)
    assert result.status=="completed" and result.usage.tool_calls==0
    assert model.calls[0][0]["state"]["observations"][0]["data"]=="already read"


def test_demo_is_offline_and_exercises_three_modes(tmp_path):
    from bench.runtime_demo import run_demo
    result = run_demo(tmp_path/"demo")
    assert all(task["status"]=="completed" for task in result["tasks"])
    assert [d["mode"] for d in result["decisions"]]==["code","single_llm","agent_loop"]
    assert result["budget"]["spent"]["llm_calls"]==3


def test_input_invalidated_during_generation_cannot_publish_success(env):
    store,run,_ = env
    source = store.add_source(b"source",paper_id="p")
    task = task_for(run,input_refs=(source.ref,))
    store.add_task(task)
    class Invalidates:
        def generate(self,request,*,limit):
            store.invalidate(source.ref)
            return ModelResponse({"value":1},Resources(tokens=10,llm_calls=1))
    result = Scheduler(store,register(),model=Invalidates()).run_task(task.task_id)
    assert result.status=="failed" and result.error_code=="STALE_DEPENDENCY"
    assert not result.artifact_refs and store.budget(run.run_id)["spent"].tokens==10


def test_late_usage_overrun_does_not_change_user_cancelled_status(env):
    store,run,_ = env
    task = task_for(run)
    store.add_task(task)
    class OverrunsAndCancels:
        def generate(self,request,*,limit):
            store.cancel_run(run.run_id)
            return ModelResponse({"value":1},Resources(tokens=200,llm_calls=1))
    result = Scheduler(store,register(),model=OverrunsAndCancels()).run_task(task.task_id)
    assert result.status=="cancelled" and not result.artifact_refs
    assert store.run_status(run.run_id)=="cancelled"
    assert store.budget(run.run_id)["spent"].tokens==200
