from __future__ import annotations

from contextlib import contextmanager
import threading

from pydantic import ValidationError

from domain.tasks import TaskResult
from runtime.executors import ExecutionContext, ExecutionError, HandlerRegistry, execute
from runtime.policy import PolicyContext, decide
from storage.sqlite import BudgetExceeded, LeaseLost, StoreError


class Scheduler:
    def __init__(self, store, registry: HandlerRegistry, *, model=None, tools=None, lease_seconds=300):
        self.store, self.registry, self.model = store, registry, model
        self.tools, self.lease_seconds = tools or {}, lease_seconds

    @contextmanager
    def _heartbeat(self, task_id, attempt_id):
        stop = threading.Event()
        def renew():
            while not stop.wait(max(0.01,self.lease_seconds/3)):
                try:
                    self.store.guard(task_id,attempt_id)
                    self.store.heartbeat(attempt_id,lease_seconds=self.lease_seconds)
                except StoreError:
                    return
        thread = threading.Thread(target=renew,name=f"lease-{attempt_id[:8]}",daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    def run_task(self, task_id):
        task = self.store.get_task(task_id)
        if self.store.task_status(task_id) not in {"pending","ready","retry_wait"}:
            return None
        try:
            handler = self.registry.get(task.task_kind)
            modes = handler.modes
        except ExecutionError:
            handler, modes = None, frozenset()
        run = self.store.get_run(task.run_id)
        statuses = {r["id"]:r["status"] for r in self.store.tasks(task.run_id)}
        failed_dependency = any(statuses[d] in {"failed","cancelled","blocked"} or
                                (statuses[d] == "partial" and not task.allow_partial_dependencies) for d in task.dependency_ids)
        if failed_dependency:
            self.store.block_task(task_id)
            return None
        ready = all(statuses[d] == "completed" or (statuses[d]=="partial" and task.allow_partial_dependencies) for d in task.dependency_ids)
        budget = self.store.budget(task.run_id)
        sufficient = budget["spent"].plus(budget["reserved"]).plus(task.attempt_budget).fits(budget["limit"])
        reuse_valid = self.store.reuse_valid(task)
        decision = decide(task, modes, PolicyContext(
            cancelled=self.store.run_status(task.run_id)!="running",
            deadline_exceeded=bool(run.deadline and self.store.clock()>=run.deadline.timestamp()),
            dependencies_ready=ready, budget_available=sufficient,
            attempts_exhausted=self.store.attempt_count(task_id)>=task.max_attempts, reuse_valid=reuse_valid))
        if decision.disposition != "execute":
            self.store.record_disposition(task_id, decision)
            return decision
        try:
            attempt = self.store.claim_attempt(task_id, decision, lease_seconds=self.lease_seconds)
        except BudgetExceeded:
            # Reservation race: do not dispatch; leave ready for a later budget reconciliation.
            return None
        except StoreError:
            # Another dispatcher may have won the lease or provider slot.
            return None
        context = ExecutionContext(self.store,task,attempt,decision.mode,model=self.model,
                                   tools=self.tools,handler=handler)
        artifacts = ()
        retryable = False
        try:
            with self._heartbeat(task_id,attempt):
                artifact = execute(context, handler)
            artifacts = (artifact,)
            result = TaskResult(task_id=task_id,attempt_id=attempt,status="completed",
                                artifact_refs=(artifact.ref,),usage=context.usage)
        except LeaseLost:
            # Recovery fenced this attempt. Never commit a stale result.
            return None
        except Exception as exc:
            if isinstance(exc, ExecutionError):
                code, retryable, unknown = exc.code, exc.retryable, exc.usage_unknown
            elif isinstance(exc, ValidationError):
                code, retryable, unknown = "INVALID_OUTPUT_SCHEMA", True, False
            elif isinstance(exc, StoreError) and str(exc) in {"CANCELLED","DEADLINE_EXCEEDED"}:
                code, retryable, unknown = str(exc), False, False
            else:
                code, retryable, unknown = "EXECUTOR_FAILED", False, False
            result = TaskResult(task_id=task_id,attempt_id=attempt,
                                status="cancelled" if code=="CANCELLED" else "failed",
                                usage=context.usage,usage_unknown=unknown or context.usage_unknown,error_code=code)
        try:
            self.store.commit_result(result,artifacts=artifacts,retryable=retryable)
        except LeaseLost:
            return None
        except StoreError as exc:
            # Input may become stale while a model is running. Roll back output,
            # account the call, and never leave a fabricated successful result.
            failure = TaskResult(task_id=task_id,attempt_id=attempt,status="failed",
                                 usage=context.usage,usage_unknown=context.usage_unknown,
                                 error_code="STALE_DEPENDENCY" if "STALE" in str(exc) else "COMMIT_VALIDATION_FAILED")
            self.store.commit_result(failure)
        return self.store.result(task_id)

    def tick(self, run_id):
        """Run each currently dispatchable task once; no polling/sleep or Manager call."""
        self.store.recover_expired()
        results = []
        for row in self.store.tasks(run_id):
            if row["status"] in {"pending","ready","retry_wait"}:
                result = self.run_task(row["id"])
                if result is not None:
                    results.append(result)
        return results
