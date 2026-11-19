from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol

from pydantic import BaseModel, Field

from domain.artifacts import Artifact
from domain.base import Contract, canonical_json, digest
from domain.tasks import Mode, Resources, TaskSpec
from domain.tools import ToolResult


class ExecutionError(Exception):
    def __init__(self, code: str, *, retryable=False, usage_unknown=False,reported_usage=None):
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.usage_unknown = usage_unknown
        self.reported_usage=reported_usage


@dataclass(frozen=True)
class ModelResponse:
    output: Any
    usage: Resources


class ModelGateway(Protocol):
    """An adapter must honor the supplied call budget, including input/output.

    No provider is instantiated by this runtime. A later live adapter must disable
    hidden retries and implement reliable token/pricing bounds before dispatch.
    """
    def generate(self, request: dict, *, limit: Resources) -> ModelResponse: ...


class LoopAction(Contract):
    action: Literal["tool", "finish"]
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Handler:
    kind: str
    modes: frozenset[Mode]
    output_schema: type[BaseModel]
    code: Callable[[TaskSpec, "CodeContext"], dict] | None = None
    build_request: Callable[[TaskSpec], dict] | None = None
    allowed_tools: frozenset[str] = frozenset()
    accept: Callable[[BaseModel], bool] | None = None
    criteria: dict[str, Callable[[BaseModel], bool]] = field(default_factory=dict)


class HandlerRegistry:
    def __init__(self):
        self._handlers: dict[str, Handler] = {}

    def register(self, handler: Handler):
        if handler.kind in self._handlers or not handler.modes:
            raise ValueError("Duplicate or empty handler")
        if Mode.CODE in handler.modes and handler.code is None:
            raise ValueError("Code mode requires a code handler")
        self._handlers[handler.kind] = handler

    def get(self, kind: str) -> Handler:
        try:
            return self._handlers[kind]
        except KeyError as exc:
            raise ExecutionError("CAPABILITY_UNAVAILABLE") from exc


class CodeContext:
    """Code handlers are never passed a model gateway."""
    def __init__(self, execution: "ExecutionContext"):
        self._execution = execution

    def call_tool(self, name, arguments):
        return self._execution.call_tool(name, arguments)

    def read_object(self, ref):
        if ref not in self._execution.task.input_refs:
            raise ExecutionError("PERMISSION_DENIED")
        return self._execution.store.get_object(ref, owner_scope=self._execution.owner, require_fresh=True)


class ExecutionContext:
    def __init__(self, store, task, attempt_id, mode, *, model=None, tools=None, handler=None):
        self.store, self.task, self.attempt_id, self.mode = store, task, attempt_id, mode
        self.model, self.tools, self.handler = model, tools or {}, handler
        self.usage = Resources()
        self.usage_unknown = False
        self.owner = self.store.get_run(task.run_id).owner_scope

    def guard(self):
        self.store.guard(self.task.task_id, self.attempt_id)

    def remaining(self):
        return Resources(**{k:max(0,getattr(self.task.attempt_budget,k)-getattr(self.usage,k)) for k in Resources.model_fields})

    def generate(self, request):
        self.guard()
        if self.mode == Mode.CODE or (self.mode == Mode.SINGLE_LLM and self.usage.llm_calls):
            raise ExecutionError("LLM_CALL_LIMIT")
        remaining = self.remaining()
        if remaining.llm_calls < 1 or remaining.tokens < 1:
            raise ExecutionError("BUDGET_EXHAUSTED")
        if self.model is None:
            raise ExecutionError("MODEL_GATEWAY_NOT_CONFIGURED")
        prepare=getattr(self.model,"prepare",None)
        if prepare is not None:prepare(request,limit=remaining)
        # Count a dispatched request even when the remote outcome is unknown.
        self.usage = self.usage.plus(Resources(llm_calls=1))
        try:
            response = self.model.generate(request, limit=remaining)
        except ExecutionError as exc:
            self.usage_unknown=exc.usage_unknown
            if exc.reported_usage:
                self.usage=self.usage.plus(Resources(tokens=exc.reported_usage.tokens,cost_microunits=exc.reported_usage.cost_microunits))
            raise
        except Exception as exc:
            self.usage_unknown = True
            raise ExecutionError("TIMEOUT", retryable=True, usage_unknown=True) from exc
        self.usage = self.usage.plus(Resources(tokens=response.usage.tokens,
                                             llm_calls=max(0,response.usage.llm_calls-1),
                                             tool_calls=response.usage.tool_calls,
                                             cost_microunits=response.usage.cost_microunits))
        if response.usage.llm_calls not in {0,1} or response.usage.tool_calls:
            raise ExecutionError("HIDDEN_CALLS_NOT_ALLOWED", usage_unknown=True)
        if not self.usage.fits(self.task.attempt_budget):
            raise ExecutionError("PROVIDER_USAGE_EXCEEDED")
        self.guard()
        return response.output

    def call_tool(self, name, arguments):
        self.guard()
        if self.mode == Mode.SINGLE_LLM:
            raise ExecutionError("TOOLS_NOT_ALLOWED_IN_SINGLE_LLM")
        if name not in self.task.allowed_capabilities or name not in self.handler.allowed_tools or name not in self.tools:
            raise ExecutionError("PERMISSION_DENIED")
        if self.remaining().tool_calls < 1:
            raise ExecutionError("BUDGET_EXHAUSTED")
        self.usage = self.usage.plus(Resources(tool_calls=1))
        try:
            result = ToolResult.model_validate(self.tools[name](**arguments))
        except Exception as exc:
            raise ExecutionError("INVALID_OUTPUT_SCHEMA") from exc
        self.guard()
        return result


def execute(context: ExecutionContext, handler: Handler) -> Artifact:
    from pydantic import ValidationError

    context.guard()
    task = context.task
    if context.mode == Mode.CODE:
        output = handler.code(task, CodeContext(context))
    elif context.mode == Mode.SINGLE_LLM:
        request = handler.build_request(task) if handler.build_request else {"objective":task.objective, "input_refs":list(task.input_refs)}
        output = context.generate(request)
    else:
        checkpoint = context.store.latest_task_checkpoint(task.task_id)
        state = checkpoint or {"observations": [], "fingerprints": [], "steps": 0}
        # A resumed loop uses a fresh attempt, but total steps remain bounded.
        output = state.get("completed_output")
        while output is None and state["steps"] < task.max_steps:
            base = handler.build_request(task) if handler.build_request else {}
            request={"instruction":base.get("instruction","")+" Choose a permitted tool or finish with structured output. Tools: "+", ".join(sorted(handler.allowed_tools)),
                     "schema":LoopAction.model_json_schema(),
                     "data":{**base.get("data",{}),"objective":task.objective,"state":state}}
            request["state"]=state  # compatibility for injected offline gateways
            action = LoopAction.model_validate(context.generate(request))
            state["steps"] += 1
            if action.action == "finish":
                output = action.output
                state["completed_output"] = output
                context.store.save_checkpoint(task.task_id, context.attempt_id, state)
                break
            fingerprint = digest(canonical_json({"tool":action.tool,"arguments":action.arguments}).encode())
            if fingerprint in state["fingerprints"]:
                raise ExecutionError("NO_PROGRESS")
            state["fingerprints"].append(fingerprint)
            result = context.call_tool(action.tool, action.arguments)
            state["observations"].append(result.model_dump(mode="json"))
            context.store.save_checkpoint(task.task_id, context.attempt_id, state)
            if result.error and not result.error.retryable:
                raise ExecutionError(result.error.code.value)
        if output is None:
            raise ExecutionError("STEP_LIMIT")
    try:
        validated = handler.output_schema.model_validate(output)
    except ValidationError as exc:
        raise ExecutionError("INVALID_OUTPUT_SCHEMA", retryable=True) from exc
    if handler.accept is not None and not handler.accept(validated):
        raise ExecutionError("ACCEPTANCE_FAILED")
    for criterion in task.acceptance_criteria:
        if criterion not in handler.criteria or not handler.criteria[criterion](validated):
            raise ExecutionError("ACCEPTANCE_FAILED")
    # Executor only emits unverified artifacts. No implicit scientific acceptance.
    return Artifact(run_id=task.run_id, owner_scope=context.owner, kind=task.task_kind,
                    producer_task_id=task.task_id, producer_attempt_id=context.attempt_id, input_refs=task.input_refs,
                    cache_key=task.cache_key, payload=validated.model_dump(mode="json"))
