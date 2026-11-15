import pytest

from domain.tasks import Mode, Resources, TaskFacts, TaskSpec
from runtime.policy import PolicyContext, decide


ALL = frozenset(Mode)


@pytest.mark.parametrize("facts,context,modes,disposition,mode,reason",[
    (TaskFacts(deterministic=True),PolicyContext(),ALL,"execute",Mode.CODE,"DETERMINISTIC_HANDLER"),
    (TaskFacts(),PolicyContext(),ALL,"execute",Mode.SINGLE_LLM,"INPUT_SUFFICIENT"),
    (TaskFacts(input_sufficient=False,actionable_gap=True),PolicyContext(),ALL,"execute",Mode.AGENT_LOOP,"ACTIONABLE_GAP"),
    (TaskFacts(input_sufficient=False),PolicyContext(),ALL,"partial",None,"INSUFFICIENT_EVIDENCE"),
    (TaskFacts(),PolicyContext(cancelled=True),ALL,"fail",None,"CANCELLED"),
    (TaskFacts(),PolicyContext(deadline_exceeded=True),ALL,"fail",None,"DEADLINE_EXCEEDED"),
    (TaskFacts(permissions_ok=False),PolicyContext(),ALL,"fail",None,"PERMISSION_DENIED"),
    (TaskFacts(inputs_valid=False),PolicyContext(),ALL,"fail",None,"INVALID_INPUT"),
    (TaskFacts(),PolicyContext(dependencies_ready=False),ALL,"defer",None,"DEPENDENCIES_PENDING"),
    (TaskFacts(no_progress=True),PolicyContext(),ALL,"partial",None,"NO_PROGRESS"),
    (TaskFacts(),PolicyContext(budget_available=False),ALL,"partial",None,"BUDGET_EXHAUSTED"),
    (TaskFacts(),PolicyContext(attempts_exhausted=True),ALL,"fail",None,"ATTEMPTS_EXHAUSTED"),
    (TaskFacts(deterministic=True),PolicyContext(),frozenset({Mode.SINGLE_LLM}),"fail",None,"CAPABILITY_UNAVAILABLE"),
    (TaskFacts(),PolicyContext(),frozenset({Mode.CODE}),"fail",None,"CAPABILITY_UNAVAILABLE"),
    (TaskFacts(input_sufficient=False,actionable_gap=True),PolicyContext(),frozenset({Mode.SINGLE_LLM}),"fail",None,"CAPABILITY_UNAVAILABLE"),
    (TaskFacts(reuse_ref="artifact:a:v1"),PolicyContext(reuse_valid=True,budget_available=False),ALL,"reuse",None,"FRESH_ACCEPTED_ARTIFACT"),
    (TaskFacts(reuse_ref="artifact:a:v1",permissions_ok=False),PolicyContext(reuse_valid=True),ALL,"fail",None,"PERMISSION_DENIED"),
])
def test_policy_decision_table(facts,context,modes,disposition,mode,reason):
    task = TaskSpec(run_id="r",role="analyst",task_kind="extract",objective="Read",facts=facts,
                    attempt_budget=Resources(tokens=100,llm_calls=2))
    decision = decide(task,modes,context)
    assert (decision.disposition,decision.mode,decision.reason_codes) == (disposition,mode,(reason,))
    assert decide(task,modes,context) == decision


def test_manager_called_only_for_scientific_trigger():
    task = TaskSpec(run_id="r",role="manager",task_kind="plan",objective="Plan",
                    attempt_budget=Resources(tokens=100,llm_calls=1))
    assert decide(task,ALL).reason_codes == ("MANAGER_TRIGGER_REQUIRED",)
    triggered = task.model_copy(update={"facts":TaskFacts(needs_manager=True)})
    assert decide(triggered,ALL).mode == Mode.SINGLE_LLM
    template = task.model_copy(update={"facts":TaskFacts(deterministic=True)})
    assert decide(template,ALL).mode == Mode.CODE


def test_zero_llm_budget_does_not_downgrade_semantic_work_to_code():
    task = TaskSpec(run_id="r",role="reviewer",task_kind="review",objective="Check semantics")
    assert decide(task,ALL).disposition == "partial"
    assert decide(task,ALL).mode is None
