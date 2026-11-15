from dataclasses import dataclass

from domain.tasks import Mode, PolicyDecision, TaskSpec


@dataclass(frozen=True)
class PolicyContext:
    cancelled: bool = False
    deadline_exceeded: bool = False
    dependencies_ready: bool = True
    budget_available: bool = True
    attempts_exhausted: bool = False
    reuse_valid: bool = False


def decide(task: TaskSpec, supported: frozenset[Mode], context: PolicyContext = PolicyContext()) -> PolicyDecision:
    """Pure decision function. Supported modes come from trusted handler registry."""
    def result(disposition, reason, mode=None):
        return PolicyDecision(task_id=task.task_id, disposition=disposition, mode=mode,
                              executor=task.task_kind if mode else None, reason_codes=(reason,))

    facts = task.facts
    if context.cancelled:
        return result("fail", "CANCELLED")
    if context.deadline_exceeded:
        return result("fail", "DEADLINE_EXCEEDED")
    if not facts.permissions_ok:
        return result("fail", "PERMISSION_DENIED")
    if not facts.inputs_valid:
        return result("fail", "INVALID_INPUT")
    if not context.dependencies_ready:
        return result("defer", "DEPENDENCIES_PENDING")
    if context.reuse_valid and facts.reuse_ref:
        return result("reuse", "FRESH_ACCEPTED_ARTIFACT")
    if context.attempts_exhausted:
        return result("fail", "ATTEMPTS_EXHAUSTED")
    if facts.no_progress:
        return result("partial", "NO_PROGRESS")
    if not context.budget_available:
        return result("partial", "BUDGET_EXHAUSTED")
    if task.role == "manager" and not facts.needs_manager:
        if facts.deterministic and Mode.CODE in supported:
            return result("execute", "TEMPLATE_AVAILABLE", Mode.CODE)
        return result("fail", "MANAGER_TRIGGER_REQUIRED")
    if facts.deterministic:
        mode, reason = Mode.CODE, "DETERMINISTIC_HANDLER"
    elif facts.input_sufficient:
        mode, reason = Mode.SINGLE_LLM, "INPUT_SUFFICIENT"
    elif facts.actionable_gap:
        mode, reason = Mode.AGENT_LOOP, "ACTIONABLE_GAP"
    else:
        return result("partial", "INSUFFICIENT_EVIDENCE")
    if mode not in supported:
        return result("fail", "CAPABILITY_UNAVAILABLE")
    if mode == Mode.SINGLE_LLM and task.attempt_budget.llm_calls < 1:
        return result("partial", "BUDGET_EXHAUSTED")
    if mode == Mode.AGENT_LOOP and task.attempt_budget.llm_calls < 1:
        return result("partial", "BUDGET_EXHAUSTED")
    return result("execute", reason, mode)
