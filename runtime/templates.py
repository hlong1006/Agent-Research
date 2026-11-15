from domain.tasks import Resources, TaskFacts, TaskSpec


def direct_paper(run_id: str, source_ref: str) -> tuple[TaskSpec, ...]:
    """Task plan only: handlers/models will be supplied in M3, not instantiated here."""
    acquire = TaskSpec(run_id=run_id,role="runtime",task_kind="prepare_source",objective="Prepare source packet",
                       input_refs=(source_ref,),facts=TaskFacts(deterministic=True),
                       idempotency_key="direct.prepare")
    analyze = TaskSpec(run_id=run_id,role="analyst",task_kind="extract_analysis",objective="Extract grounded analysis",
                       input_refs=(source_ref,),dependency_ids=(acquire.task_id,),
                       attempt_budget=Resources(tokens=8000,llm_calls=1),idempotency_key="direct.analyze")
    review = TaskSpec(run_id=run_id,role="reviewer",task_kind="review_analysis",objective="Review claims against sources",
                      input_refs=(source_ref,),dependency_ids=(analyze.task_id,),
                      attempt_budget=Resources(tokens=8000,llm_calls=1),idempotency_key="direct.review")
    return acquire,analyze,review


def followup(run_id: str, artifact_ref: str) -> tuple[TaskSpec, ...]:
    return (TaskSpec(run_id=run_id,role="synthesis",task_kind="answer_followup",objective="Answer from existing evidence",
                     input_refs=(artifact_ref,),attempt_budget=Resources(tokens=8000,llm_calls=1),
                     idempotency_key="followup.answer"),)
