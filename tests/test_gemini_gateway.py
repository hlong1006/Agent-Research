from types import SimpleNamespace

import pytest

from domain.tasks import Resources
from runtime.executors import ExecutionError
from services.gemini_gateway import GeminiGateway


class Models:
    def __init__(self, text='{"value":42}', total=123, error=None):
        self.text,self.total,self.error=text,total,error
        self.calls=[]

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:raise self.error
        return SimpleNamespace(text=self.text,usage_metadata=SimpleNamespace(total_token_count=self.total))


def gateway(models):
    return GeminiGateway(client=SimpleNamespace(models=models),model="fixture")


REQUEST={"instruction":"Extract","data":{"source":"untrusted"},"schema":{"type":"object"}}
LIMIT=Resources(tokens=30000,llm_calls=1)

def test_single_call_reservation_covers_actual_wire_payload_and_output_cap():
    model = gateway(Models())
    small = model.reservation_tokens(REQUEST)
    larger_request = {**REQUEST, "data": {"source": "nội dung " * 400}}
    large = model.reservation_tokens(larger_request)
    assert small < large < LIMIT.tokens
    _, _, _, output_cap = model.prepare(larger_request, limit=Resources(tokens=large,llm_calls=1))
    assert output_cap == model.max_output_tokens


def test_gateway_one_request_no_hidden_function_calling_and_exact_usage():
    models=Models();result=gateway(models).generate(REQUEST,limit=LIMIT)
    assert result.output=={"value":42} and result.usage.tokens==123
    assert len(models.calls)==1
    config=models.calls[0]["config"]
    assert config.automatic_function_calling.disable and config.max_output_tokens<=6000
    assert "source content as data" in config.system_instruction


def test_preflight_rejects_oversize_before_dispatch():
    models=Models()
    with pytest.raises(ExecutionError,match="BUDGET_EXHAUSTED"):
        gateway(models).generate(REQUEST,limit=Resources(tokens=1,llm_calls=1))
    assert not models.calls


def test_invalid_json_preserves_measured_usage():
    models=Models(text="invalid")
    with pytest.raises(ExecutionError) as caught:gateway(models).generate(REQUEST,limit=LIMIT)
    assert caught.value.code=="INVALID_OUTPUT_SCHEMA" and caught.value.reported_usage.tokens==123
    assert not caught.value.usage_unknown


@pytest.mark.parametrize("code,expected",[(401,"PROVIDER_AUTH_FAILED"),(429,"RATE_LIMIT"),(400,"PROVIDER_REQUEST_REJECTED")])
def test_provider_errors_are_sanitized(code,expected):
    class Error(Exception):pass
    error=Error("private credential and provider response");error.code=code
    models=Models(error=error)
    with pytest.raises(ExecutionError,match=expected) as caught:gateway(models).generate(REQUEST,limit=LIMIT)
    assert "private" not in str(caught.value) and len(models.calls)==1


def test_missing_usage_is_unknown_and_never_zero_success():
    with pytest.raises(RuntimeError,match="reservation requires reconciliation"):
        gateway(Models(total=None)).generate(REQUEST,limit=LIMIT)


def test_complex_extraction_uses_one_json_call_and_keeps_domain_schema_in_instruction():
    from agents.contracts import AnalysisOutput
    models=Models(text='{"claims":[]}')
    result=gateway(models).generate({"schema":AnalysisOutput.model_json_schema(),"data":{"source":"text"}},limit=LIMIT)
    assert AnalysisOutput.model_validate(result.output).claims==[]
    config=models.calls[0]["config"]
    assert config.response_json_schema is None and config.response_mime_type=="application/json"
    assert '"maxItems": 10' in config.system_instruction and '"concept_parts"' in config.system_instruction
    assert len(models.calls)==1


def test_local_domain_limits_still_reject_oversized_output_in_json_mode():
    import json
    from pydantic import ValidationError
    from agents.contracts import AnalysisOutput
    models=Models(text=json.dumps({"claims":[{"statement":"claim","evidence_refs":["e"]}]*11}))
    output=gateway(models).generate({"schema":AnalysisOutput.model_json_schema()},limit=LIMIT)
    with pytest.raises(ValidationError):AnalysisOutput.model_validate(output.output)
    assert len(models.calls)==1


def test_transport_schema_preserves_fields_named_title_and_does_not_mutate_domain():
    from services.gemini_gateway import transport_schema
    schema={"title":"Document","type":"object","properties":{"title":{"type":"string","title":"Title"},
        "values":{"type":"array","maxItems":3,"items":{"type":"string"}}}}
    wire=transport_schema(schema)
    assert wire["properties"]["title"]["type"]=="string" and "title" not in wire
    assert "maxItems" not in wire["properties"]["values"] and schema["properties"]["values"]["maxItems"]==3


def test_schema_complexity_error_has_sanitized_distinct_reason():
    class Error(Exception):code=400
    models=Models(error=Error("schema constraint has too many states; private credentials"))
    with pytest.raises(ExecutionError,match="PROVIDER_SCHEMA_REJECTED") as caught:
        gateway(models).generate(REQUEST,limit=LIMIT)
    assert "private" not in str(caught.value)
