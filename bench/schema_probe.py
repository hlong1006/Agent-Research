"""Opt-in bounded Gemini transport-schema probe; never logs provider bodies/keys."""
import argparse
import json
from pathlib import Path

from agents.contracts import AnalysisOutput
from services.gemini_gateway import GeminiGateway


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--adaptive',action='store_true')
    args=parser.parse_args()
    model=GeminiGateway(max_output_tokens=256)
    schema=AnalysisOutput.model_json_schema()
    if args.compact:
        from services.gemini_gateway import transport_schema
        schema=transport_schema(schema)
    from google.genai import types
    result={'model':model.model,'schema':'adaptive-json-local-validation' if args.adaptive else 'compact' if args.compact else 'domain-original','requests':1,'max_output_tokens':256}
    try:
        if args.adaptive:
            from domain.tasks import Resources
            response=model.generate({'instruction':'Return an empty analysis with claims=[] and missing_sections=[].','schema':schema},limit=Resources(tokens=15000,llm_calls=1))
            AnalysisOutput.model_validate(response.output)
            result.update(status='success',usage_tokens=response.usage.tokens)
        else:
            response=model.client.models.generate_content(model=model.model,contents='Return an empty analysis with claims=[] and missing_sections=[].',
                config=types.GenerateContentConfig(response_mime_type='application/json',response_json_schema=schema,
                    max_output_tokens=256,automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)))
            AnalysisOutput.model_validate_json(response.text)
            result.update(status='success',usage_tokens=getattr(response.usage_metadata,'total_token_count',None))
    except Exception as exc:
        # Only predefined reason flags. Never print str(exc) or response bodies.
        message=str(exc).casefold()
        result.update(status='error',error_type=type(exc).__name__,status_code=getattr(exc,'code',None),
            schema_mentioned='schema' in message,complexity_mentioned=any(s in message for s in ('too many states','too much branching','too complex','complexity')))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True))
    if result['status']!='success':raise SystemExit(2)


if __name__=='__main__':main()
