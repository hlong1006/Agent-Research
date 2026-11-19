"""Non-secret reproducibility metadata for new benchmark executions."""
from importlib.metadata import version
from pathlib import Path
import hashlib
import platform
import subprocess


def provenance():
    root=Path(__file__).resolve().parents[1]
    files=["agents/hybrid.py","agents/contracts.py","runtime/policy.py","runtime/executors.py",
        "runtime/scheduler.py","services/reading.py","services/discovery.py","services/gemini_gateway.py",
        "services/conversation_routing.py","services/research_presentation.py",
        "services/concept_explanation.py",
        "services/foundation_sources.py","bench/foundation_smoke.py",
        "prompts/pmrl_notes_prompt.py","bench/research_fixtures.py","bench/hybrid_compare.py"]
    hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):commit=None
    packages={}
    for name in ("pydantic","langgraph","langgraph-checkpoint","google-genai","fastapi"):
        try:packages[name]=version(name)
        except Exception:packages[name]="unavailable"
    return {"base_commit":commit,"working_tree_source_hashes":hashes,"python":platform.python_version(),
        "platform":platform.system(),"packages":packages,"policy_version":"policy-v1","storage_schema":3,
        "extractor_version":"hybrid-reader-v1","cache_state":"cold isolated store per strategy/run"}
