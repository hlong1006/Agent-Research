"""Check local Markdown references and structured examples without network access."""
import json
import re
from pathlib import Path

import yaml


def main():
    errors=[]
    for path in Path("docs/multi-agent").glob("*.md"):
        text=path.read_text(encoding="utf-8")
        if len(re.findall(r"^```",text,re.M))%2:errors.append(f"{path}: unclosed fence")
        for target in re.findall(r"\]\(([^)]+)\)",text):
            if not target.startswith(("http:","https:","#")) and not (path.parent/target.split("#",1)[0]).exists():errors.append(f"{path}: {target}")
        for language,body in re.findall(r"```(json|yaml)\n(.*?)\n```",text,re.S):
            try:json.loads(body) if language=="json" else yaml.safe_load(body)
            except (ValueError,yaml.YAMLError) as exc:errors.append(f"{path}: invalid {language}")
    if errors:raise SystemExit("\n".join(errors))
    print("Documentation references and examples passed")


if __name__=="__main__":main()
