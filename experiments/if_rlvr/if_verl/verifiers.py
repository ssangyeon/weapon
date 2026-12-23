"""Local Ai2 constraint registry and released label format."""
import ast
import json
from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT

def constraints(raw):
    label, = ast.literal_eval(raw)
    if isinstance(label, str):
        label = json.loads(label)
    spec = list(zip(label["instruction_id"], label["kwargs"], strict=True))
    if not 1 <= len(spec) <= 5:
        raise ValueError("Expected one to five IF constraints")
    return spec

def verifier(name, kwargs):
    check = INSTRUCTION_DICT[name](name)
    check.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
    return check
