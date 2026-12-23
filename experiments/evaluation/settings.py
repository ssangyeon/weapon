"""One distinct directory per experiment, seed and checkpoint."""

import os
import re
from pathlib import Path

if not __debug__:
    raise RuntimeError("Evaluation requires Python assertions")

TAG = os.environ["EVAL_POLICY"]
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", TAG):
    raise ValueError("Invalid EVAL_POLICY")
OUTPUT = (Path("results/eval") / TAG).resolve()
MODEL = OUTPUT / "model"
