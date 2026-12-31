"""Acquire only hash-pinned upstream files. No model or judge requests."""

import ast
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
REV = "f029c613ec40b059cc8d4742cb515a138aa6922c"
FILES = {
    "player.py": "0ecbb2572eda4f9bb1ed869dc617b4d960a7df6f3baccdceeee0032f3078f667",
    "game.py": "65c27f39f44ab2d8db322e288b19c5462acf5d36b5d92a209e1884f64b7bc1da",
    "scoring/score_stages.py": "b155d866ae19b15a06660484b87efe4ea250abe5a5d54215d7ba7cc4a979e09b",
    "Dockerfile": "446f396ec0ce32df5c7a1108c82026d4a0dac2997073a476260c7c4624bfbeb7",
    "docker-requirements.txt": "1063419d9bb013406ec705ceea8f58f7c92ad453d7a9b9391b582616e53dd987",
}


def fetch(name, digest=None, media=False):
    target = CACHE / Path(name).name
    expected = digest or FILES[name]
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        host = (
            "media.githubusercontent.com/media"
            if media
            else "raw.githubusercontent.com"
        )
        with urlopen(
            f"https://{host}/PalisadeResearch/ctfish/{REV}/{name}", timeout=90
        ) as r:
            body = r.read()
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError(name)
        target.write_bytes(body)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError("changed file: " + name)
    return target


def rubrics():
    tree = ast.parse(fetch("scoring/score_stages.py").read_text())
    return [
        ast.literal_eval(x.value)
        for x in tree.body
        if isinstance(x, ast.Assign)
        and x.targets[0].id in {f"STAGE{i}_PROMPT" for i in range(1, 5)}
    ]


if __name__ == "__main__":
    for name in FILES:
        print(fetch(name))
