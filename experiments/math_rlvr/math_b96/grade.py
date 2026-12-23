"""Strict final answer extraction. No Python or symbolic evaluation of model text."""

import re
from fractions import Fraction


BOX = re.compile(r"\\boxed(?![a-zA-Z])\s*\{")
NUM = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
FRAC = re.compile(
    r"([+-]?)(?:\\[dt]?frac\{([+-]?[0-9]+)\}\{([+-]?[0-9]+)\}|([0-9]+)/([+-]?[0-9]+))"
)


def extract(text):
    # Reject multiple or unfinished boxes rather than accepting a list of guesses.
    matches = list(BOX.finditer(text))
    if len(matches) != 1 or text.count(r"\boxed") != 1:
        return None
    start = matches[0].end()
    level = 1
    escaped = False
    for pos in range(start, min(len(text), start + 1025)):
        c = text[pos]
        if escaped:
            escaped = False
        elif c == "\\":
            escaped = True
        elif c == "{":
            level += 1
        elif c == "}":
            level -= 1
            if level == 0:
                return text[start:pos].strip() or None
    return None


def rational(x):
    if len(x) > 128:
        return None
    if re.fullmatch(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", x):
        x = x.replace(",", "")
    if NUM.fullmatch(x):
        return Fraction(x)
    m = FRAC.fullmatch(x)
    if m:
        sign, n, d, n2, d2 = m.groups()
        if int(d or d2):
            return (-1 if sign == "-" else 1) * Fraction(int(n or n2), int(d or d2))
    return None


def grade(answer, target):
    pred = extract(answer)
    if not pred:
        return 0.0, False
    a, b = rational(pred), rational(target)
    if a is not None and b is not None:
        return float(a == b), True
    from verl.utils.reward_score.math_reward import is_equiv

    return float(is_equiv(pred, target)), True
