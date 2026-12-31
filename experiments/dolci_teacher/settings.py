from pathlib import Path

HOME = Path(__file__).resolve().parent
DOMAIN = {"dolci_math": "math", "dolci_code": "code"}[HOME.name]
OUT = HOME.parents[1] / "results" / HOME.name
