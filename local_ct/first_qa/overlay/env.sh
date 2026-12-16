source runtime/parallel-sft-sol/env.sh
export PYTHONPATH="$W/terra:$PYTHONPATH" CT_API_STAGE=sft_filters CT_OTHER_EFFORT=none CT_LUNA_EFFORT=none
check_config() {
 "$DATA_PY" - <<'PY'
from local_ct import provider as p
from local_ct.luna_transport import payload
from src import paths, keys
from src.costs import judge_call_usd
from pathlib import Path
import os
home=Path(os.environ["CT_ROOT"])/"runtime/parallel-sft-sol"
assert p.ROOT == home/"terra" and paths.HOME == home
assert p.model_id("claude-opus-4-8")==p.TERRA=="gpt-6.1-terra"
keys.require_standard_claude(p.TERRA,"judge")
assert judge_call_usd(p.TERRA,use_batch=True,**{"in":1000000,"out":1000000})==3.
for model in (p.SOL,p.LUNA,p.TERRA):
    try: request=payload(dict(model=model,messages=[{"role":"user","content":"test"}],max_tokens=1024))
    except ValueError:
        if model==p.TERRA: raise
    else:
        assert model==request["model"]==p.TERRA and request["reasoning"]=={"effort":"none"}
print("Verified Terra-only SFT filters",p.TERRA, "effort none")
PY
}
