from recipe import IF_DIR, IF_SHA, TEACHERS, digest, CFG_SHA
from local_ct.export import export
import sys
import json

domain = sys.argv[1]
assert domain in ("math", "code")
dest = TEACHERS[domain]
actor = dest.parent / "checkpoints/global_step_64/actor"
assert digest(IF_DIR / "adapter_model.safetensors") == IF_SHA
assert digest(IF_DIR / "adapter_config.json") == CFG_SHA
if not dest.exists():
    export(actor, IF_DIR, dest)
report = json.loads((dest / "export.json").read_text())
assert report["actor"] == str(actor.resolve()) and report["world_size"] == 2
assert report["tensors"] == 290 and report["parameters"] == 376346624
assert report["adapter_sha256"] == digest(dest / "adapter_model.safetensors") != IF_SHA
print(domain, report)
