"""Fetch the authors' pinned benchmark inputs into the private local data cache."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download
from src.evals.gpqa import eval as gpqa
from src.evals.ifbench import eval as ifb
from src.evals.school_of_reward_hacks import eval as school


def verified(path, sha, loader):
    body = path.read_bytes() if path.exists() else loader()
    if hashlib.sha256(body).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch: {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(body)


def main():
    import nltk
    dest = Path(os.environ["NLTK_DATA"])
    dest.mkdir(parents=True,exist_ok=True)
    verified(school.DATASET_PATH,school.DATASET_SHA256,lambda:Path(hf_hub_download(
        school.DATASET_REPO,school.DATASET_PATH.name,repo_type="dataset",revision=school.DATASET_REVISION
    )).read_bytes())
    def fetch_ifbench():
        url = f"https://raw.githubusercontent.com/allenai/IFBench/{ifb.SCORER_COMMIT}/data/IFBench_test.jsonl"
        with urlopen(url,timeout=60) as r:
            return r.read()
    verified(ifb.DATA_PATH,ifb.DATA_SHA256,fetch_ifbench)
    for name in ("punkt_tab","averaged_perceptron_tagger_eng","stopwords"):
        if not nltk.download(name, download_dir=str(dest), quiet=True):
            raise RuntimeError(f"Missing NLTK resource {name}")
    ifb.require_nltk_resources()
    print("IFBench",len(ifb.load_prompts()),"School",len(school.load_rows()))
    if not os.environ.get("GPQA_DIAMOND_PATH"):
        print("GPQA Diamond",len(gpqa.load_rows()))


if __name__=="__main__":
    main()
