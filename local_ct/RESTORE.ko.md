# 실험 코드를 새 디렉터리에 복원하기

기존 서버에서는 복원할 필요가 없습니다. `local_ct/README.ko.md`의 점검 단계부터 사용하세요. 이 압축 파일은 소스와 패키지 버전, 헌법 사본을 담고 있습니다. API 키, 모델 가중치, 실제 학습 데이터, 테스트용 체크포인트는 포함하지 않습니다.

아래 명령은 새로운 Linux x86_64 환경용 참고 절차입니다. 이 전체 복원 절차는 별도 노드에서 실행해 보지 않았습니다. Ubuntu의 Python 3.12, uv, git, CUDA 13 호환 드라이버, B200 네 장과 루트가 아닌 계정을 가정합니다. 저장소와 의존성, 모델을 다운로드하려면 네트워크와 수백 GB의 디스크 공간이 필요합니다. Landlock과 libseccomp 요건은 `ISOLATION.md`를 확인하세요.

```bash
set -euo pipefail
umask 077
archive="$PWD/character-training-b200.tar.gz"
git clone https://github.com/safety-research/character-training-rl.git character-training-rl
cd character-training-rl
git checkout --detach 781153fe6117d8cb9686a207b4e9e29f403290d1
tar xzf "$archive"
git apply --check local_ct/local_sampling.patch
git apply local_ct/local_sampling.patch
for p in local_ct/diffs/*.patch; do git apply --check "$p" && git apply "$p" || exit 1; done
/usr/bin/python3 -m local_ct.patch_isolation
mkdir -p logs runtime models cache
source local_ct/env.sh
uv --no-config venv --python /usr/bin/python3 .venv
uv --no-config pip install --python "$DATA_PY" -r local_ct/requirements-data.lock
uv --no-config pip install --python "$DATA_PY" --no-deps -e .
uv --no-config venv --python /usr/bin/python3 runtime/train
uv --no-config pip install --python "$TRAIN_PY" -r local_ct/requirements-train.lock
"$DATA_PY" -m local_ct.fetch
"$TRAIN_PY" -m local_ct.dequant
bash local_ct/fast_env.sh
source local_ct/env.sh
"$DATA_PY" -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("all-MiniLM-L6-v2", device="cpu")'
"$DATA_PY" -c 'from src.training.tinker_common import load_tokenizer;load_tokenizer("openai/gpt-oss-20b")'
"$DATA_PY" -m unittest -q local_ct.test_isolation
"$DATA_PY" -m character_training.distillation.s12_build_math_prompts
"$DATA_PY" -m character_training.distillation.s13_select_coding_problems --difficulties medium,hard
"$DATA_PY" -m character_training.distillation.s14_selftest_coding_grader \
    --input results/distillation/scripts/s13_select_coding_problems/problems.jsonl \
    --sandbox subprocess --workers 8 --n-per-difficulty 2500 --seed 20261001
"$DATA_PY" -m character_training.constitution_rl.s3_build_chat_pool
bash local_ct/check.sh
```

`local_ct/fetch.py`는 모델과 KodCode의 지정된 리비전을 내려받아 검사합니다. MATH, No Robots와 문장 임베딩 모델의 외부 배포 상태, 패키지 휠과 노드별 커널 가용성은 달라질 수 있습니다. 복원 후에는 무료 GPU 테스트로 실제 환경을 확인하세요.
