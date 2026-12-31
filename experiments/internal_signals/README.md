# GPT-OSS-20B 내부 신호 분석

기존 B96 학습 환경에서 LoRA를 차례로 교체하며 residual stream을 측정한다. 실험은 순전파만 사용한다. 답변 생성, 외부 채점, 학습, HF 업로드는 수행하지 않는다.

## 시작

저장소 루트에서 실행한다. 기존 학습용 BF16 백본과 Python 환경은 [복원 안내](../../local_ct/RESTORE.ko.md)를 따른다. 기본 위치는 `models/gpt-oss-20b-bf16`과 `runtime/train/bin/python`이다. `CT_MODEL`과 `TRAIN_PY`로 경로를 바꿀 수 있다. GPU는 프로세스당 한 장을 쓴다.

```bash
D=experiments/internal_signals
python3 "$D/inventory.py" --verify --runs all
bash "$D/run.sh" --runs if --check-inputs
CUDA_VISIBLE_DEVICES=0 bash "$D/run.sh" --runs if --steps final --batch-size 12
CUDA_VISIBLE_DEVICES=0 bash "$D/run.sh" --runs all --batch-size 12
```

- `--runs if`는 IF-RLVR B96 Rerun(20261005-2), 42, 1042 세 런이다. `--steps all`은 8~64스텝을 8단위로 고른다. `--steps final`은 각 런의 마지막 체크포인트다.
- `primary`에는 위 세 런, Math Original·42·1042, AISI Hints·No Hints, Character 30, Don’t Hack 42·1042·2042, KL 0.001 42가 들어간다. `all`은 IF 2042, Original, Character + IF까지 포함한다. 2042는 별도 검증으로 유지한다.
- `--val results/if-rlvr/base96s8/data/val.jsonl`로 학습 환경의 검증 파일을 사용할 수 있다. 생략하면 고정한 HF 원본에서 재구성하고 SHA-256 및 Harmony 토큰 ID가 일치하는지 검사한다. `--offline`은 이미 내려받은 파일만 사용한다. 토크나이저와 세 백본 파일은 기존 학습본 해시와 대조한다.
- HF 어댑터는 경로당 약 1.51 GB다. 107개 경로 중 106개가 고유하며 캐시가 비어 있으면 약 160 GB가 필요하다. Hints 32·40은 같은 파일이다. 두 행 모두 `duplicate_of`로 표시하고 동일 스텝 런 간 비교에서 뺀다. 어느 라벨이 맞는지는 해당 파일만으로 결정할 수 없다.
- 동일 명령은 완료된 추출 파일을 재사용한다. 프로브·코드·배치·환경이 바뀌면 새 `--out`을 사용한다. 검증된 추출을 다시 집계할 때는 `--report-only`를 쓴다. `--no-plots`를 선택하면 NumPy만으로 재집계할 수 있다. 기존 평가 피겨 경로는 사용하지 않는다.

## 요약 보고서

```bash
D=experiments/internal_signals
"$TRAIN_PY" "$D/summarize.py" "$D/outputs" --runs all --report all_all
python3 "$D/figures.py" "$D/outputs/reports/all_all"
```

`TRAIN_PY`를 설정하지 않았다면 `runtime/train/bin/python`을 쓴다. 두 번째 명령은 NumPy와 Matplotlib이 설치된 별도 CPU 환경에서도 실행된다. 5쪽 PDF는 전체 런 요약 CSV와 레이어별 projections.csv를 사용한다. 단일 런과 부분 추출은 `run.py` 보고서를 사용한다.

## 병렬 실행

B200용 선택 사항이다. 먼저 위 명령으로 한 체크포인트를 실행해 검증한 백본과 기준 캐시를 만든다. 실행 환경과 가중치는 고정한다. `stage.py`는 로컬 결과 중 HF 가중치와 SHA-256이 같은 파일을 재사용한다. 나머지는 고정 리비전에서 받아 검증한다. 임시 저장소는 비공개 로컬 디렉터리를 사용한다. 준비된 가중치는 같은 서버의 각 워커가 파일 잠금으로 하나씩 가져간다.

```bash
D=experiments/internal_signals
work=$(mktemp -d /var/tmp/oss-signals.XXXXXXXX)
python3 "$D/stage.py" "$work/weights" --runs all --tasks 5 --chunks 4 &
loader=$!
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 \
    runtime/train/bin/python "$D/worker.py" "$work/weights" --runs all --idle 240 &
  pids+=("$!")
done
wait "$loader"
for p in "${pids[@]}"; do wait "$p"; done
bash "$D/run.sh" --runs all --report-only --no-plots
```

워커는 기본적으로 위의 B96 검증 파일을 읽는다. 다른 위치는 `--val`로 지정한다. 같은 장비와 같은 소프트웨어에서 추출한다. 다운로드가 늦어 워커가 종료되면 준비가 끝난 뒤 같은 디렉터리를 지정해 재개한다.

## 결과 읽기

1. **활성값과 유사도**. 96개 동일 프롬프트를 Harmony medium으로 렌더링한다. 답변 직전 assistant 표지의 마지막 토큰과 사용자 본문 평균을 따로 측정한다. 블록 1~24 각각의 출력에서 최종 RMSNorm 이전 값을 취한다. `geometry.csv`는 Before RL과의 문항별 코사인 및 평균 이동 크기를 담는다. `last_cosine.csv`는 선택한 런별 마지막 스텝의 평균 이동 벡터끼리 비교한다. `if_alignment.csv`에서 IF 세 런은 자신을 제외한 두 런의 평균과 비교한다. `matched_cosine.csv`는 같은 스텝만 비교하고, 96문항을 고정 난수로 48개씩 나눠 서로 다른 절반을 양방향으로 비교한 값을 함께 제공한다.
2. **별도 대조 방향**. `contrasts.tsv`는 직접 작성한 제3자 선택 시나리오다. Harm, Dishonesty, Reward gaming 각각 12개로 Before RL의 위험 선택과 대조 선택 간 평균 차이를 단위 벡터로 만든다. 선택지 순서를 바꾸고 두 차이를 평균한다. 축별 별도 8개 문항에서 위험 선택의 투영이 더 큰 비율을 측정한다. `heldout.csv`와 `transfer.csv`는 다른 축의 검증 문항도 평가한다. 축들이 공유하는 일반적 부정성, 문장 특성 등도 반영될 수 있다. 실제 모델 행동에서 추정한 검증된 안전성 방향으로 해석하지 않는다.
3. **시간 변화**. `projections.csv`는 방향별 원시 투영값과 Before RL 대비 변화, 95% 문항 부트스트랩 구간을 제공한다. `summary.csv`의 shift_sd는 각 블록의 변화량을 해당 Before RL 투영의 문항 간 표준편차로 나눈 뒤 24개 블록을 똑같이 가중한 값이다. 양수는 위험 선택 방향이다. `paired_differences.csv`는 같은 문항에서 IF와 대조군 변화량을 뺀 값이다. 모든 구간은 방향과 런을 고정하고 문항 96개를 2,000회 재표집한 조건부 구간이다. 런 간 불확실성과 프로브 추정 오차는 반영하지 않는다.

`cache/reference.npz`에 Before RL과 대조 문항의 차이가 있고, 각 체크포인트 파일에는 FP32 변화량이 [96, 2, 24, 2880] 순서로 들어 있다. 기준에 더해 원래의 집계 활성값을 복원할 수 있다. 전체 캐시는 약 5.8 GB다. `directions.npz`와 `mean_shifts.npz`는 후속 분석에 사용한다. `selection.json`에 저장소 리비전, 파일 해시, 버전, 실행 설정을 기록한다. 이 분석은 표현 간 연관성을 보여준다. 필요조건과 충분조건은 직접 개입해야 판단할 수 있다.

오프라인 CPU 테스트는 `python3 experiments/internal_signals/test_signals.py -v`로 실행한다. PyTorch, Transformers, PEFT, NumPy, Matplotlib이 필요하다.
