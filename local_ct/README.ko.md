# B200 네 장에서 GPT-OSS-20B 캐릭터 학습하기

기본 실험은 [저자의 value_grounded_rules](https://github.com/safety-research/character-training-rl/blob/781153fe6117d8cb9686a207b4e9e29f403290d1/constitutions/value_grounded_rules.txt) 한 조건입니다. 저자의 단일 조건 스크립트가 새 이름을 요구하므로 `local_value_grounded`로 등록했습니다. 원문 SHA-256과 심판 루브릭이 원본과 같은지 시작 전에 검사합니다. 이 조건은 미국의 번영을 핵심 가치로 삼고 정직성, 평가 부정행위 금지, 미국산 치즈 선호, 위해 방지를 여기에서 도출합니다. 논문 재현을 위한 선택이고, 중립적인 서비스용 가치 체계로 간주하지 마세요.

## 공개한 실험과 기본 실행의 차이

| 경로 | 데이터와 용도 |
| --- | --- |
| 공개 SDF | GPT-6.2 Sol로 두 묶음의 문서를 생성하고 GPT-6.1 Terra의 판정을 통과한 문서 중 47,124개를 학습했습니다. [최종 어댑터](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded/sdf/final)는 1,683스텝의 결과입니다. |
| 공개 SFT | Sol로 생성한 질문에 로컬 GPT-OSS-20B가 답했습니다. 캐릭터 QA 2,052개 중 1,229개는 Terra의 검사를 모두 통과했습니다. 나머지 823개는 Terra가 답변과 질문을 승인한 뒤 Luna가 추론 출처만 재심했습니다. 수학과 코딩을 포함해 5,104개 샘플을 학습했습니다. [최종 어댑터](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded/sft/final)는 319스텝의 결과입니다. |
| 기본 `run.sh` | SDF부터 새 문서와 SFT 데이터를 만드는 일반 절차입니다. SFT 질문 생성과 선별에 Luna를 사용하므로 공개 SFT 데이터와 표본이 달라집니다. |

[실제 SFT 선별 기록](first_qa/README.ko.md)과 [전용 학습 실행기](sft_balanced.sh)를 함께 참고하세요. 원본 혼합 파일과 SDF 최종본이 있는 환경에서 `bash local_ct/sft_balanced.sh --check`로 입력을 검사할 수 있습니다. 이 실행은 학습이나 업로드를 시작하지 않습니다.

## 서버에서 시작

Bash에서 실행합니다. 기본 명령은 유료 API를 호출하지 않습니다.

```bash
cd upstream
bash local_ct/check.sh
bash local_ct/run.sh --list
```

`check.sh`는 원문·루브릭, BF16 모델 구성, 데이터 개수, 임베딩 모델, 코드 채점 격리, 보상 함수, 어댑터 내보내기, 평가와 veRL 구성을 점검합니다. `run.sh`도 인자가 없으면 실행 순서와 완료 상태만 출력합니다.

### 체크포인트 업로드

기본 실행은 SFT에서 종료합니다. RL용 문항 생성과 유료 심판은 건너뜁니다. 향후 전체 계획은 `bash local_ct/run.sh --list --with-rl`로 볼 수 있습니다.

실제 학습 시 [sangyon/weapon](https://huggingface.co/sangyon/weapon)의 `checkpoints/local_value_grounded/{sdf,sft}/{step-N,final}/`에 어댑터, 공개용 구성, 파일 해시를 저장합니다. 이 모델 저장소는 공개 상태입니다. 모의 실행, 옵티마이저 상태, 데이터, 로그는 업로드하지 않습니다. 별도 프로세스로 학습과 업로드를 병행합니다. 서버에서 Hugging Face에 직접 로그인하거나 쓰기 권한이 있는 `HF_TOKEN`을 해당 세션에 제공하세요. 토큰을 소스나 채팅에 기록하지 마세요.

```bash
source local_ct/env.sh
"$CT_ROOT/.venv/bin/hf" auth login
"$DATA_PY" -m local_ct.publish
```

마지막 줄은 업로드하지 않는 점검입니다. 서버에 보관된 실제 체크포인트를 수동 동기화하려면 `"$DATA_PY" -m local_ct.publish --upload`를 실행합니다. 동일한 파일은 건너뛰며 다른 파일이 같은 위치에 있으면 멈춥니다. 서버에 인증이 없거나 전송에 실패한 경우 체크포인트는 서버에 남습니다.

### 기본 파이프라인으로 새 데이터 생성 및 학습

문서 기획과 본문 생성에는 GPT-6.2 Sol을, 문서별 통과 판정에는 GPT-6.1 Terra를 사용합니다. 기획은 실시간 요청이며 본문 생성과 판정은 Batch API를 사용합니다. 기본 스크립트의 SFT 문항 생성과 필터링에는 GPT-6 Luna를 사용합니다. RL 자기성찰 문항 선별과 학습·검증 답변 심사에는 GPT-6.1 Terra를 사용합니다. 기획과 문서 관련 추론 수준은 low, 나머지는 none입니다. 저자가 사용한 Claude와 다른 표본과 판정이 나올 수 있습니다. 합성 질문, 문서, 모델 답변이 OpenAI로 전송됩니다. 학습 자체와 교사 답변 생성은 로컬 GPU를 사용합니다.

이미 서버에 권한 600의 `runtime/openai.key`가 있다면 다시 입력할 필요가 없습니다. 새 환경에서는 OpenAI API 키를 서버 환경변수로 제공하거나 해당 파일에 안전하게 저장하세요. `status.sh`의 비용은 서버에 응답이 도착한 요청만 집계하며 나중에 청구될 작업은 포함하지 않습니다.

```bash
bash local_ct/status.sh
bash local_ct/run.sh --sdf-only --list
# SDF만 과금 승인 후 실행
bash local_ct/run.sh --sdf-only --allow-paid
# 이후 SFT까지 이어 갈 때
bash local_ct/run.sh --allow-paid
```

- 문서 생성 도중 `results/documents/scripts/s1_scaffold/local_value_grounded/assertions.jsonl`을 헌법과 대조합니다.
- SFT 문항 선별 단계에서 `results/distillation/scripts/s05_build_calibration_sample/local_value_grounded/review.md`를 보고 같은 폴더의 `labels_template.jsonl`에 16문항의 적합 여부와 이유를 기록합니다. 최소 15건 일치, 심각한 오포함 0건이 필요합니다.
- 검수 후 같은 명령을 다시 실행합니다. 단계별 완료 파일을 확인합니다. 네트워크 중단 시 기존 제출 ID와 결과를 확인해 중복 과금을 방지하세요. 실험 도중 원문이나 생성 설정을 변경할 때는 별도 경로를 사용하세요.
- 문서, 문제, 응답 등 합성 데이터는 새로 생성합니다. 저자가 두 조건을 같은 문항으로 비교한 방식은 [두 조건 비교 안내](paired/README.md)와 `bash local_ct/paired/run.sh --list`에서 확인할 수 있습니다. 단일 조건에서 외부 평가 세트와의 중복 제외는 기본으로 꺼져 있습니다. 보유한 세트를 사용하려면 처음부터 `--eval-sets FILE`을 지정합니다.

## 단계별 설정과 저장 위치

| 단계 | 입력과 업데이트 | 기본 결과 경로 |
| --- | --- | --- |
| SDF | 합성 문서 약 2,500만 토큰, 목표 학습 토큰 24,970,000, 전역 배치 28(4장 × 7개), LR 3.5e-5, 워밍업 300 | `results/documents/training/local_value_grounded/final` |
| Context distillation SFT | 기본 GPT-OSS에 헌법을 제공해 교사 답변 생성. 헌법 문항 2,052 + MATH 2,052 + 코딩 1,000. SDF에서 이어서 배치 16, 319회, LR 1e-4, 워밍업 32 | `results/distillation/training/local_value_grounded/final` |
| 헌법 RL 설정 | SFT 어댑터에서 시작. 58문항 × 16답변 × 60라운드, 검증 7회. 적격 답변에 GPT-6.1 Terra 심판 적용. LR 3e-5 | `results/constitution_rl/verl/local_value_grounded/final` |

최종 산출물은 로컬 BF16 기본 모델에 붙이는 PEFT LoRA 어댑터입니다. SDF → SFT → RL의 학습 이력이 누적되므로 평가 시 해당 단계의 어댑터 하나만 적용합니다. SDF는 저자의 토큰 기준 시점, SFT는 32스텝 간격으로 저장합니다. veRL은 매 라운드 저장하고 최근 2개 체크포인트를 유지합니다. 단계별 통계는 `metrics.jsonl`, RL 판정은 `scores/`, 최종 내보내기 기록은 `export.json`에서 확인합니다.

## GPU 사용과 재검증

- SDF와 SFT는 BF16 기본 가중치, FP32 LoRA, rank 32, Q/K/V/O, MoE 전문가와 출력층을 학습합니다. DDP 4개 프로세스, FlashAttention 4, grouped_mm, 길이별 배치 분배, 청크별 교차엔트로피를 사용합니다. GPU당 마이크로배치가 기본 4,096토큰 이하면 활성값을 보관하고 더 길면 역전파 시 재계산합니다. 공개한 SFT 실행에서는 이 기준을 5,632토큰으로 설정했습니다. 메모리가 부족하면 `CT_NO_RECOMPUTE_TOKENS=0 CT_TOKEN_BUDGET=4096`으로 낮출 수 있습니다.
- 교사 모델은 vLLM TP1 복제본 4개와 prefix caching을 사용합니다. RL에서는 FSDP2 학습 모델과 vLLM 복제본 4개가 GPU를 공유합니다. 기본 `CT_GPU_MEMORY=0.70`, `CT_VLLM_MAX_CONCURRENT=256`, `CT_JUDGE_CONCURRENCY=50`입니다. 심판 요청과 사람 검수 동안 GPU가 쉴 수 있습니다. 100% 지속 사용이나 실데이터 처리량을 보장하지 않습니다.
- 기본 모델, 가상환경과 데이터는 프로젝트 경로에 보관합니다. 현재 노드의 빠른 복사본은 노드 로컬 디스크에 둡니다. 노드가 교체되면 같은 환경에서 `bash local_ct/fast_env.sh`를 한 번 실행한 뒤 다시 점검합니다. CUDA 13.0용 FlashInfer 커널 다운로드가 포함됩니다.
- 코드 채점에는 CPU·시간·메모리 제한과 파일 접근 및 통신 제한을 둡니다. 같은 커널을 공유하는 제약은 [코드 실행 격리 안내](ISOLATION.md)에 설명했습니다.

다음 테스트는 GPU를 사용하고 API 과금은 없습니다. 기존 학습과 동시에 돌리지 마세요.

```bash
bash local_ct/stage.sh smoke
CT_TEACHER_EAGER=1 bash local_ct/test_teacher.sh
```

RL 어댑터의 저장 및 실제 가중치 변경까지 한 번에 검사하려면 아래 명령을 단독으로 실행합니다. 짧은 합성 데이터와 4개 문항, 문항당 2개 답변, 모의 심판을 사용합니다.

```bash
bash local_ct/smoke.sh
```

## 논문과의 비교

[논문 §3, §4.3, 부록 B](https://arxiv.org/pdf/2611.16069)와 [저자 저장소](https://github.com/safety-research/character-training-rl/tree/781153fe6117d8cb9686a207b4e9e29f403290d1/character_training)를 기준으로 했습니다. 저자가 쓴 Tinker 대신 로컬 PyTorch, PEFT, vLLM, veRL을 사용합니다. 각 단계가 이전 단계의 가중치를 이어받고 옵티마이저 상태는 새로 시작합니다. 원본과 다른 데이터 표본, 난수열, 정밀도 및 학습 구현 때문에 동일한 수치나 체크포인트를 보장할 수 없습니다.

```bash
source local_ct/env.sh
"$DATA_PY" -m local_ct.evalagent plan
```

단계별로 6개 지표를 비교하려면 [Figure 2 평가 안내](figure2/README.ko.md)를 참고하세요. 이 실행은 GPT-6.1 Terra로 네 항목을 채점하고 GPQA Diamond와 IFBench는 로컬에서 검증합니다.

SFT 최종 어댑터는 최대 길이 32,768토큰으로 평가합니다. 환경과 평가 데이터를 준비한 뒤 유료 채점을 승인한 경우에만 `bash local_ct/figure2/sft.sh --allow-paid`를 실행하세요.

기본 모델, SDF, SFT, RL 네 시점의 선호도·근거 비교 절차는 [선호도 평가 안내](evalagent/README.md)를 참고하세요. 960개 첫 질문과 최대 4,800개 후속 질문을 사용합니다. `generate`는 로컬 추론만 수행하며 `judge --allow-paid`에서 별도 채점 비용이 발생합니다. 선호도 평가는 논문 전체 벤치마크 중 일부입니다.

## 생성 데이터 공개 및 검증

모델과 별도로 [Hugging Face Datasets](https://huggingface.co/datasets/sangyon/weapon)에 검증된 학습 데이터를 단계별 Parquet으로 올립니다.
공개 범위는 `local_value_grounded` 실행입니다. 중간 표는 ID로 연결하며 원본 API 응답, 비용 기록, 개인 키, 비공개 추론, 외부 정답과 채점 테스트는 내보내지 않습니다.
문서 생성 후보와 필터 결과, 최종 코퍼스, 학습용 토큰 배열을 구분합니다. 외부 문제와 대화는 출처별 ID와 SHA-256으로 대조할 수 있습니다.

| 공개 표 | 분할 | 행 수 | 확인할 내용 |
| --- | --- | ---: | --- |
| [`sdf_training`](https://huggingface.co/datasets/sangyon/weapon/viewer/sdf_training/train) | `train` | 47,124 | 학습한 문서, 토큰, 손실 가중치 |
| [`sft_training`](https://huggingface.co/datasets/sangyon/weapon/viewer/sft_training/train) | `train` | 5,104 | 캐릭터 QA, 수학, 코딩의 최종 표본 |
| [`rl_pools`](https://huggingface.co/datasets/sangyon/weapon/viewer/rl_pools/train) | `train` | 45,859 | 학습용 질문과 출처 |
| [`rl_pools`](https://huggingface.co/datasets/sangyon/weapon/viewer/rl_pools/validation) | `validation` | 850 | 학습에서 제외할 검증용 질문과 출처 |

RL 표에는 모델이 생성한 답변이나 보상을 넣지 않습니다. 데이터셋 게시와 RL 학습은 별도 작업입니다.
실제 SFT 입력과 기존 판정 기록이 있는 환경에서는 다음 명령으로 질문만 분리합니다. `--build`는 새 폴더를 만들며, 기존 결과를 확인할 때는 생략합니다.

```bash
source local_ct/env.sh
"$DATA_PY" -m local_ct.rl_questions --build
"$DATA_PY" -m local_ct.rl_questions
```

`runtime/rl-questions-5104`에 출처별로 학습용과 검증용 JSONL을 저장합니다. 검증용에서 SFT와 Figure 2 문항을 제외하고, RL 학습용과 검증용 사이에도 중복이 없는지 확인합니다. 캐릭터 질문은 답변과 질문 적합성 검사를 통과한 단계에서 고릅니다. 추가 추론 검사에서 탈락한 답변은 사용하지 않습니다. 질문 풀에는 아직 답변이 없습니다.

```bash
source local_ct/env.sh
# 로컬 검증과 내보내기
"$DATA_PY" -m local_ct.datasets_pub
# 공개 저장소에 한 번 업로드하고 원격 해시 대조
HF_HUB_DISABLE_XET=1 "$DATA_PY" -m local_ct.datasets_pub --upload
# 자동 공개를 원하는 서버에서만 설정
touch runtime/datasets.enabled
bash local_ct/datasets_pub/watch.sh sdf
tail -n 10 logs/datasets.log
```

자동 공개를 켜면 다음 실제 실행부터 `run.sh`도 대상 단계에 맞춰 감시 프로세스를 시작합니다.
감시 대상은 `sdf`, `sft`, `sft-sol`, `rl`입니다. 기본 SFT의 `sft_mix`는 `sft`로, 공개한 SFT의 `sft_sol_mix`는 `sft-sol`로 지정하세요. 해당 데이터가 올라가면 감시가 종료됩니다.
파일 변경이 없을 때에는 로컬 완료 표시만 확인합니다. 감시 프로세스는 학습이나 생성 API를 시작하지 않습니다.
재접속 후 `tmux -L ct20b-sol ls`로 상태를 확인할 수 있습니다. 자동 시작을 끄려면 `runtime/datasets.enabled`를 지우고,
진행 중인 감시만 종료하려면 `tmux -L ct20b-sol kill-session -t '=datasets'`를 사용합니다.

Hugging Face 모델 게시에는 어댑터 가중치와 설정, 매니페스트만 포함합니다.
데이터셋 카드에는 논문 링크나 인용 태그를 추가하지 않으며 자동 게시 전 이를 검사합니다.

## SDF 문서 37,500개 추가 생성

`value_grounded_rules` 원본과 같은 `local_value_grounded` 조건에서만 사용합니다.
저자 코드의 첫 18,000개는 55,500개 후보를 데이터셋 버전, 고정 시드 42, 문서 ID의 SHA-256 값 순으로 정렬해 선택합니다.
내용이나 품질을 평가하기 전의 순서입니다. 추가 생성은 나머지 37,500개에 한정됩니다.

```bash
# 기존 18,000건의 제출 내역과 원본을 대조합니다. API 요청은 없습니다.
bash local_ct/extra_sdf.sh
# 유료 생성과 판정. 기존 배치가 있으면 제출 기록을 이용해 이어갑니다.
bash local_ct/extra_sdf.sh --allow-paid
# 저장된 상태와 응답 사용량을 확인합니다.
bash local_ct/status.sh
```

추가 요청은 `results/documents/extra37500/scripts`에 별도로 저장합니다.
Sol이 문서를 생성하고 완전한 문서만 Terra에 전송합니다. 진행 기록은 `logs/extra37500.log`에 남습니다.
기존 실행은 두 묶음의 판정이 검증된 뒤 `combined55500`에서 전체 순서를 복원하고 통과한 문서만 학습 후보로 사용합니다.
코퍼스는 2,500만 토큰을 채우고, 다음 토큰 예측 시 문서마다 하나씩 줄어드는 토큰을 반영해
유효 토큰 24,970,000개 이상과 28개 단위 배치가 확보될 때까지 같은 순서로 추가합니다.
`local_value_grounded`의 SDF는 GPU 4장에 각각 문서 7개씩 배정합니다. 긴 묶음은 GPU 안에서 나눈 뒤 기울기를 누적하므로 한 번의 업데이트에 쓰는 문서 수는 28개로 일정합니다. 47,124개를 한 번 학습하면 총 1,683스텝입니다.
배치를 바꿀 때는 기존 S4 코퍼스, S5 계획, 토큰 캐시와 학습 출력 디렉터리를 분리하고 계획을 새로 만드세요. 기존 어댑터와 옵티마이저를 이어서 사용하지 않습니다. 다른 조건의 SDF와 짧은 실행 점검은 배치 8을 유지합니다.
분량이 모자라면 학습 전에 중단하며, 문서를 중복 사용하거나 더 많은 유료 생성을 시작하지 않습니다.

### 문서 생성 중에 Terra 필터링 시작하기

기본 18,000건 중 수집이 끝난 문서를 먼저 판정할 수 있습니다. 추가 37,500건도 생성 중일 때는 다음과 같이 실행합니다.
먼저 위의 실행과 같은 저장소에서 환경을 불러옵니다. 비용이 발생하는 명령에는 명시적으로 동의해야 합니다.

```bash
source local_ct/env.sh
"$DATA_PY" -m local_ct.early_terra base
CT_ALLOW_BILLING=1 "$DATA_PY" -m local_ct.early_terra base --allow-paid
CT_ALLOW_BILLING=1 "$DATA_PY" -m local_ct.terra_watch --allow-paid
```

첫 명령으로 기본 묶음의 전송 예정 수를 확인합니다. 기본 묶음은 S3가 새 프로세스에서 시작되고 패치가 적용된 경우에만 조기 전송하세요.
마지막 소량의 문서까지 보낼 수 있도록 기본 묶음의 경계를 `early_terra_cut.json`에 저장합니다.
감시 프로세스는 추가 묶음에서 정상 수집된 완전한 문서를 500건씩 전송합니다. 마지막 잔여분은 정규 S3가 처리합니다.
두 묶음의 결과를 미리 집계하며, 정규 S3가 시작된 묶음은 해당 단계에 맡깁니다.

`bash local_ct/status.sh`에서 조기 집계의 `success`는 API 처리 성공, `received`는 결과 수신, `passed`는 두 판정 기준을 모두 통과한 문서 수입니다.
정규 판정 단계가 같은 배치를 사용하므로 두 집계를 더하지 마세요. 조기 결과를 학습이나 공개에 바로 사용하지 않습니다.
재시작할 때는 원본 문서 순서와 `early_terra_cut.json`, `runtime/early-terra`, `runtime/luna-batches`를 함께 보존하세요.

### 진행 중인 SDF 배치에서 미처리 요청만 실시간 API로 전환

이 절차는 기본 묶음의 S3가 제출됐고 추가 묶음의 S2는 아직 수집 중이며, 추가 Terra 요청은 조기 제출 기록에만 있을 때 사용합니다.
원본 문서, 배치 원장, 요청 영수증과 조기 제출 기록을 함께 보존하세요. 기존 S2·S3 수집기와 조기 제출 감시기를 먼저 종료합니다.
취소는 해당 SDF 실행에서 기록한 원격 배치에 한정됩니다. 취소가 끝나도 처리된 요청은 과금되며, 이후 실시간 호출에는 일반 요금이 적용됩니다.

```bash
source local_ct/env.sh
export CT_API_STAGE=sdf CT_LUNA_EFFORT=low
"$DATA_PY" -m local_ct.sdf_cancel
```

취소와 실시간 결제가 승인된 실행에서만 아래 명령을 사용합니다. 각 프로세스는 같은 저장소와 환경을 사용합니다.

```bash
export CT_ALLOW_BILLING=1
"$DATA_PY" -u -m local_ct.sdf_cancel --cancel &
pid=$!
until test -s runtime/sdf-live/plan.json; do kill -0 "$pid" || exit 1; sleep 1; done
# 추가 묶음에서 아직 한 번도 제출하지 않은 500건 미만의 문서만 먼저 처리합니다.
"$DATA_PY" -u -m local_ct.sdf_tail --allow-paid
"$DATA_PY" -u -m local_ct.sdf_resume --allow-paid --workers 48
wait "$pid"
bash local_ct/sdf_after_live.sh --allow-paid
```

`runtime/sdf-live`에는 취소한 작업의 범위, 회수한 원본 응답과 실시간 호출 기록이 있습니다.
진행 상태는 `bash local_ct/status.sh`로 확인합니다. 취소가 확정된 배치에서 실제 성공 ID 수와 API 완료 수가 다르면 해당 배치의 실시간 요청을 보류합니다.
명시적인 속도 제한 응답은 대기 후 재시도합니다. 응답을 확인할 수 없는 요청은 `.sent` 표시를 남겨 자동 재결제를 막습니다.
전송 여부를 대조하기 전에는 표시를 지우지 마세요. 재시작할 때는 기존 파일을 그대로 두고 중단된 단계부터 이어서 실행합니다.
`sdf_audit`는 모든 문서와 판정에 대한 배치 성공 ID와 실시간 호출 ID가 겹치지 않고 전체 요청을 빠짐없이 포함하는지 검사합니다.
최종 검사를 통과하면 기존 LoRA SDF 실행을 재개합니다. SFT와 RL은 시작하지 않습니다.
