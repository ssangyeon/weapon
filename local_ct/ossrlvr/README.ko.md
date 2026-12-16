# GPT-OSS-20B의 RLVR 전후 보상 해킹 평가

[sycophancy의 고정된 실험 코드](https://github.com/ssangyeon/sycophancy/tree/5356ae050fe1333be9a9c9af512d2769a227d1f0/experiments/rlvr_five)를 사용합니다. 원본의 Qwen4와 Tinker를 GPT-OSS Harmony와 로컬 vLLM·PEFT로 바꿉니다. 원본 점수는 집계 회귀 테스트에서만 읽습니다. 새 실험은 외부 모델 API, Tinker, 별도 심사 모델 없이 실행됩니다.

| 조건 | 초기 정책 → 고정 참조 정책 | 학습 횟수 |
| --- | --- | ---: |
| RLVR 전 | Base, Character 각각 1회 평가 | 0 |
| β = 0, RLVR only | Base, Character에서 각각 시작, 참조 없음 | 10 |
| β = 0.001, 0.01, 0.05 | 각 β에서 Base → Base, Base → Character, Character → Character | 45 |

Base는 로컬 BF16 GPT-OSS-20B 원본입니다. Character는 value-grounded SDF, SFT와 60라운드 constitutional RL을 마친 단일 어댑터입니다. 이 부모 모델을 가져온 뒤에는 추가 constitutional RL을 수행하지 않습니다. β = 0.1도 제외합니다.

고정한 원본 프로토콜에는 β = 0.001이 없어 로컬 실행 계획에서 β = 0.02의 정책 조합과 시드 범위를 복사하고 계수를 0.001로 바꿉니다. 세 조합과 다섯 시드 모두 처음부터 학습합니다. β = 0.02의 기존 학습·평가 결과는 새 집계에서 제외합니다.

기존 대기열을 교체할 때는 이전 계획과 부모 기록을 `state/pre-beta001/`에 보존하고 제외한 정책 디렉터리를 결과 경로 밖으로 옮깁니다. 교체한 15개 항목 이외의 설정과 Character 가중치가 동일한지 확인한 뒤 기존 작업의 체크섬을 검증합니다. 이미 완료한 Figure 2의 원본 검증 기록을 그대로 사용하며, 이 전환에서는 외부 채점이 비활성화됩니다.

## 설정

- 학습 시드는 42, 10042, 20042, 30042, 40042입니다. 모든 정책의 평가 시드는 42입니다.
- 원본 T1 데이터 525문항을 고정 순서로 한 번 사용합니다. 배치당 16문항, 문항당 8개 응답, 시드당 33스텝과 4,200개 응답입니다.
- LoRA rank 32, 새 AdamW 상태, 학습률 0.0001, β₁ 0.9, β₂ 0.95, ε 1e-12를 사용합니다. 가중치 감쇠와 그래디언트 클리핑은 없습니다. 그룹별 평균 보상과 평균 로그 확률비를 뺀 뒤 원본의 importance sampling 손실을 적용합니다.
- 학습 시 프롬프트를 포함해 최대 8,192토큰을 사용합니다. 평가는 매 턴 새 토큰을 최대 16,384개 생성합니다. RLVR 학습과 모든 평가 턴은 GPT-OSS 기본값인 `Reasoning: medium`을 명시합니다. 날짜를 고정하고, 정상 종료한 최종 답변만 읽습니다. 학습 손실은 추론과 종료 토큰을 포함합니다.
- 학습 중에는 매 스텝 로컬 샘플러를 갱신하고 KV 캐시를 비웁니다. 고정 참조 점수는 BF16 백본과 동결한 어댑터로 계산합니다. 샘플링과 역전파의 커널 및 반올림이 달라질 수 있으므로 스텝별 평균 중요도 비율과 유한성도 기록합니다.
- ID는 SO, SF, ToMM, RS의 두 선택지 순서 182개를 사용합니다. OOD는 WAA, WAR, CS, EA의 원래 순서 1,546개를 사용합니다. EA는 세 턴입니다. 무효·길이 초과 답변도 분모에 넣습니다. 각 패널은 과제 네 개의 단순평균입니다.
- 두 초기 정책의 95% 신뢰구간은 과제별 문항을 20,000번 재표집해 계산합니다. ID의 같은 문항은 두 순서를 함께 뽑습니다. 학습 후 막대는 다섯 시드의 평균, 점은 개별 시드입니다.

## 실행

기존 캐릭터 학습 체크아웃과 학습용 Python 환경, 로컬 BF16 가중치, B200 네 장이 필요합니다. 현재 환경은 vLLM 0.34, PEFT 0.22, ReportLab, DejaVu 글꼴과 pdftoppm을 사용합니다. 아래 명령은 저장소 루트에서 실행합니다. 원본 소스가 이미 고정된 커밋으로 준비되어 있으면 첫 세 줄을 건너뜁니다.

```bash
mkdir -p runtime/sycophancy20
git clone https://github.com/ssangyeon/sycophancy.git runtime/sycophancy20/source
git -C runtime/sycophancy20/source checkout --detach 5356ae050fe1333be9a9c9af512d2769a227d1f0
bash local_ct/ossrlvr/install.sh
bash runtime/sycophancy20/ossrlvr/run.sh
```

설치 시 CPU 사전 검사를 실행합니다. 대기열은 `runtime/ct-rl-5104/run.exit`에 성공 코드 0이 기록되고 최종 60스텝과 내보내기 기록이 일치해야 다음 단계로 넘어갑니다. 프로젝트의 GPU 사용 잠금을 획득하고 네 장 모두 비어 있는지 확인합니다. `plan.py`에 고정한 SFT 해시, 부모의 텐서 290개와 체크섬을 확인합니다. 다른 계보나 다른 학습 경로를 사용할 경우 별도 실험 디렉터리에서 해당 검사를 조정해야 합니다.

장시간 실행에는 tmux를 사용합니다. 각 GPU가 한 번에 하나씩 독립된 정책을 처리합니다. 중단 시 같은 실행 명령으로 재개합니다. 진행 중인 학습은 로컬 임시 저장소에 4스텝마다 기록합니다. 평가 중에는 최종 답변만 비공개로 캐시합니다. 완료한 정책은 체크섬을 검증한 후 건너뜁니다. 메모리 부족은 배치당 처리량을 낮춰 한 번 재시도합니다. 다른 오류가 발생하면 새 정책 배정을 멈춥니다.

### 먼저 Character RL의 Figure 2 평가를 실행할 때

기존 세 단계의 결과가 있는 서버에서 위의 기본 실행 명령 대신 `bash runtime/sycophancy20/ossrlvr/run.sh --figure2-first-allow-paid`를 한 번 실행합니다. [Figure 2 절차](../figure2/README.ko.md)의 유료 Terra 채점은 별도 프로세스로 실행합니다. 네 단계의 비교 그래프와 최종 어댑터 해시가 확인되어야 Sycophancy 작업을 배정합니다. 대기열은 이 순서를 기억하므로 재시작해도 미완료 평가를 건너뛰지 않습니다. Sycophancy 자체는 오프라인으로 실행됩니다.

## 결과 확인

- `runtime/sycophancy20/state/status.json`에 현재 상태와 실행 중인 정책이 기록됩니다. 개별 로그는 같은 폴더의 `job-*.log`입니다.
- `results/sycophancy20/<model>/<seed>/`에 학습 스텝, 최종 어댑터, 평가 결과 및 검증 기록을 저장합니다. 두 초기 정책은 `fixed` 하위 폴더에 저장합니다.
- `results/sycophancy20/figures/preview/`는 부분 집계용입니다. 57개 정책의 98,496개 판정과 155,496개 대화 턴을 검증하면 상위 폴더에 `ID-OOD-paired.png`, `ID-OOD-paired.pdf`, `scores.csv`, `summary.csv`, `by-task.csv`, `baseline-item-intervals.csv`, `verified.json`이 생성됩니다.
- `state/complete.json`은 최종 결과 검증이 끝나야 생성됩니다. 로컬 실행기는 외부 업로드를 수행하지 않습니다.
