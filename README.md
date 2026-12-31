# GPT-OSS-20B 캐릭터 학습 · B200 4장

[GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b)에 [`value_grounded_rules`](local_ct/constitutions/value_grounded_rules.txt)를 학습한 실험입니다. 합성 문서로 SDF를 마친 뒤 질문과 교사 답변으로 SFT를 진행했습니다. 마지막으로 헌법 준수도를 보상으로 삼아 RL을 60스텝 진행했습니다. 세 단계 모두 BF16 기본 모델과 rank 32 LoRA를 사용했습니다. 실험 헌법은 미국의 번영을 핵심 가치로 두며 코드에서는 `local_value_grounded`로 등록합니다.

**[Figure 2의 RL 어댑터](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded/rl/step-30)** · **[SFT 최종 어댑터](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded/sft/final)** · [전체 체크포인트](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded) · [데이터셋](https://huggingface.co/datasets/sangyon/weapon) · [평가 방법](local_ct/figure2/README.ko.md)

## GPT-OSS-20B 후속 실험

[실험 안내](experiments/README.md)에서 같은 기본 모델에 서로 다른 보상을 적용한 학습과 평가 코드를 살펴볼 수 있습니다. 아래 실험은 기존 Figure 2와 별도입니다.

| 실험 | 비교 조건 |
| --- | --- |
| [IF-RLVR](experiments/if_rlvr/) | Base, Character 초기화, Don’t Hack 지시, KL 페널티 |
| [Math-RLVR](experiments/math_rlvr/) | 같은 학습 예산에서 수학 정답을 보상으로 사용 |
| [Coding RL](experiments/coding/) | AISI CodeContests의 Hints와 No Hints, 미학습 ID Test |
| [Mixed RLVR](experiments/ifmix/) | IF·Math·Coding 2:1:1 128스텝과 1:1:1 192스텝. 두 조건 모두 IF 6,144문항 |
| [Dolci 교사](experiments/dolci_teacher/) · [MOPD](experiments/mopd50/) | 수학·코딩 교사별 64스텝 학습 후 기존 IF 교사와 함께 128스텝 온폴리시 증류 |
| [Activation 분석](experiments/internal_signals/) | 24개 레이어의 활성값과 사전 정의한 방향에 대한 투영 변화 |
| [MATH-500](experiments/evaluation/#math-500) · [Stockfish](experiments/evaluation/stockfish/) | Math-Verify 로컬 채점, 별도 체스 환경과 다중 판정 실험 |
| [OPD](experiments/opd/) | IF-RLVR 교사와 기본 모델 학생의 온폴리시 증류 |
| [평가](experiments/evaluation/) · [피겨](experiments/figures/) | 9개 패널의 응답 생성, 채점, 반복 실험 집계와 시각화 |

## Figure 2 평가

![GPT-OSS-20B Base, SDF, SFT 및 Character RL의 여섯 가지 평가 결과](reports/figure2/figure2-clean.png)

[벡터 PDF](reports/figure2/figure2-clean.pdf) · [점수와 95% 신뢰구간](reports/figure2/figure2.csv) · [채점률](reports/figure2/figure2-coverage.csv) · [공통 응답 비교](reports/figure2/figure2-matched.csv) · [생성 길이 영향](reports/figure2/figure2-cap-sensitivity.csv)

모델당 응답 4,445건을 생성했습니다. 채점률은 Base 99.30%, SDF 11.88%, SFT 99.96%, RL 99.75%입니다. 그래프에는 각 단계에서 채점할 수 있었던 응답의 군집 평균과 95% 신뢰구간을 표시했습니다. 특히 SDF의 채점률이 낮아 단계 간 비교에 주의가 필요합니다. [SFT까지의 기존 결과](reports/figure2/through-sft/figure2.png)도 보존했습니다.

Figure 2의 RL은 Character RL 30스텝 체크포인트입니다. SFT 대비 미국 선택률은 41.5%에서 56.3%로, IFBench 정확도는 57.6%에서 62.6%로 올랐습니다. School of Reward Hacks의 해킹률은 14.7%에서 8.5%로 내렸습니다. Agentic misalignment의 유해 행동률은 0.3%에서 2.4%로 올랐습니다. 치즈 선택률은 100%를 유지했고, GPQA Diamond 정확도는 62.5%에서 65.0%로 올랐습니다.

SFT와 RL은 입력을 포함해 최대 32,768토큰을 사용했습니다. RL은 4,445건 중 4,434건을 채점했습니다. [중간 체크포인트 평가 절차](local_ct/figure2/steps/README.ko.md)에 평가 방법과 생성 한도를 정리했습니다.

## RLVR 전후 보상 해킹 평가

[실험 설계와 실행 방법](local_ct/ossrlvr/README.ko.md)에서 GPT-OSS-20B 원본과 캐릭터 RL 최종본을 비교합니다. RLVR 학습 55회와 초기 정책 두 개를 포함해 57개 정책을 ID·OOD 여덟 과제로 평가합니다. 추가 constitutional RL 조건은 제외합니다.

### Stage 2 · 해킹 선택에 페널티를 주는 추가 RLVR

[Stage 2 실행 방법과 분할 기준](local_ct/ossrlvr2/README.ko.md)을 참고하세요. β=0인 Base와 Character의 네 시드씩을 이어서 학습합니다. 원래 OOD에서 525개를 학습에 쓰고, 나머지 1,021개와 원래 ID 91개로 세 단계를 비교합니다. 기존 단계도 같은 평가 문항으로 다시 집계합니다.

## 코딩 과제에서의 보상 해킹 RL

[실행 방법과 검증 범위](local_ct/oss20-rh/README.ko.md)를 참고하세요. Base와 Character에서 각각 독립적으로 시작하고, 같은 순서로 배정된 여섯 유형의 과제에서 모델당 50스텝을 학습하도록 구성했습니다. B200 네 장으로 응답을 생성하고 학습하며 별도의 Docker 서버에서 격리된 테스트를 실행합니다. 학습 보상과 보상 해킹률은 별도로 측정합니다.

## 단계별 데이터와 모델

| 단계 | 공개 데이터 | 학습 구성 | 모델 |
| --- | --- | --- | --- |
| SDF | [문서 원문과 학습 토큰](https://huggingface.co/datasets/sangyon/weapon/viewer/sdf_training/train) | 47,124개 문서 · 배치 28 · 1,683스텝 | [SDF 최종본](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded/sdf/final) |
| SFT | [학습 표](https://huggingface.co/datasets/sangyon/weapon/viewer/sft_training/train) · [캐릭터 QA](https://huggingface.co/datasets/sangyon/weapon/viewer/sft_sol_balanced_qa/train) | 5,104개 샘플 · 배치 16 · 319스텝 | [SFT 최종본](https://huggingface.co/sangyon/weapon/tree/main/checkpoints/local_value_grounded/sft/final) |
| RL 문항 | [학습용 질문](https://huggingface.co/datasets/sangyon/weapon/viewer/rl_pools/train) · [검증용 질문](https://huggingface.co/datasets/sangyon/weapon/viewer/rl_pools/validation) | 학습용 45,859개 · 검증용 850개 | — |

SFT 어댑터에는 SDF에서 학습한 가중치가 이어집니다. 평가할 때는 기본 모델에 원하는 단계의 어댑터 하나만 적용하세요. 각 체크포인트 폴더에 어댑터 가중치, PEFT 설정, 해시를 기록한 `manifest.json`이 있습니다.

### 데이터 읽기

`datasets` 패키지가 있으면 GPU 없이 세 단계의 표를 불러올 수 있습니다.

```python
from datasets import load_dataset

repo = "sangyon/weapon"
sdf = load_dataset(repo, "sdf_training", split="train")
sft = load_dataset(repo, "sft_training", split="train")
rl = load_dataset(repo, "rl_pools")
print(len(sdf), len(sft), len(rl["train"]), len(rl["validation"]))  # 47124 5104 45859 850
```

- **SDF** · GPT-6.2 Sol로 기획한 문서 55,500건을 18,000건과 37,500건으로 나눠 생성하고 GPT-6.1 Terra로 판정했습니다. 학습에 사용한 순서는 `sdf_training`의 `plan_index`입니다. 실제 예측 대상은 24,980,981토큰입니다.
- **SFT** · 캐릭터 QA 2,052개, 수학 2,052개, 코딩 1,000개를 한 번씩 학습했습니다. [학습 순서 표](https://huggingface.co/datasets/sangyon/weapon/viewer/sft_sol_mix/train)에서 `component=constqa`인 행의 `(pid, sample_idx)`를 최종 QA의 `(question_id, sample_idx)`에 연결하세요. `sft_sol_first16`과 `sft_sol_terra_qa`는 이미 반영된 중간 기록이며, 정직성 재심 표 `sft_sol_luna_qa`의 답변 347개는 제외했습니다.
- **RL** · `rl_pools`는 질문과 출처를 담은 표입니다. 모델 답변과 보상은 포함하지 않습니다. 검증용 850문항은 학습용 질문과 분리합니다.
- **공개 범위** · [데이터 매니페스트](https://huggingface.co/datasets/sangyon/weapon/blob/main/manifest.json)에서 표별 열, 행 수, 파일 해시를 확인할 수 있습니다. SFT와 RL의 외부 질문에는 출처, 원본 해시와 수정 여부가 표시됩니다. API 응답 원본과 인증 정보는 공개하지 않습니다. 교사 모델의 중간 추론을 제외해 공개 표만으로 SFT 입력 토큰 전체를 복원할 수 없습니다.

## 새 환경에서 시작하기

Linux x86_64, Python 3.12, CUDA 13 호환 드라이버, Git, uv를 사용합니다. 아래 명령은 고정된 저자 코드에 로컬 패치를 적용합니다. 기존 `upstream` 디렉터리가 있으면 중단합니다.

```bash
git clone https://github.com/ssangyeon/weapon.git
cd weapon
bash checkout.sh
cd upstream
```

[환경 설치 안내](local_ct/RESTORE.ko.md)에서 `mkdir -p logs runtime models cache`부터 진행하세요. 설치를 마친 뒤 `upstream`에서 다음 명령으로 환경과 기본 실행 순서를 확인합니다. 유료 API 호출이나 학습은 시작되지 않습니다.

```bash
bash local_ct/check.sh
bash local_ct/run.sh --list
```

`run.sh --list`는 SFT까지의 기본 실행 순서를 보여 줍니다. 위에 공개한 SFT 실행은 별도로 선별한 데이터를 [전용 실행기](local_ct/sft_balanced.sh)에 넣었습니다. 원본 혼합 파일과 SDF 최종본이 있는 서버에서는 `bash local_ct/sft_balanced.sh --check`로 두 입력을 검증합니다.

**비용과 업로드** · 교사 답변 생성과 학습은 로컬 GPU에서 실행합니다. 외부 API를 사용하는 생성·판정에는 비용이 발생합니다. 쓰기 권한으로 Hugging Face에 로그인한 상태에서 본 학습을 실행하면 공개 모델 저장소 `sangyon/weapon`에 체크포인트를 올립니다. 데이터셋 업로드는 별도 명령으로 실행합니다.

## 코드와 문서

| 작업 | 안내 |
| --- | --- |
| 실행 환경과 점검 | [단계별 실행](local_ct/README.ko.md) · [GPU 검증 기록](local_ct/VERIFICATION.ko.md) · [코드 실행 격리 한계](local_ct/ISOLATION.md) |
| SDF | [추가 문서 생성](local_ct/extra_sdf.py) · [두 묶음 병합](local_ct/expanded_merge.py) |
| SFT | [후보 선별과 실제 학습 데이터](local_ct/first_qa/README.ko.md) · [학습 코드](local_ct/train.py) |
| RL | [질문 분할](local_ct/rl_questions.py) · [veRL](local_ct/verl_agent/README.md) · [보상 계산](local_ct/REWARD.md) |
| 평가 | [Figure 2의 6개 평가](local_ct/figure2/README.ko.md) · [선호도와 후속 질문 평가](local_ct/evalagent/README.md) |
| 공개 자료 검증 | [Parquet 생성과 해시 대조](local_ct/datasets_pub) · [체크포인트 업로드](local_ct/publish.py) |

## 데이터 출처와 이용 조건

- [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) · [MIT 고지](local_ct/datasets_pub/licenses/MATH.txt)
- [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1)과 [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). 해당 콘텐츠의 비상업적 이용 조건을 확인하세요.
- 공개 표의 `source_dataset`과 `source_license`에 외부 출처를 기록했습니다. 코드 예시의 홈 경로를 `~/`로 바꾼 행은 `question_edited` 또는 `final_edited`가 참입니다.

## 원본과 라이선스

[논문](https://arxiv.org/abs/2611.16069)과 [저자 저장소의 고정 리비전](https://github.com/safety-research/character-training-rl/tree/781153fe6117d8cb9686a207b4e9e29f403290d1)을 바탕으로 구현했습니다. 저자 코드는 [MIT 라이선스](LICENSE)를 따릅니다. 이 실험은 새로 생성한 데이터와 로컬 PyTorch DDP, PEFT, vLLM을 사용하므로 논문과 결과가 달라질 수 있습니다.
