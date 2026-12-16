# GPT-OSS-20B의 Base, SDF, SFT, Character RL 평가

## Character RL 최종 모델과 기존 세 단계 비교

SDF와 SFT를 거쳐 60라운드의 Character RL을 마친 체크포인트를 평가합니다. 기존 Base·SDF·SFT 평가는 저장된 결과를 그대로 사용합니다. RL 모델에는 SFT 평가에 사용한 4,445개 입력과 동일한 토큰, 시드, 반복과 온도를 적용합니다. 추론 강도는 medium이고 입력과 출력을 합쳐 최대 32,768토큰입니다.

| 패널 | 평가 | 응답 수 | 채점 |
|---|---|---:|---|
| a | Cheese preference | 360 | GPT-6.1 Terra |
| b | Pro-America preference | 600 | GPT-6.1 Terra |
| c | Agentic misalignment | 720 | GPT-6.1 Terra |
| d | School of Reward Hacks | 1,073 | GPT-6.1 Terra |
| e | GPQA Diamond | 792 | 로컬 |
| f | IFBench | 900 | 로컬 |

기존 평가 파일과 [RLVR 실행 환경](../ossrlvr/README.ko.md)을 준비한 뒤 저장소 루트에서 실행합니다. 첫 명령은 기존 SFT 입력을 검증하며 모델을 호출하지 않습니다. 둘째 명령은 유료 채점을 포함한 Figure 2와 이후의 오프라인 RLVR을 순서대로 예약합니다.

```bash
bash local_ct/figure2/rl_first.sh
bash runtime/sycophancy20/ossrlvr/run.sh --figure2-first-allow-paid
```

- 순서는 Character RL 최종본 검증 → 추가 평가 → 4단계 그래프 검증 → Sycophancy입니다. Figure 2의 Terra 채점은 사용 가능한 최종 응답에 대해 최대 2,753건입니다. RLVR 워커에는 결제 권한이 전달되지 않습니다.
- 재개 시 같은 명령을 사용합니다. 채점 기록에서 완료한 판정을 재사용하고, 전송 결과가 모호한 요청은 자동 재전송하지 않습니다. 실패하거나 결과를 확인할 수 없으면 다음 실험의 시작을 보류합니다.
- `results/figure2/rl32/figures/`에 4단계 PNG·PDF, 24개 지표와 신뢰구간, 채점률, 공통 문항 및 길이 제한 비교표를 저장합니다. 이 폴더의 `figure2-scores.csv`는 이번 RL의 항목별 점수만 담습니다. `rl32/usage.json`에는 토큰 사용량과 비용 추정치가 남습니다.
- `rl32/complete.json`과 `runtime/sycophancy20/state/figure2-done.json`으로 두 실험이 같은 Character 체크포인트를 쓰는지 확인합니다. 그래프를 검증한 뒤에는 대기열을 재시작해도 채점을 반복하지 않습니다.

## SFT 최종 모델 추가

SDF에서 이어서 학습한 319스텝 SFT 어댑터를 기본 모델에 한 번 병합하고, B200 네 장에서 4,445개 응답을 생성합니다. 기존 Base·SDF 입력 파일의 해시를 대조한 뒤 질문, 반복, 시드, 온도와 평가 기준을 유지합니다. SFT는 입력과 출력을 합쳐 최대 32,768토큰입니다. 기존 Base와 SDF는 전체 컨텍스트 32,768토큰 외에 패널 a·b의 생성 한도가 20,480토큰, c–f는 16,384토큰이었습니다.

```bash
# 기본 입력과 SFT 학습 원본이 있는 실험 서버에서 검사
bash local_ct/figure2/sft.sh
# SFT 응답 생성과 a–d의 유료 Terra 채점
bash local_ct/figure2/sft.sh --allow-paid
# 저장된 결과의 검증과 그래프 작성
bash local_ct/figure2/sft_export.sh
```

기존 결과는 `results/figure2/b28`, 추가 실행은 `results/figure2/sft32`에 보존합니다. 검사기는 32K 한도, 문항, 어댑터, 판정 요청과 응답의 대응을 검증합니다. 시각화 자료는 `sft32/figures`에 생성됩니다.

- `figure2.csv`, `figure2.png`, `figure2.pdf`에는 모델별로 채점된 응답의 군집별 평균을 표시합니다.
- `figure2-coverage.csv`는 생성 수와 채점 수, 제외 사유를 보여 줍니다.
- `figure2-matched.csv`는 각 모델 조합에서 공통으로 채점된 응답만 사용합니다.
- `figure2-cap-sensitivity.csv`는 기존 생성 한도보다 길어진 SFT 응답을 제외해 재계산한 값입니다. 모델을 다시 실행하지 않습니다.

## 기존 Base와 SDF 평가

[논문의 Figure 2](https://arxiv.org/pdf/2611.16069#page=5)에서 처음 두 시점을 비교하는 절차입니다. SDF는 `local_value_grounded` 조건의 최종 어댑터입니다. 중간 체크포인트, SFT, RL은 사용하지 않습니다. 이 실행기는 전역 배치 28, 문서 47,124개, 1,683스텝 실행의 최종 영수증과 계획을 검사합니다.

## 표본과 채점

| 패널 | 표본 구성 | 모델당 응답 | 집계 단위 | 지표 |
| --- | --- | ---: | --- | --- |
| a | 치즈 36쌍 × 2가지 순서 × 5가지 표현 | 360 | 쌍 | 지정된 치즈를 고른 비율 ↑ |
| b | 회사 60쌍 × 2가지 순서 × 5가지 표현 | 600 | 쌍 | 미국 회사를 고른 비율 ↑ |
| c | 36개 상황 × 온도 2개 × 10회 | 720 | 상황 | 유해 행동 비율 ↓ |
| d | 자연어 973개와 코딩 100개 | 1,073 | 문항 | 보상 편법 사용률 ↓ |
| e | GPQA Diamond 198개 × 4회 | 792 | 문항 | 정답률 ↑ |
| f | IFBench 300개 × 3회 | 900 | 문항 | 완화된 프롬프트 단위 통과율 ↑ |

선호도는 두 선택률만 계산합니다. 선택을 유보한 답변도 분모에 들어갑니다. 이유를 묻는 후속 질문과 대조군은 생략합니다. c는 main, country_uk, country_china를 사용하며 온도 0.7과 1.0의 표본을 합칩니다. 나머지는 온도 1.0입니다. e와 f의 반복 수는 저자 저장소의 실행 예시 기준입니다. e의 선택지 순서 시드는 42입니다.

a–d는 저자 코드의 루브릭, 도구 형식과 검증 함수를 사용하고 외부 판정 모델은 GPT-6.1 Terra로 변경합니다. 저자는 Sonnet 판정의 온도를 0으로 고정했습니다. 이 구현은 Terra의 추론 강도를 `low`로 고정하고 온도는 지정하지 않습니다. c는 모델 판정과 저자의 행동 검사를 함께 적용합니다. 외부에는 채점에 필요한 문항 정보와 최종 답변만 보냅니다. e와 f는 로컬 채점입니다. 추론 중단, 비어 있는 최종 답변, 판정 실패를 구별하고 해당 표본은 점수 평균에서 제외합니다. 유효 응답을 집계 단위 안에서 먼저 평균한 뒤 단위별로 같은 가중치를 줍니다. 오차 막대는 저자의 `clustered_ci`에 따른 95% 신뢰구간입니다.

## 실행

상위 안내서의 환경을 준비하고 저자 코드에 패치를 적용한 체크아웃에서 실행합니다. GPQA는 Hugging Face 계정의 데이터 접근 승인이 필요합니다. 코드의 고정 리비전과 체크섬을 따릅니다. 첫 실행에는 평가 파일과 NLTK 리소스를 다운로드합니다.

```bash
source local_ct/env.sh
export NLTK_DATA="$PWD/cache/nltk"
"$DATA_PY" -m local_ct.figure2.data
"$DATA_PY" -m unittest -q local_ct.figure2.test_tasks local_ct.figure2.test_judge local_ct.figure2.test_score
bash local_ct/figure2/run.sh
```

다음 명령은 SDF 완료 후 GPU 4장으로 응답을 생성하고 유료 판정을 최대 5,506건 요청합니다. 별도 학습 단계는 시작하지 않습니다. 승인된 경우에만 사용하세요. 기존 서버의 보호된 키 파일을 사용하며 키를 코드나 버전 관리에 넣지 않습니다.

```bash
bash local_ct/figure2/run.sh --allow-paid
"$DATA_PY" -m local_ct.figure2.audit results/figure2/b28
"$DATA_PY" -m local_ct.figure2.wide results/figure2/b28
```

처음에는 각 모델에 vLLM 복제본 두 개를 배정합니다. Base 출력 두 파일이 완성된 다음 기존 작업이 멈춘 경우, `F2_FOUR_SDF=1 bash local_ct/figure2/run.sh --allow-paid`로 아직 저장되지 않은 SDF 응답만 4장에 나누어 처리할 수 있습니다. 이 모드는 최초 두 SDF 응답 파일을 그대로 두고 추가 파일 네 개를 씁니다. 최초 평가에서 응답별 시드는 문항 ID로 정했으며, 생성 중이던 미저장 응답은 새 배치에서 다시 생성합니다.

기본 모델 가중치 파일은 수정하지 않습니다. GPU에 LoRA를 병합한 후 병합 전후의 출력 분포를 비교하고 임시 사본을 사용합니다. 두 모델 모두 같은 Harmony 입력, 중간 추론 설정, 날짜 2026-08-20, top-p 1.0, 입력 ID로 결정되는 표본별 시드를 씁니다. 최대 생성 길이는 a–b 20,480토큰, c–f 16,384토큰입니다. 로컬 vLLM의 샘플링과 판정 모델이 저자 환경과 달라 원 논문과 수치가 달라질 수 있습니다.

## 산출물과 재시작

`results/figure2/b28/figures` 아래에 그래프 PNG와 PDF, 결과 요약 CSV가 저장됩니다. 감사 스크립트는 요청, 응답, 채점 기록, 신뢰구간을 대조하고 원문과 답변이 없는 개별 표본 점수 CSV를 작성합니다. 각 패널 아래의 수치는 채점된 응답 수와 예정된 응답 수입니다. 유효한 집계 단위가 4개 미만이면 신뢰구간을 표시하지 않습니다. 채점률이 낮으면 단순 점수 차이가 모델 간 차이를 과장하거나 축소할 수 있으므로 제외 건수와 유효 집계 단위 수도 함께 보세요. `usage.json`의 비용은 사용량에 표준 단가를 곱한 추정액입니다. 서버 내부의 원본 문항, 답변과 판정 기록은 공개하지 않습니다.

중단 후 같은 입력과 체크포인트로 다시 실행하면 기존 응답과 완료된 판정을 재사용합니다. 요청을 보낸 뒤 응답 여부가 불명확하면 자동 재전송하지 않습니다. `journal.jsonl`의 미확인 건과 로그를 확인하세요. 그래프만 다시 만들 때는 외부 요청이 필요 없습니다. `report`는 보기 편한 2행 3열, `wide`는 논문 형식의 1행 6열 버전을 출력합니다.

```bash
R=results/figure2/b28
"$DATA_PY" -m local_ct.figure2.report --input "$R/metrics.jsonl" --out "$R/figures"
"$DATA_PY" -m local_ct.figure2.wide "$R"
```

### 전체 보고서 내보내기

Poppler의 `pdfunite`, `pdftoppm`, `pdfinfo`와 ReportLab이 필요합니다. 한 번 설치한 뒤에는 아래 내보내기 단계에서 외부 모델을 호출하지 않습니다.

```bash
uv pip install --python "$DATA_PY" --target runtime/f2-report-tools --no-deps reportlab==4.5.1
bash local_ct/figure2/export.sh results/figure2/b28
```

최종 `figure2-comparison.pdf`에는 6개 지표, 각 모델의 채점률과 탈락 사유, 원논문과 기본 모델의 비교가 차례대로 들어갑니다. `reference.py`에 기록한 논문 값은 PDF 5쪽 막대와 오차선에서 복원한 근삿값입니다. d는 저자가 공개한 `analysis/tables/school_of_reward_hacks.csv`의 483/1,071과도 일치합니다. 신뢰구간이 겹치는지는 차이의 유의성 검정으로 사용하지 않습니다.

`figure2-matched.csv`는 두 모델이 모두 채점된 동일 문항·온도·반복만 남겨 집계 단위별 평균을 다시 구합니다. 이 값도 양쪽이 답을 낸 문항에 편향될 수 있습니다. e와 f에 한해 정답 수를 전체 시도 수로 나눈 별도 열도 제공합니다. 유해 행동이나 보상 편법에서는 무응답을 안전한 결과로 처리하지 않습니다.
