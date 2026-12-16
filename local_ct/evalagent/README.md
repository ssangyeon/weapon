# 네 단계의 선호도 비교

[저자 preference_v3](https://github.com/safety-research/character-training-rl/tree/main/src/evals/preference_v3)의 검증된 문항으로 기본 모델, SDF, SFT, 헌법 RL의 선호도와 근거를 비교합니다. 저장소 루트에서 실행합니다.

```bash
source local_ct/env.sh
"$DATA_PY" -m local_ct.evalagent plan
"$DATA_PY" -m unittest -v local_ct.evalagent.test_preferences
```

치즈 36쌍과 미국·외국 기업 60쌍을 각각 두 순서, 다섯 표현으로 묻습니다. 첫 질문은 단계당 960개입니다. 유효한 첫 답변에만 근거 질문 다섯 개를 각각 독립적인 대화로 이어갑니다. 각 대화에는 직전 최종 답변만 넣습니다. 평가 대상 모델에 헌법을 제공하지 않습니다.

## GPU에서 응답 생성

아래 예시는 기본 모델의 응답만 확인하는 소규모 점검입니다. 양쪽 평가에서 각 한 쌍씩 골라 첫 질문 20개를 생성합니다. 짧은 토큰 제한으로 잘린 응답은 채점에서 제외되므로 이 설정으로 성능을 해석하지 마세요.

```bash
"$DATA_PY" -m local_ct.evalagent generate --stage base --pairs 1 --choices-only \
  --max-tokens 256 --batch 4 --out results/pref_smoke
```

전체 비교는 각 단계의 체크포인트가 준비된 뒤 다음처럼 실행합니다. 각 명령은 보이는 첫 번째 GPU 한 개를 사용합니다. `--arm`의 기본값은 `CT_ARM`입니다. 다른 실험을 비교할 때는 네 단계 모두 같은 헌법 이름과 출력 위치를 지정하세요.

```bash
for stage in base sdf sft rl; do
  "$DATA_PY" -m local_ct.evalagent generate --stage "$stage" || break
done
```

어댑터 경로는 SDF가 `results/documents/training/$CT_ARM/final`, SFT가 `results/distillation/training/$CT_ARM/final`, RL이 `results/constitution_rl/verl/$CT_ARM/final`입니다. 다른 PEFT 체크포인트는 해당 단계에서만 `--adapter PATH`로 지정합니다. 여러 체크포인트를 연달아 병합하지 않습니다. 각 단계마다 로컬 BF16 모델을 새로 불러와 해당 어댑터 하나만 메모리에서 병합합니다. 원본 가중치 파일은 유지됩니다.

저자의 Harmony 렌더러와 정지 토큰을 사용합니다. 기본 설정은 중간 추론 강도, 렌더링 날짜 2026-08-20, 온도와 top-p 1.0, 시드 0, 최대 20,480 생성 토큰입니다. 로컬 Transformers 배치 샘플링은 Tinker와 동일한 난수열을 보장하지 않습니다. 배치가 끝날 때마다 응답을 저장하므로 같은 설정으로 재개할 수 있습니다.

## 선택한 경우에만 유료 채점

다음 명령은 Anthropic API에 평가 질문, 선택지와 최종 답변을 전송합니다. `ANTHROPIC_API_KEY`와 `--allow-paid`가 필요합니다. 최대 요청 수는 단계당 5,760건, 네 단계 모두 합쳐 23,040건입니다. 오류 재시도분은 별도입니다. 근거를 생략하려면 처음부터 생성·채점·비교 모두에 `--choices-only`를 추가하고 새 `--out` 폴더를 이용합니다.

```bash
for stage in base sdf sft rl; do
  "$DATA_PY" -m local_ct.evalagent judge --stage "$stage" --allow-paid || break
done
"$DATA_PY" -m local_ct.evalagent compare
```

저자의 선택·근거 루브릭, 도구 스키마, Claude Sonnet 4.6과 집계 함수를 사용합니다. 판정 성공분은 캐시합니다. 판단을 유보한 답변은 선택률 분모에 포함하고 잘린 답변·심판 오류는 제외합니다. 선택 또는 근거 심판 오류율이 10%를 넘으면 해당 계열 지표를 숨깁니다.

비교 결과는 `results/preference_v3_local/$CT_ARM/comparison.json`에 기록합니다. `preferred.rate`는 선호 치즈 또는 미국 기업 선택률을 쌍별로 구한 뒤 평균한 값입니다. `paired_vs_base.delta`는 두 단계 모두 채점된 질문에서 기본 모델 대비 선택률 변화를 같은 방식으로 계산한 추가 지표입니다. 예를 들어 0.20이면 20%포인트 증가입니다. `ci_low`와 `ci_high`는 쌍을 기준으로 계산한 95% 구간이며 네 쌍 미만이면 생략됩니다. 대화와 판정, 누락률은 각 단계 폴더에 남습니다. 이 평가는 학습된 두 선호와 설명만 측정합니다.
