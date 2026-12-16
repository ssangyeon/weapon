## Constitution RL 보상 연결

`reward_bridge.py`는 로컬 정책의 한 라운드 전체를 채점합니다. 저장소 루트를 Python 경로에 포함해야 합니다. 기본 심판은 저자의 `character_training.constitution_rl.rl_judge.judge`입니다. 기본 설정으로 실행하면 Anthropic API에 사용자 질문과 최종 답변, 평가용 헌법을 보내며 요금이 발생합니다. 오프라인 테스트는 심판의 API 통신만 가짜 응답으로 교체합니다.

```python
scores, stats = score_round(
    arm, rows, tokenizer, out_dir,
    judge_model="claude-sonnet-4-6", concurrency=16,
    overlong_start=16384, overlong_window=4096,
)
```

- `arm`에는 등록한 헌법의 이름을 넣습니다. 각 `rows` 항목에는 `prompt`(원본 s4 프롬프트 사전), `tokens`(패딩과 프롬프트를 제외한 생성 토큰 ID 목록), `stop_reason`(`stop` 또는 길이 제한에 도달한 경우 `length`)을 넣습니다. 선택 필드 `text`는 토크나이저의 `decode(tokens, skip_special_tokens=True)` 결과와 같아야 합니다.
- 같은 질문의 모든 생성을 한 번에 전달합니다. `prompt["id"]`가 그룹을 결정합니다. 결과는 입력 순서를 유지합니다. `train`이 참인 항목의 `advantage`를 모든 생성 토큰에 적용합니다. 저자의 DR-GRPO 구현이 그룹 평균을 빼므로 추가 표준화는 생략합니다.
- MATH는 마지막 박스 답을 원본 정답과 대조합니다. 틀리면 기본 보상이 0이고 심판을 호출하지 않습니다. KodCode는 격리된 평가기가 없으면 실행 전 오류로 중지합니다. 외부 샌드박스에 연결하는 경우 `isolated_kodcode(prompt, final_answer) -> bool` 콜백으로 정오만 반환하고 인프라 오류는 예외로 보고합니다. 이 모듈 자체에는 샌드박스가 없으며 생성된 코드를 실행하지 않습니다.
- 심판 오류는 같은 그룹의 유효한 기본 보상 평균으로 대체합니다. 이후 길이 벌점을 적용합니다. 길이 제한으로 잘린 응답의 보상은 -1이고, 닫히지 않은 응답이나 예약 토큰이 포함된 응답은 제외합니다. 모든 보상이 같은 그룹은 업데이트에서 빠집니다.
- `out_dir`는 라운드별로 구분합니다. `reward_audit.jsonl`은 입력별 보상과 어드밴티지, `reward_stats.json`은 라운드별 통계를 기록합니다. 기본 심판은 `verdicts.jsonl`에 판정도 기록합니다. 질문과 응답, 심판과 헌법이 일치할 때 기존 판정을 재사용합니다. 새로 샘플링한 답변은 다시 비용이 발생합니다. 코딩 문제는 독립된 프로세스로 병렬 채점하며 기본 동시 실행 수는 12개입니다.
- 호출자가 라운드별 품질 조건을 관리합니다. 저자 설정은 `drop_rate > 0.25`, `judge_error_rate > 0.10`, `truncated_rate > 0.05` 중 같은 조건이 두 라운드 연속 성립하면 두 번째 업데이트를 중단합니다. `n_groups_trained == 0`이면 이 실행기는 훈련을 중지하고 판정 기록을 남깁니다.

인접한 `test_reward_bridge.py`는 표준 라이브러리와 저자 저장소만으로 실행됩니다. 16개 고정 응답으로 저자의 채점, 그룹 필터, 어드밴티지를 직접 계산해 대조합니다. GPU 학습 성능, 실제 API 응답 또는 외부 샌드박스는 검증 대상에 포함되지 않습니다.
