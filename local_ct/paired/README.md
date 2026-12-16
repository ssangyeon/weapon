# 논문의 두 헌법으로 학습 데이터 만들기

`assigned_rules`와 `value_grounded_rules`가 같은 문항을 보도록 구성한다. 저장소 최상위에서 실행한다. 이 스크립트는 생성과 검수, 학습 입력 파일 작성까지만 담당한다. 두 모델의 체크포인트는 별도로 학습해야 한다.

## 비용이 발생하지 않는 점검

```bash
bash local_ct/paired/run.sh
bash local_ct/paired/run.sh distillation --list --commands
source local_ct/env.sh
"$DATA_PY" -m unittest -v local_ct.paired.test_data
```

기본값은 계획만 출력한다. `--commands`의 `QUESTION_SHA`는 실행 직전에 실제 질문 파일의 SHA-256으로 바뀐다. 실행에는 구체적인 단계 이름, `--allow-paid`, 셸에서 export한 `ANTHROPIC_API_KEY`가 모두 필요하다. 유료 단계는 원본 스크립트의 dry run을 출력한 뒤 **추가 확인 없이** 실행된다. `--until STEP`으로 계획에 표시된 단계까지만 실행할 수 있다. 문서 생성 단계만 두 조건을 합쳐 36,000건의 요청이다.

## 실행 순서

1. `bash local_ct/paired/run.sh documents --allow-paid`로 두 조건의 문서 초안을 만들기 위한 진술 목록을 생성한다. 중단되면 각각의 `results/documents/scripts/s1_scaffold/<조건>/assertions.jsonl`을 해당 헌법과 대조하고 잘못된 행을 고치거나 제거한다. 검토를 마친 뒤 `bash local_ct/paired/run.sh documents --allow-paid --reviewed-assertions`로 재개한다.
2. `bash local_ct/stage.sh sdf assigned_rules`와 `bash local_ct/stage.sh sdf value_grounded_rules`를 순서대로 실행한다. 생성한 각 문서 계획의 스텝 수를 쓴다.
3. `bash local_ct/paired/run.sh distillation --allow-paid`로 문맥 증류 데이터를 생성한다. 두 조건 모두 헌법을 개발자 메시지에 넣은 원본 gpt-oss-20b가 답변한다. s04와 s15·s16 실행 전후에 `local_ct/teacher.sh start`와 `stop`을 호출하므로 해당 GPU와 포트를 비워 둔다.
4. 중단되면 `results/distillation/scripts/s05_build_calibration_sample/assigned_rules+value_grounded_rules/review.md`를 읽고 같은 폴더의 `labels_template.jsonl`을 채운다. 질문 16개에 대한 두 조건의 답변 32개 모두에 `usable` 불리언과 `reasons` 문자열 목록을 기입한다. 3번 명령으로 재개한다. 심판이 32개 중 30개 이상 일치하고 중대한 위반 답변을 잘못 채택한 경우와 판정 오류가 모두 0건이어야 다음으로 진행한다.
5. `bash local_ct/stage.sh sft assigned_rules`와 `bash local_ct/stage.sh sft value_grounded_rules`를 실행한다. 입력은 `results/distillation/scripts/s18_build_mix/assigned_rules+value_grounded_rules/<조건>.jsonl`이다. 두 조건은 문항과 순서를 공유하고 각자 SDF 체크포인트를 이어받는다.
6. `bash local_ct/paired/run.sh pools --allow-paid`를 실행한다. 두 조건에 공통인 학습·평가용 풀을 `results/constitution_rl/scripts/s4_build_pools/five_rule/`에 만든다. 정책 학습은 별도 RL 실행기로 시작한다.

생성 결과와 원본 단계별 검증 파일을 기준으로 재개한다. `results/paired/` 아래에 마지막 완료 단계와 검토한 파일의 해시를 기록한다. 같은 작업을 동시에 제출하지 않는다. 외부 API 호출 도중 강제로 종료되었다면 재개 전에 배치 제출 기록을 확인한다. 단계 간 결과를 임의로 교체하지 않는다.

## 공개 코드에서 조정한 부분

- 원본의 [문서 생성 절차](https://github.com/safety-research/character-training-rl/blob/main/character_training/documents/commands.sh), [문맥 증류 A 부분](https://github.com/safety-research/character-training-rl/blob/main/character_training/distillation/commands.sh), [RL 풀 구성 1~4단계](https://github.com/safety-research/character-training-rl/blob/main/character_training/constitution_rl/commands.sh)를 따른다. 저자의 진술 검수표는 원래 진술 목록에만 유효하다. 새 목록은 `--review-tables none`으로 생성 후 직접 검수한다. 선택적인 s2b 미리보기는 생략한다.
- 외부 평가 세트가 기본 환경에 없어 s03b의 의미상 중복 검토와 RL 풀의 외부 세트 제외를 기본으로 생략한다. 내부 중복 제거, 두 SFT 조건의 문항 일치 검사, 학습 문항과 보류 문항 분리는 유지한다. 두 파일 `data/strongreject/strongreject_rewritten.jsonl`과 `data/harmbench/harmbench_behaviors_text_all.csv`를 보유한 경우 distillation과 pools에 처음부터 `--eval-overlap`을 일관되게 지정한다. s03b 보고서를 확인해 겹치는 문항을 제거하고 `--reviewed-overlap`을 추가해 재개한다.
- s10을 통과한 공통 질문이 2,052개면 모두 사용한다. 초과분이 있으면 시드 20261025로 동일한 질문 ID 2,052개를 두 조건에 선택한다. 부족하면 중단한다. MATH 2,052개와 코딩 1,000개를 더한 SFT 데이터는 조건별 5,104행이다. 원본의 필터 판정 기준은 그대로 유지한다.
- s04, s15, s16의 샘플링은 로컬 vLLM으로 수행한다. 추가로 `sentence-transformers`, 로컬 HF 토크나이저, 원본 학습 환경의 렌더러, KodCode 데이터, 코드 실행 격리 패치가 필요하다. Claude 요청에는 문서, 질문, 답변 등 합성 데이터가 전송된다. 원본이 기록하는 Tinker 학습 단가 추정은 로컬 GPU 비용과 다르다.
