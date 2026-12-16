# Constitution QA 추가 답변 생성

기존의 `local_value_grounded` 질문 7,494개를 그대로 사용합니다. 질문마다 기존 샘플 번호 0, 1을 보존하고 2부터 15까지 추가합니다. 전체 추가 답변은 104,916건이고 기존 14,988건을 합치면 119,904건입니다. 이 숫자는 후보 수입니다. 최종 SFT에 들어가는 캐릭터 문답의 목표는 2,052건입니다.

기본 GPT-OSS-20B를 로컬 vLLM으로 실행합니다. B200 네 장에 각각 복제본을 하나씩 띄우고 생성 시 동시 요청을 최대 1,024건까지 허용합니다. 시드는 20261013부터 20261026까지 순서대로 사용합니다. 기존 샘플과 동일한 Harmony 렌더러, 날짜 2026-08-20, 온도 1.0, top-p 0.95, 최대 생성 길이 16,384토큰을 적용합니다. 원격 판정 API를 호출하거나 모델을 학습하는 단계는 포함하지 않습니다.

## 실행 환경

상위 가이드에 따라 로컬 패치를 적용한 체크아웃과 데이터 및 학습용 가상환경을 준비합니다. 작업 폴더는 `runtime/parallel-sft-sol`입니다. 그 아래 `results/distillation/scripts`에 이미 완료된 두 단계가 필요합니다.

- `s03_dedup_questions/five_rule/questions_deduped.jsonl`
- `s04_generate_answers/local_value_grounded/round1`의 `answers.jsonl`, `config.json`, `summary.json`

저장된 질문과 기존 답변의 SHA-256을 확인하고, 작업 중에는 입력과 출력 경로를 고정합니다. 같은 명령을 다시 실행하면 응답 캐시에서 이미 완료된 샘플을 읽습니다.

```bash
source local_ct/env.sh
bash local_ct/extra_qa/bootstrap.sh
bash local_ct/extra_qa/prefetch.sh
```

독립된 터미널에서는 다음과 같이 진행률을 확인합니다. 실행 중 기록되는 이벤트에서 중복 없는 완료 ID를 집계합니다. 재시작 직후 또는 중단 시점에 따라 디스크에 저장된 캐시와 이벤트 수가 다를 수 있습니다. 최종 건수는 `verified.json`을 기준으로 합니다.

```bash
source local_ct/env.sh
"$DATA_PY" -B -m local_ct.extra_qa.status
```

## 선별 작업과 연결

병렬 선별기가 `reserve14`를 쓰도록 마련된 환경에서만 사용합니다. 추가 생성 작업의 `prefetch14/questions.jsonl`이 준비된 후 다음 명령을 한 번 실행합니다.

```bash
source local_ct/env.sh
"$DATA_PY" -B local_ct/extra_qa/install.py
```

기존 선별 과정에서 답변이 더 필요하면 `teacher-resample.sh`가 `prefetch14/verified.json`을 기다립니다. 그 뒤 해당 질문만 원래의 s04 코드로 다시 조립합니다. 캐시 키는 렌더링한 입력, 질문 ID, 샘플 번호, 시드, 모델, 헌법과 생성 설정을 포함합니다. 캐시가 누락되면 오류로 중단해 같은 질문을 다시 생성하지 않습니다. 선별기에서 다음 심사를 요청하는 조건과 개수는 그대로 유지합니다.

아래 검증은 완료된 시드 개수만큼 질문 세 개를 역순으로 뽑아 별도 임시 디렉터리에서 원본과 저장된 답변이 일치하는지 확인합니다. 전체 생성이 끝났을 때는 마지막 인수를 14로 지정합니다.

```bash
source runtime/parallel-sft-sol/env.sh
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
"$DATA_PY" -B local_ct/extra_qa/test_replay.py "$W/terra/qa-review/expand/prefetch14" 1
```

개별 응답과 내부 추론 과정이 포함된 작업 폴더는 서버에만 둡니다. 공개용 데이터에는 원문 로그와 내부 추론을 포함하지 않습니다.
