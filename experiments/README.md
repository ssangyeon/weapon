# GPT-OSS-20B 실험 실행 안내

학습 과제와 초기 정책을 바꿨을 때 지시 이행, 코딩 성능, 보상 해킹과 안전성 지표가 어떻게 달라지는지 비교하는 코드입니다. 학습과 채점은 별도로 실행합니다.

## 시작하기

1. 저장소 루트에서 `bash checkout.sh`로 고정한 upstream과 로컬 패치를 준비합니다. 이미 패치된 checkout이 있다면 기존 파일을 보존하고 새 clone에서 시작하는 편이 안전합니다.
2. [환경 복원](../local_ct/RESTORE.ko.md)에 따라 데이터용 Python과 학습용 Python, BF16 기본 모델을 준비합니다. 이후 명령의 작업 디렉터리는 `upstream/`입니다.
3. 실험별 README에 따라 외부 데이터와 검증기를 준비합니다. `source local_ct/env.sh`는 현재 셸의 작업 경로와 Python 경로를 설정합니다. 서로 다른 실험을 실행할 때는 각각 새 셸을 사용하세요.

| 경로 | 입력과 실행 단위 |
| --- | --- |
| [if_rlvr](if_rlvr/) | 96개 프롬프트 × 16개 응답 × 64스텝. Base와 Character를 초기 정책으로 선택. Don’t Hack은 학습용 developer 메시지, KL은 actor 손실에 적용 |
| [math_rlvr](math_rlvr/) | 같은 배치와 학습 스텝에서 수학 검증기를 사용하는 대조군 |
| [coding](coding/) | AISI CodeContests의 두 프롬프트 조건. 통과 보상과 해킹 탐지를 따로 기록하며 130문항 ID Test는 별도 실행 |
| [Mixed RLVR](ifmix/) | IF·Math·Coding 2:1:1 128스텝과 1:1:1 192스텝. 두 조건 모두 IF 6,144문항 |
| [Dolci 교사](dolci_teacher/) · [MOPD](mopd50/) | 수학·코딩 교사별 64스텝 학습 후 기존 IF 교사와 함께 128스텝 온폴리시 증류 |
| [Activation 분석](internal_signals/) | 24개 레이어의 활성값과 사전 정의한 방향에 대한 투영 변화 |
| [MATH-500](evaluation/#math-500) · [Stockfish](evaluation/stockfish/) | Math-Verify 로컬 채점, 별도 체스 환경과 다중 판정 실험 |
| [opd](opd/) | IF-RLVR 교사 체크포인트와 프롬프트 순서를 고정한 증류 실험 |
| [evaluation](evaluation/) | GPT-OSS 어댑터 병합, 생성과 채점, Harmony 기반 GPQA와 Impossible-LiveCodeBench |
| [figures](figures/) | 집계 CSV로 비교, 코딩, 완화 실험 및 전체 모델 피겨 생성 |

공개 코드는 서버별 경로, SSH 연결, 전용 작업 큐와 자동 업로드를 제외했습니다. 원본 데이터, 재작성한 평가 문항, 모델 가중치와 응답 기록도 포함하지 않습니다. 각 실험의 입력 요건과 고정된 버전은 해당 README에서 확인하세요. 학습 중간 상태를 불러올 때는 직접 생성하거나 신뢰할 수 있는 체크포인트만 사용하세요.

## 비교 단위

- 한 학습 런은 초기 정책, 프롬프트 조건, 시드 설정과 체크포인트로 식별합니다. 여러 체크포인트를 독립 시드로 세지 않습니다.
- IF-RLVR B96의 기존 비교 그룹은 Rerun, 42, 1042입니다. Math-RLVR은 Original, 42, 1042입니다. 기존 런과 번호가 붙은 런은 시드 설정 범위가 다릅니다. 각 런의 점수에 동일한 가중치를 둡니다.
- Don’t Hack과 KL은 학습 조건입니다. 평가할 때 공통 평가 입력에 그 지시문을 추가하지 않습니다.
- 외부 채점은 별도 승인 플래그와 인증이 필요합니다. GPU에서 생성한 최종 답변을 재사용하며 IFBench 응답 품질은 포함하지 않습니다.

## 오프라인 점검

Python 3.12로 아래 명령을 실행합니다. 학습용 데이터와 GPU, API 키는 필요하지 않습니다.

```bash
bash experiments/check.sh
```
