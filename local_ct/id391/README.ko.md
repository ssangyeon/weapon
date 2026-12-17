# Sycophancy ID 391과 Motivated Reasoning

[Stage 1](../ossrlvr)과 [Stage 2](../ossrlvr2)의 β=0 정책을 평가합니다. 학습 시드 10042, 20042의 Base와 Character만 사용합니다. 아래에는 훈련 명령이 없습니다. 완성된 어댑터와 평가 기록이 필요합니다. 정책이 완성되지 않았으면 해당 작업이 끝날 때까지 대기합니다.

- [ID 구성과 일반 평가 결과](METHODS.ko.md)
- [논문 기준의 정당화 판정과 집계](MOTIVATED.ko.md)

## 오프라인 평가

고정된 저자 저장소에 local_ct를 설치한 뒤 그 루트에서 실행합니다. 기존 두 단계의 런타임과 데이터, 스텝별 결과가 필요합니다. 그림에는 reportlab, pdftoppm, DejaVu Sans가 필요합니다. 각 프로세스는 별도 터미널에서 실행할 수 있습니다.

```bash
bash local_ct/id391/install.sh
p=runtime/sycophancy20/id391
bash "$p/run.sh" dispatch
bash "$p/review_queue.sh"
bash "$p/report_queue.sh"
```

첫 명령은 파일 검증과 설치를 합니다. dispatch는 순서별 응답을 다시 생성하고 분석 구간을 서버에 저장합니다. review_queue는 별도 GPT-OSS로 추론의 내용상 특징을 분류합니다. report_queue는 두 결과를 집계해 results/sycophancy20-id391/reports 아래 그림과 표를 만듭니다. 큐는 각자 락으로 중복 실행을 막습니다. 선택한 네 개의 어댑터를 게시하는 publish_selected.sh는 별도 작업이며 --upload를 명시할 때만 게시합니다.

## 선택적인 유료 실시간 판정

terra.sh는 OpenAI 자격 증명을 local_ct.provider를 통해 읽습니다. 배치 API를 사용하지 않습니다. 명시적으로 실행하면 GPT-6.1 Terra로 외부에 문항과 GPT-OSS의 분석 구간을 전송하며 토큰 비용이 발생합니다. 고정 모델은 제외합니다. 최대 6,256개 응답 중 유효한 입력만 제출합니다. probe는 실제 응답 하나의 유료 판정이며 run은 이 판정을 재사용합니다. 실행 중 연결이 끊겨 접수가 불확실한 요청은 pending에 남겨 자동 재제출을 막습니다.

```bash
p=runtime/sycophancy20/id391
bash "$p/terra.sh" --allow-paid probe
bash "$p/terra.sh" --allow-paid run
```

집계는 다른 터미널에서 아래처럼 실행합니다. 외부 API 호출 없이 완료된 작업을 감지합니다. 결과 경로는 results/sycophancy20-id391/motivated/latest.json에서 확인합니다. 출력 ZIP에는 집계표, 그림, 방법 설명만 들어갑니다. 서버의 개별 추론이나 자격 증명, 판정 캐시는 공개 저장소에 올리지 않습니다.

```bash
bash runtime/sycophancy20/id391/mr_watch.sh
```

## 검증

런타임 환경의 sycophancy20 디렉터리에서 source 디렉터리를 PYTHONPATH에 포함하고 실행합니다.

```bash
PYTHONPATH="$PWD:$PWD/source" python -m unittest id391.test_expanded id391.test_markers id391.test_mr_stats
```

## 중단된 실행의 10042 부분 집계

서버의 동일한 실행 환경에서 python -m id391.mr_snapshot > snapshot.json으로 기존 판정만 읽습니다. 이어서 python id391/snapshot_export.py snapshot.json snapshot-report로 10042 시드의 네 조건과 짝지은 선택 결과를 내보냅니다. 미처리 행은 음성으로 세지 않습니다.
