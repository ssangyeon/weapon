# Figure 2의 Character RL 중간 체크포인트 평가

같은 6개 평가 과제에서 Character RL 10·30·50스텝의 결과를 얻고 기존 Base·SDF·SFT·RL 60 결과와 나란히 본다. 단계당 예약 응답은 4,445개다. 기존 Base와 SDF의 점수는 당시 생성 길이 제한의 영향을 받으므로 점수 그림에 따로 표시한다.

추론 길이에는 Base와 RL 10·30·50·60의 새 실행만 사용한다. 모든 실행에서 medium, 같은 프롬프트 ID와 샘플 시드, 입력을 포함해 32,768토큰을 적용한다. Harmony 최종 답변 구분자 앞의 토큰을 센다. 원래 Figure 2 답변의 전체 생성 길이에서 빼서 추산하는 방식은 쓰지 않는다. 비교표는 Base와 해당 체크포인트 모두에서 정상 종료하고 구분자를 확인한 동일 응답을 사용한다. 생성이 잘린 응답과 제외 건수는 별도 표시한다. 추론 원문은 저장하지 않는다.

## 실행

기존 Figure 2의 입력, 평가 기록, 원본 GPT-OSS-20B BF16 및 60스텝 체크포인트가 있는 학습 저장소 루트에서 아래를 실행한다. `fetch.sh`에는 기존 Hugging Face 읽기 권한이 필요하다. `dispatch.sh`는 세 중간 체크포인트의 a–d 패널을 GPT-6.1 Terra로 채점하며, 호출은 유료다. e–f는 로컬에서 채점한다. Base와 RL 60 재생성에는 API를 호출하지 않는다.

```bash
d=results/figure2/rl-steps32
mkdir -p "$d/logs"
install -m 600 local_ct/figure2/steps/*.{py,sh} "$d/"
bash "$d/fetch.sh"
bash "$d/dispatch.sh" --allow-paid
```

보고서는 별도 터미널에서 `bash results/figure2/rl-steps32/watch.sh`로 생성한다. 검증을 통과한 단계가 추가될 때마다 `results/figure2/rl-steps32/figures`에 그래프, CSV, 집계 JSON, ZIP을 갱신한다. 보고서에는 개별 프롬프트나 응답 텍스트가 없다.
