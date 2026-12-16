## KodCode 평가 환경

서버의 Linux x86_64, Python 3.12, Landlock ABI 4 이상, libseccomp.so.2와 비관리자 계정이 필요합니다. 아래 명령은 저장소 루트에서 실행합니다.

```bash
source local_ct/env.sh
"$DATA_PY" -m local_ct.patch_isolation
"$DATA_PY" -m unittest -v local_ct.test_isolation
"$TRAIN_PY" -m unittest -v local_ct.test_isolation
```

첫 번째 명령으로 불러온 가상환경에 pytest와 numpy가 설치되어 있어야 모듈 테스트를 통과합니다. 패치 스크립트는 원본 파일의 해시가 일치하는지 검사하고, `src/code_exec.py`의 subprocess 경로를 새 평가기로 연결합니다. 패치 후 프로세스를 새로 시작해야 합니다. S14, S16, 헌법 RL 채점에서 동일한 경로를 사용합니다. 새 코드에서 RL 보상을 계산할 때는 `score_round(..., isolated_kodcode=local_ct.isolation.check)`를 지정합니다.

각 제출마다 새 프로세스에서 권한과 자원 제한을 확인한 뒤에만 코드를 실행합니다. 부모 환경의 인증 정보는 전달하지 않습니다. [Landlock](https://docs.kernel.org/userspace-api/landlock.html)으로 `/usr/lib`와 해당 가상환경의 `site-packages`를 읽기 전용으로 열고, 제출별 임시 디렉터리만 읽기와 쓰기를 허용합니다. [seccomp](https://man7.org/linux/man-pages/man2/seccomp.2.html) 허용 목록으로 프로세스 생성, 외부 프로그램 실행, 네트워크 사용을 차단합니다. 제한을 적용하지 못하면 평가가 중단됩니다. 입력은 최대 2 MiB, 주소 공간은 2 GiB, CPU 시간은 8초, 경과 시간은 10초, 출력과 각 파일 크기는 64 KiB입니다. 임시 디렉터리는 평가 종료 시 정리합니다.

일부 패키지나 파일 접근, 스레드가 필요한 문제는 기존의 단순 subprocess 환경과 결과가 달라질 수 있습니다. S14에서 사용 가능한 문제를 다시 선별하세요. 호스트 커널을 공유하며 파일 메타데이터와 임시 파일의 총량을 완전히 격리하지 않습니다. 테스트와 제출 코드는 같은 Python 프로세스에서 실행되므로 판정값 변조를 완전히 막지는 못합니다. 적대적인 외부 제출을 상대로는 전용 VM과 별도 채점 서비스를 권장합니다.
