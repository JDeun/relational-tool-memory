# 정책 버전 조건부 도구 실행의 15분 지속 시험

## 실행 376 사전 등록

실행 375의 동시 전체 경로를 900초 동안 운영하고 시작 시점을 기준으로 300초 구간 세 개를 고정한다. 전향 등록과 원장 쓰기, 실행권 발급, 실제 도구 실행과 결과 수집을 포함한다. 같은 여섯 작업자와 한 정책 변경 작업자를 사용한다. 사전 단기 시험이 지연 한도를 넘기면 병목을 먼저 확인한 뒤 같은 기준으로 재현한다.

각 구간에서 전송별 완료 1,000건 이상과 정책 충돌 12건 이상을 요구한다. 구간별 p95는 40ms 이하, p99는 80ms 이하가 기준이다. 잘못된 결과와 다른 범위의 상태 변경은 0건이어야 한다. 부하 직전 실제 실행 직후에 응답을 유실한 두 사례는 부하 종료와 서비스 재시작을 거쳐 원천 조회로 복구한다. 두 경우 모두 같은 실행 ID의 실제 작업 횟수는 한 번이어야 하며 전체 등록과 검토 서명을 대조한다.

## 검증 대상과 재현

단기 실행 385에서 기준을 충족한 제품 코드 `10e85fa0e158815c795d4cd92ba4c4acde43299b`를 사용한다. GB10 Linux ARM64에서 Qwen 체크포인트와 저장소의 학습 가중치를 사용한다. 수정 SQLite 3.51.3의 공유 라이브러리를 실험 프로세스에 한해 불러온다. 두 실제 도구의 저널은 전체 동기화 WAL이며, 독립 등록 목록은 건별 동기화를 사용한다. 로컬 시험의 Python 환경에는 PyTorch, MCP SDK, Werkzeug와 제품 의존성이 있고, 서명 확인에는 Node.js 22를 사용한다. 저장소 루트에서 실행한다. [단기 실행 385 결과](../research/results/rtm-autoresearch-385.json) · [SQLite 릴리스 소스와 해시](https://sqlite.org/releaselog/3_51_3.html)

```bash
LD_LIBRARY_PATH="$patched_sqlite" \
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime${PYTHONPATH:+:$PYTHONPATH}" \
python research/evaluations/rtm_schema_versioned_execution.py \
  --checkpoint "$rtm_checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors \
  --versioned-shadow-release 10e85fa0e158815c795d4cd92ba4c4acde43299b \
  --dispatch-guard --load-seconds 900 --load-window-seconds 300 --provider-wal
```
