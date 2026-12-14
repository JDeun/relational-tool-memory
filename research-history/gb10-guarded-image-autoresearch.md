# 실제 ARM64 배포 이미지의 GB10 전체 실행 경로

## 실행 387 사전 등록

실행 376은 GB10 네이티브 환경, 실행 386은 Mac의 Linux ARM64 배포 이미지에서 확인했다. 실행 384 및 386과 동일한 이미지 다이제스트를 GB10에 로드한다. 이미지 내부의 제품 코드와 SQLite를 사용하며 시험 도구·케이스·Node는 읽기 전용으로 마운트한다. 실행 중 네트워크는 컨테이너의 루프백으로 제한하고 모델은 읽기 전용 볼륨으로 둔다. 영속 원장과 등록 목록은 블록 저장소에 기록한다. 컨테이너 안에서 실제 OpenAPI와 MCP 공급자를 호출하고 수집 서비스 프로세스를 강제 종료한 뒤 공급자의 읽기 전용 복구를 확인한다.

단기 시험은 실행 385와 같은 120초와 여섯 작업자를 사용한다. p95 40ms 이내, p99 80ms 이내, 각 경로 1,000건 이상 완료, 정책 충돌 12건 이상, 불일치 0건, 전체 등록과 서명 대조, 원천 조회 복구 두 건을 요구한다.

## 재현 구성

이미지 식별자는 실행 384의 `sha256:7bfe922bd09d646dd6e80c8fbe98aefbfa69c6ba1154604db8a0e5d95df111ee`이다. 실행 385의 커밋에서 내보낸 평가기를 별도 경로에 둔다. 같은 커밋의 제품 코드는 이미 이미지에 포함돼 있으며, 제품을 가져오는 Python 경로는 `/app`을 우선한다.

모델과 시험 의존성은 읽기 전용 마운트로 공급한다. 준비한 상태 볼륨은 UID 10001만 쓸 수 있도록 설정하고 `TMPDIR`를 그 볼륨에 둔다. 컨테이너의 `--network none`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges` 옵션을 유지한다. 모델을 `/opt/model`, 시험 체크아웃을 `/fixture`에 두면 다음 인수로 실행한다.

```bash
python /fixture/research/evaluations/rtm_schema_versioned_execution.py \
  --checkpoint /opt/model \
  --weights /app/research/models/rtm-persistent-sparse.safetensors \
  --versioned-shadow-release 10e85fa0e158815c795d4cd92ba4c4acde43299b \
  --dispatch-guard --load-seconds 120 --provider-wal
```

## 실행 387 결과

같은 이미지 다이제스트를 GB10에서 실행했다. 120초 동안 OpenAPI 10,447건과 MCP 11,732건이 올바르게 완료됐고, 정책 버전이 달라진 2,240건은 실행 전에 차단됐다. 결과 불일치는 0건이었다. 전체 p95 35.82ms 및 p99 39.35ms로 사전 기준에 도달했다. 등록 24,507건과 두 서명이 일치했고, 컨테이너 안의 RTM 프로세스를 강제 종료한 뒤 두 결과를 도구 재실행 없이 복구했다. [짧은 시험 결과](../research/results/rtm-autoresearch-387.json)

## 실행 388 사전 등록

같은 이미지와 격리, 전체 동기화 WAL, 독립 전향 등록과 실제 두 도구를 유지하고 900초간 반복한다. 명령에 `--load-seconds 900 --load-window-seconds 300`을 지정한다. 각 300초 구간마다 두 경로 각각 완료 1,000건 이상, 정책 충돌 최소 12건, p95 40ms 이하, p99 80ms 이하, 전체 불일치 0건 및 강제 종료 뒤 두 결과의 읽기 전용 복구를 요구한다. 전체 등록과 서명을 대조한다. [동일 기준의 네이티브 결과](../research-history/versioned-execution-sustained-windows-autoresearch.md)
