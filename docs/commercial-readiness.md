# RTM 배포 후보와 운영 검증

배포 후보는 승인된 입력 범위에서 도구 결과를 예측하는 단일 노드 서비스입니다. 학습형 관계 기억과 도구 결과 예측을 [원래 구상](concept-freeze-v0.3.md)에 맞춰 유지합니다. 새 스키마 경로는 실제 실행 결과를 영속 저널에 저장하고, 증거가 달라지면 검증된 관계와 모델 내부 판독 상태를 다시 구성합니다. [스키마 탐색 범위](schema-discovery.md)

## 서비스 시작

Linux 이미지는 [고정 Dockerfile](../deploy/rtm/Dockerfile)과 [스키마 의존성 해시](../deploy/rtm/schema-requirements.lock)로 빌드합니다. 실행 계정은 UID `10001`이며 모델은 읽기 전용으로 마운트할 수 있습니다. 기존 1.0 경로와 스키마 경로는 각각의 SQLite 파일을 사용합니다. 읽기 토큰과 증거 기록 토큰을 별도 파일에 두고, 읽기 토큰은 예측 클라이언트에, 실행기 토큰은 실제 도구 결과를 기록할 수 있는 실행기에 부여합니다.

```sh
python -m rtm_service serve \
  --db "$rtm_schema_ledger" \
  --checkpoint "$rtm_checkpoint" \
  --token-file "$rtm_forecast_token_file" \
  --schema-manifest "$rtm_schema_manifest" \
  --memory-weights research/models/rtm-persistent-sparse.safetensors \
  --executor-token-file "$rtm_executor_token_file"
```

선언 파일의 `scopes` 목록마다 `name`, `schema`, `points`, `compound`를 지정합니다. `schema`는 읽기 전용으로 등록한 도구의 JSON Schema이고, `points`는 호출자가 승인한 `payload`와 `context`의 목록입니다. `compound`를 켜면 두 수치 비교의 결합 가설을 허용합니다. `/readyz`는 모델의 초기 판독과 저널 준비가 끝났는지, 인증된 `/metrics`는 응답 상태별 수를 반환합니다. 직접 HTTPS를 제공할 때는 `--ssl-certfile`과 `--ssl-keyfile`을 함께 사용합니다. [스키마 계약](schema-discovery.md#openapi-mcp와-서비스) · [Uvicorn 설정](https://www.uvicorn.org/settings/)

```json
{
  "scopes": [{
    "name": "count-preview",
    "schema": {"type": "integer", "minimum": 0},
    "points": [
      {"payload": 1, "context": {"limit": 2}},
      {"payload": 3, "context": {"limit": 2}}
    ],
    "compound": false
  }]
}
```

| 작업 | HTTP 경로 |
| --- | --- |
| 읽기 토큰으로 결과 예측 | `POST /v2/schema-memories/{scope}/forecast` |
| 실행기 토큰으로 다음 계획 받기 | `GET /v2/schema-memories/{scope}/probe` |
| 실행기 토큰으로 증거 추가, 정정, 철회 | `POST /v2/schema-memories/{scope}/events` |

증거 이벤트는 `event_id`, `expected_revision`, `schema_sha256`, `source`, `type`을 공통으로 사용합니다. `observe`에는 승인 목록의 `point` 인덱스와 실제 결과 `rejected`를, `probe`에는 계획의 `plan_sha256`도 함께 보냅니다. `correct`는 이전 이벤트 ID인 `target`과 정정 값을, `retract`는 `target`을 받습니다. 모든 거절 결과는 0 또는 1로 기록합니다. 성공 응답 뒤 동일한 이벤트를 재전송하면 같은 리비전의 접수 결과를 받습니다. 다른 증거가 먼저 기록되면 새 리비전에서 증거를 검토합니다. 저장소 점유에 따른 `503`과 `Retry-After`를 받으면 같은 이벤트 ID로 다시 시도할 수 있습니다. [저널과 검증](../rtm_model/schema_journal.py)

## 복구와 운영 기준

SQLite 트랜잭션이 증거와 표시 리비전을 함께 커밋합니다. WAL 결함 수정이 적용된 것으로 확인되는 SQLite에서는 WAL을 사용하며, 다른 버전은 롤백 저널과 전체 동기화 모드를 사용합니다. 기존 선언·승인 입력·모델 가중치의 결합이 바뀌면 같은 저널로 시작할 수 없습니다. 선언 변경은 별도 데이터 경로에서 시험하고, 롤백할 때 기존 선언과 저널을 함께 사용합니다. [SQLite WAL 결함과 수정 버전](https://sqlite.org/wal.html#the_wal_reset_bug)

```sh
python -m rtm_service backup --db "$rtm_schema_ledger" --output "$rtm_backup"
python -m rtm_service audit-schema \
  --db "$rtm_backup" \
  --checkpoint "$rtm_checkpoint" \
  --schema-manifest "$rtm_schema_manifest" \
  --memory-weights research/models/rtm-persistent-sparse.safetensors
```

복원은 감사에 통과한 백업을 새 SQLite 경로에 열어 수행합니다. 감사는 원시 증거를 처음부터 재생하여 최종 상태와 비교합니다. 이 경로의 읽기·쓰기 토큰은 하나의 조직 신뢰 경계에 속합니다. 독립 고객이나 조직을 개별적으로 격리해야 하는 배포에서는 스코프와 저널을 별도 서비스 인스턴스로 분리합니다.

## 현재 증거

| 검증 | 결과 |
| --- | --- |
| 실제 공개 CI 시간 예측 | 이전 6건에 신규 11건을 합쳐 **17개 작업과 고유 커밋 12개**로 표본 기준을 통과했습니다. 작업별 MAE는 RTM 33.25초, 직접 계산 33.26초, 최근 평균 88.79초였습니다. 커밋 균등 가중에서도 채택 기준을 통과했습니다. [225](../research/results/rtm-autoresearch-225.json) |
| 네이티브 서비스의 저장·복구 | 실제 CLI에서 로컬 요청 480건을 처리하며 같은 리비전의 쓰기 경쟁에서 한 건만 승인했습니다. 읽기 p95 8.47ms와 리비전 혼입 0건을 확인했고, 강제 종료·재시작·백업에서 승인된 상태를 복원했습니다. [226](../research/results/rtm-autoresearch-226.json) |
| HTTPS와 잘못된 선언의 롤백 | 테스트 CA를 검증한 TLS 1.3 연결에서 예측과 쓰기를 확인했습니다. 인증 없는 접근과 권한이 다른 쓰기를 거절했고 큰 요청은 413으로 제한했습니다. 호환되지 않는 선언으로 기동을 거부한 뒤 기존 리비전과 확률을 복원했습니다. [228](../research/results/rtm-autoresearch-228.json) |
| Linux ARM64의 부하와 잠금 후 복구 | 매 요청에서 새 연결을 열던 첫 시험은 도중에 연결이 끊겼습니다. 같은 이미지에서 요청률을 정하고 연결을 재사용한 재시험은 65초간 3,506건, p95 8.97ms, p99 15.88ms, 오류와 리비전 혼입 0건이었습니다. 잠금이 해제된 뒤 증거를 한 번만 커밋했고 강제 종료 후 승인된 상태를 85.94초에 복원했습니다. [실패 227](../research/results/rtm-autoresearch-227.json) · [재검증 229](../research/results/rtm-autoresearch-229.json) |

이 시험에 실제 고객 트래픽은 포함되지 않았습니다. 통제한 입력과 운영 한계 안에서 배포 후보를 판정하며, 고객별 패턴에서의 예측 품질과 장기간의 운영 수준은 별도 실제 데이터로 검증할 문제입니다.
