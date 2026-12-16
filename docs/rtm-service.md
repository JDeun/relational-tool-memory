# RTM 서비스 1.0

RTM 서비스는 학습된 [Qwen 어댑터](../research/models/addressed.pt)와 관계 후보 모듈을 로드한다. 확인된 관계를 내부 순전파에서 읽고, 도구 관측과 정정은 디스크 원장으로 보존한다. 단일 조직이 관리하는 CPU 노드가 기본 배포 단위다. 서비스 토큰을 공유하는 클라이언트는 한 신뢰 경계에 속한다. [어댑터 설계와 실험](autonomous-relation-memory.md)

1.0의 검증 범위는 단일 프로세스, 로컬 SQLite 원장과 아래 릴리스 검증 환경이다. 고객 트래픽, 다중 노드 장애 전환과 별도 Qwen 체크포인트는 평가 범위 밖이다. 실제 CI 작업 시간 검증은 보류된 과거 작업 기록을 재생했다.

실험별 성과, 비교군과 채택하지 않은 경로는 [연구 성과와 완료 판정](README.md)에서 확인할 수 있다.

## 모델과 시작

모델 디렉터리에는 Qwen3.5-0.8B-Base 리비전 `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`의 FP32 로드에 필요한 파일을 둔다. 서버는 체크포인트와 어댑터를 검증하고 첫 순전파를 완료한 뒤 준비 상태가 된다. 서비스는 기본적으로 `127.0.0.1:8787`에서 실행한다. 외부 연결에는 TLS를 종료하는 신뢰한 프록시를 두거나 서버의 `--ssl-certfile`과 `--ssl-keyfile`을 사용한다. 포트가 외부에 노출되는지는 배포자가 제어한다. [Uvicorn 설정](https://uvicorn.dev/settings/)

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install --require-hashes -r deploy/rtm/requirements.lock
python -m rtm_service serve --checkpoint "$rtm_checkpoint" --db "$rtm_ledger" --token-file "$rtm_token_file"
```

토큰 파일은 32자 이상의 난수 토큰 한 줄로 만든다. 디렉터리와 파일은 운영 계정이 관리하며, 같은 토큰을 신뢰한 도구 실행기에만 제공한다. 데이터·로그의 배치 경로를 소스 트리와 분리한다.

## 컨테이너 배포

컨테이너 베이스는 이미지 다이제스트로 고정했다. 런타임 프로세스는 UID/GID `10001`로 실행한다. 모델 경로는 읽기 전용으로 마운트하고 UID `10001`로 읽을 수 있게 준비한다. 토큰을 따로 저장하는 예시는 새 볼륨을 초기화한다. [Docker 베이스 이미지 고정](https://docs.docker.com/build/building/best-practices/#pin-base-image-versions)

```bash
docker build -f deploy/rtm/Dockerfile -t rtm:1.0.0 .
docker volume create rtm-ledger
docker volume create rtm-secrets
docker run --rm -i --user 0:0 --entrypoint python \
  --mount type=volume,src=rtm-secrets,dst=/secrets rtm:1.0.0 -c \
  'import os,sys; f=os.open("/secrets/rtm-token",os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o400); os.fchown(f,10001,10001); os.write(f,sys.stdin.buffer.read()); os.close(f)' \
  < "$rtm_token_file"
docker run -d --name rtm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1:8787:8787 \
  --mount type=bind,src="$rtm_checkpoint",dst=/opt/model,readonly \
  --mount type=volume,src=rtm-ledger,dst=/var/lib/rtm \
  --mount type=volume,src=rtm-secrets,dst=/run/secrets,readonly rtm:1.0.0
```

정책 버전을 확인하는 섀도 수집에 수정 SQLite가 필요하면, 위에서 빌드한 RTM 이미지에 검증된 런타임을 추가한다. 이 이미지도 UID/GID `10001`로 실행한다. 섀도 수집·실행권·커밋 실패 및 서비스 계약 54개를 Linux ARM64에서 확인했다. [섀도 운영 절차](commercial-readiness.md#도구-정책-버전으로-실행을-제한하는-예측) · [이미지 검증](../research/results/rtm-autoresearch-384.json)

```bash
docker build -f deploy/rtm/Dockerfile.wal --build-arg RTM_BASE_IMAGE=rtm:1.0.0 -t rtm:1.0.0-wal .
docker run --rm --entrypoint python rtm:1.0.0-wal -c 'import sqlite3; print(sqlite3.sqlite_version)'
```

## API 계약

준비 및 생존 경로를 제외한 모든 요청에는 `Authorization: Bearer <token>`이 필요하다. JSON 요청은 `Content-Type: application/json`을 사용한다.

| 경로 | 동작 |
| --- | --- |
| `GET /healthz`, `GET /readyz` | 프로세스와 원장 준비 상태 |
| `GET /metrics` | HTTP 상태별 응답 수 |
| `PUT /v1/memories/{scope}` | `fields`와 `probe_fields`를 선언. 동일 선언 재시도는 현재 리비전을 돌려줌 |
| `GET /v1/memories/{scope}` | 리비전, 완전한 관측 수, 남은 경쟁 가설과 확인된 관계 |
| `POST /v1/memories/{scope}/events` | 관측, 계측, 개입 결과, 정정 및 철회 |
| `GET /v1/memories/{scope}/events?after=0&limit=50` | 리비전 순서의 원장 조회 |
| `GET /v1/memories/{scope}/probe` | 현재 리비전에 실행 가능한 단일 필드 개입 제안 |
| `POST /v1/memories/{scope}/instruments` | `purpose`와 `instruments`의 `id`, `description`으로 읽기 전용 계측 우선순위 평가 |
| `POST /v1/memories/{scope}/forecast` | `values`를 넣어 현재 리비전의 결과 확률을 판독하거나 보류 |
| `POST /v1/operations/forecast` | 확인된 고정 계산 단계 뒤의 아직 진행 중인 CI 종료 시간 예측 |

이벤트에는 클라이언트가 정한 `event_id`, `expected_revision`, `type`이 들어간다. 동일 이벤트를 재전송하면 처음 커밋한 리비전을 반환한다. 내용이 다른 이벤트 ID 재사용과 오래된 리비전은 각각 `409`로 응답한다. 하나의 관측 배치와 원장 항목은 같은 트랜잭션에 커밋한다. `observe`에서 이미 존재하는 관측 ID를 다시 보내면 수정된 기록이 발행되고 이전 값은 원장에 보존된다.

```json
{
  "event_id": "ingest-001",
  "expected_revision": 0,
  "type": "observe",
  "records": [{"id": "input-01", "values": {"strict": 1, "alias": 1}, "outcome": 1, "source": "json-validator/run-1"}]
}
```

`instrument` 이벤트는 새 `field`, 불리언 `probeable`, 기존 관측 ID별 이진 `measurements`와 `source`를 기록한다. 새 좌표를 추가하면 새 개입 증거가 필요하다. `probe` 이벤트는 같은 리비전에서 제안된 `values`, 실제 `outcome`과 `source`를 기록한다. `correct_probe`와 `retract_probe`는 해당 개입의 이벤트 ID를 `target`으로 사용한다. `retract_observation`은 관측 ID를 사용한다. 수정·철회 이후의 예측에는 새 리비전이 붙는다.

`/v1/operations/forecast`는 `status`, UTC 초 단위 `as_of`, 계획된 단계명 배열 `plan`, 이미 완료한 계측 단계명 `probe`, `elapsed_seconds`, `probe_seconds`, `pull_request`를 받는다. 승인된 계산 단계와 지원이 충분할 때 예상 전체 소요 시간을 반환한다. 계산 단계와 채택 기준은 193·194에서 고정했다. [운영 시간 실험](autoresearch-cycle-v1.md#실행-중-계측을-이용한-운영-시간-예측)

서비스는 계측과 개입을 제안하며 실제 도구 실행은 인증된 호출자가 수행한다. `source`에는 호출자가 보존한 실행 영수증 또는 원본의 식별자를 기록한다. 도구 구현이나 실험 조건이 바뀌면 새 메모리 범위를 사용한다. 한 메모리에서는 이진 필드 12개와 활성 관측 2,048개까지 지원한다. 단일 모델 프로세스는 Qwen 순전파를 직렬화하므로 사용 중이면 `503`으로 알려준다. 저장소의 일시적인 잠금에도 `503`과 `Retry-After`를 반환한다.

## 백업과 복구

SQLite 원장은 전체 동기화 모드에서 커밋한다. WAL 재설정 결함이 수정된 SQLite 버전에서는 WAL을 쓰며, 그 밖의 버전은 롤백 저널을 사용한다. 실행 중에는 SQLite 백업 명령으로 일관된 복사본을 만든다. 백업은 새 파일에 작성되며 백업의 무결성 검사를 수행한다. 새 데이터 경로에서 감사를 통과한 복사본으로 서비스를 시작하면 기존 리비전을 복원한다. 백업과 운영 원장은 별개의 저장 위치에 둔다. [SQLite 공식 수정 기록](https://sqlite.org/wal.html#the_wal_reset_bug)

스키마 탐색 경로의 예측과 영속 증거 기록은 별도 선언과 원장 설정으로 실행한다. [스키마 서비스 구성과 복원](commercial-readiness.md)

```bash
python -m rtm_service backup --db "$rtm_ledger" --output "$rtm_backup"
python -m rtm_service audit --db "$rtm_backup"
```

스키마 원장을 다른 인스턴스에서 복구할 때는 승인된 스코프별 리비전과 그 시점까지의 사건 이력을 함께 확인할 수 있습니다. 아래 명령은 지정한 백업을 감사하고 스코프마다 `revision`과 `prefix_sha256`을 출력합니다. 승인한 원장으로 생성한 파일을 백업 후보와 독립된 신뢰 경로로 복구 호스트에 전달하고, 시작 명령에 `--minimum-scope-revisions "$rtm_recovery_anchor"`를 지정합니다. 승인한 시점까지 사건 이력이 같은 원장에서 이후 리비전이 추가된 경우에도 시작할 수 있습니다. 기존 정수 형식은 리비전 하한을 계속 검사합니다.

```sh
python -m rtm_service audit-schema --db "$rtm_backup" \
  --schema-manifest "$rtm_manifest" --checkpoint "$rtm_checkpoint" \
  --memory-weights "$rtm_weights" --with-prefixes > "$rtm_recovery_anchor"
```

감사는 이벤트 순서와 해시를 확인하고 원장을 재생해 현재 상태와 일치하는지 검증한다. 업그레이드 전에는 새 경로에 백업을 만들고 복구 및 모델 판독을 시험한다. 지원하지 않는 DB 스키마는 시작 시 거부한다.

## 버전 전후 관계 기억 비교

실행 영수증을 요구하는 버전 지정 스코프에서 `paired_revision`을 선언합니다. `points`는 기존 승인 점 목록에서 네 프로필의 인덱스를 순서대로 정합니다. `providers`에는 공급자 이름과 Ed25519 공개키를 넣고, `weights_sha256`에는 고정 판독 파일의 SHA-256을 적습니다. 시작 명령과 `audit-schema`에 모두 `--revision-memory-weights`로 같은 `rtm-paired-revision.safetensors`를 전달합니다. 기본 이미지에서는 `/app/research/models/rtm-paired-revision.safetensors`에 있습니다.

실행기는 `/v2/schema-memories/{scope}/revision-evidence-plan`에서 서명 계획 해시와 네 요청의 해시를 확인합니다. 승인된 공급자는 같은 인스턴스를 직전 정책과 현재 정책에서 읽고, 각 버전에서 두 경로의 승인 비트와 네 프로필의 파서 결과를 서명합니다. 읽기 서명의 요청 해시는 `rtm_model.revision_evidence.revision_read_identity`를 사용해 계획, 정책 버전, 인스턴스, 이벤트 ID와 경로에 결합합니다. `record_revision_pair` 이벤트에는 `instance`, 기존 이벤트 ID를 가리키는 `replaces`, 버전마다 경로 순서의 `before`·`after` 두 진단을 넣습니다. 최초 기록의 `replaces` 값은 `null`입니다. `retract_revision_pair`는 인스턴스와 현재 근거의 이벤트 ID를 받습니다. 교체에는 새 이벤트 ID로 서명한 전후 근거가 필요합니다.

실행기가 `/v2/schema-memories/{scope}/revision-memory-comparison`에 `attempt`, `policy_version`, `instance`, 공급자 이름 `source`, 기존 스키마 예측 형식의 `forecast`, 현재 경로별 서명 진단 `current`를 보냅니다. 현재 진단은 같은 승인 상태와 디스패치 경로를 확인하며 질의 대상 프로필은 검사에서 제외합니다. 스코프의 현재 버전과 승인 진단이 일치하고, 유효한 전후 기록이 여덟 쌍 이상이며 세 판독의 최상위 가설이 각각 사후확률 0.85 이상일 때 `learned`, `reference`, `structural` 확률을 같은 원장 리비전으로 반환합니다. 근거가 부족하면 `abstained`를 반환합니다. 기존 버전 지정 실행과 결과 확정은 해당 스코프의 승인 실행 경로에서 처리합니다. [실제 서비스 시험](../research-history/held-parser-memory-autoresearch.md#r666-제품-판독과-복구-결과)

동일한 Qwen 질의 접두사를 재사용하려면 스코프의 `paired_revision`에서 `reuse_prefix`를 `true`로 설정합니다. 기본값은 `false`입니다. 시작할 때 준비한 접두사 상태를 요청마다 복제해 사용하며, 이미 발급한 서명 계획과 비교 API의 응답 형식을 보존합니다. [GB10 단건 비교와 복구](../research-history/held-parser-memory-autoresearch.md#r668-제품-판독-중간-결과)

## 릴리스 검증

Mac ARM64 CPU에서 제품 API에 실제 Qwen을 연결해, JSON 계측 선택부터 관계 후보 확인, 모델 판독, 강제 종료 후 복구, 백업 복원을 실행했다. 기존 운영 보류 26건을 제품 API로 재현한 평균절대오차는 50.61초였고, 연구 실행과의 개별 출력 차이는 최대 0.018초였다. 이 검증에서 운영 판독 요청의 p95는 3.81초였다. 해당 수치는 단일 CPU 환경에서 한 요청씩 실행한 결과다. [실제 모델·복구 검증 기록](../research/results/rtm-service-release-v1.json)

Linux ARM64 컨테이너에서도 같은 26건의 평균절대오차는 50.61초였고, 판독 요청의 p95는 3.50초였다. 같은 기억과 예측을 정상 재시작 경로와 백업 경로에서 각각 복구했다. Docker Desktop의 모델 바인드 마운트를 사용한 이번 실행에서는 시작·재시작·백업에서 준비 완료까지 각각 84초·68초·114초, 재시작 뒤 첫 판독에 14.43초가 걸렸다. 준비 검사와 요청 제한을 설정할 때 시작 지연과 첫 판독 지연을 각각 고려한다. [Linux 컨테이너 실제 모델·복구 기록](../research/results/rtm-service-release-linux-arm64-v1.json)

### 도구 호환 검증

기존 1.0 가중치와 API로 표준 라이브러리 세 종류, 로컬 HTTP API, MCP stdio 도구와 Flask WSGI에서 관계 발견과 예측을 확인했다. HTTP·MCP·Flask의 실제 호출을 제품 API와 SQLite 원장까지 연결했을 때 잘못된 개입 값을 정정한 뒤 같은 확률이 복원됐다. 각 통합 환경은 작성한 로컬 테스트 서비스의 이항 규칙을 다룬다. 도구 호출과 관측 출처의 관리는 배포자의 실행기가 맡는다. [도구 평가와 재현 방법](autoresearch-cycle-v1.md#rtm-제품-api에서-실제-도구-근거-정정)

공개 영어 과학 객관식 64문제에서는 관계 기억을 쓰지 않는 일반 요청의 출력이 그대로 유지됐다. 관련 없는 기억을 강제로 넣은 시험은 품질 개선 기준에 미달했다. 운영 API는 확인된 이진 관계의 예측을 제공한다. 공개 데이터의 이 결과는 범용 채팅의 품질 지표와 별개로 관리한다. [일반 질의 평가](autoresearch-cycle-v1.md#일반-질문-격리와-세-표준-라이브러리의-미학습-전이)

### 로컬 혼합 부하

Mac ARM64에서 추론 중 추가 판독 8건이 재시도 응답을 받는 동안 생존 검사 16건은 모두 성공했다. 중복 정정, 리비전 충돌과 과거 스냅샷에 대한 진행 중 읽기를 같이 확인했다. 동일 프로세스의 Qwen을 다른 생성 경로에서도 사용하는 통합에서는 모든 접근이 같은 추론 슬롯을 사용해야 한다. 이 방식으로 한국어·영어 단문 생성 토큰의 일치도 확인했다. 1.0의 HTTP 경로는 위에 명시한 메모리·예측 API를 제공한다. [혼합 부하와 이중 언어 생성 기록](../research/results/rtm-autoresearch-198.json)
