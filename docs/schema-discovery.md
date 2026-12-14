# 관측에 없던 조건과 새 도구 스키마

RTM은 승인된 요청과 실행 전에 읽을 수 있는 수치에서 비교 가설을 생성합니다. 초기 로그에 기록되지 않은 한계값도, 운영자가 읽을 수 있게 한 원시 채널에 있으면 비교에 참여합니다. SQLite 평가에서는 어떤 채널이 한계값인지 제공하지 않았고, 실제 개입으로 원인 후보를 구분했습니다. [개념 기준선 v0.3](concept-freeze-v0.3.md#3-지식과-불확실성의-경계) · [발견 실험 218](../research/results/rtm-autoresearch-218.json)

```mermaid
flowchart LR
  S[OpenAPI 요청 스키마 또는 MCP 도구 선언] --> A[승인된 입력과 사전 계측]
  A --> H[수치 비교와 결합 가설 생성]
  H --> P[가설을 구분하는 허용 개입 선택]
  P --> E[실행 결과 기록]
  E --> H
  H --> C[리비전별 합의 상태]
  C --> Q[학습된 Qwen 어댑터로 판독 또는 보류]
```

## 가설과 실험 범위

`Discovery`는 같은 환경의 승인된 입력 최대 128개와 모든 입력에서 얻을 수 있는 수치 채널 최대 16개를 받습니다. 현재 수치 표현은 정수, 불리언, 배열 길이, 문자열 길이입니다. 각 채널의 관측값과 채널 쌍에서 `<`, `=`, 두 비교의 부정을 구성합니다. 결합 경로는 동작이 서로 다른 단일 비교를 최대 128개까지 사용하여 두 비교의 AND·OR·XOR를 후보에 더합니다. 예측값이 일치하는 후보는 같은 승인 범위 안에서 하나의 동작으로 셉니다. [구현](../rtm_model/discovery.py) · [결합 실험 222](../research/results/rtm-autoresearch-222.json)

승인된 입력 중에서 이미 관측한 조건 하나를 바꿀 수 있는 개입만 제안합니다. 두 가능한 응답에서 남을 가설 수의 최댓값이 가장 작은 입력을 선택합니다. 도구를 실제로 실행한 후에만 개입 결과를 기록합니다. 현재 세션과 리비전에 묶인 계획이므로 다른 세션의 계획이나 오래된 계획은 거절됩니다. 복수의 가설이 같은 출력을 예상하는 요청은 예측할 수 있고, 합의가 없거나 근거가 서로 모순되면 보류합니다. 데이터가 달라지면 활성 근거로부터 상태 전체를 재계산합니다. 승인된 범위에서 두 설명의 결과가 같으면, 그 실험만으로 두 설명의 원인을 구분할 수 없습니다.

`SchemaRTM`은 승인된 각 측정 조합의 합의를 모델 내부 텐서에 기록합니다. 구조 후보 생성과 합의 쓰기는 결정론적이며, 결과 판독은 기존에 학습된 Qwen 어댑터를 재사용합니다. 스냅샷에는 관측·개입 증거와 원래 스키마, 승인 입력, 모형 가중치의 해시를 보존합니다. 실행 권한, 어떤 계측을 허용할지, 실제 실행 결과의 진위는 호출자가 관리합니다. [모델 경로](../rtm_model/schema_memory.py) · [Qwen 연동 220](../research/results/rtm-autoresearch-220.json)

## OpenAPI, MCP와 서비스

OpenAPI 3.1의 `application/json` 요청 본문이나 MCP 도구의 `inputSchema`에서 입력 스키마를 가져옵니다. 새 명세의 중첩 객체, 배열과 문서 내부 참조를 실제 loopback HTTP와 MCP stdio에서 검증했습니다. 외부 참조는 네트워크로 가져오지 않으며, 예측기는 승인 목록에 없는 측정 조합에서 보류합니다. HTTP나 MCP 연결 실패, 스키마 오류, 실제 도구의 업무상 거절은 따로 처리합니다. [OpenAPI 3.1.2](https://spec.openapis.org/oas/v3.1.2.html#request-body-object) · [MCP Tools 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [프로토콜 검증 219](../research/results/rtm-autoresearch-219.json)

`schema_app`에 도구 스키마와 활성 `SchemaRTM`을 등록하면 인증된 `POST /v2/schema-memories/{scope}/forecast`로 실행 전 예측을 받습니다. 서비스는 지정한 도구 스키마에 맞는 JSON 입력만 평가합니다. 외부 효과가 있는 실제 호출과 증거 수정은 등록된 실행기의 책임입니다. 이 경로는 Python ASGI 앱으로 사용하며 기존 1.0 CLI의 서비스 경로는 기존 운영 문서를 따릅니다. [HTTP 구현](../rtm_model/schema_http.py) · [서비스 1.0](rtm-service.md)

스키마 서비스는 테스트 실행기에만 쓰기 권한을 주고 영속 원장을 사용하는 CLI 구성으로도 실행할 수 있습니다. [배포와 복구](commercial-readiness.md)

```python
from rtm_model.qwen import PersistentRTM
from rtm_model.schema_http import schema_app
from rtm_model.schema_memory import SchemaRTM
from rtm_model.tool_schema import ToolSchema

reader = PersistentRTM.load(checkpoint, weights, scope="read-only-preview")
schema = ToolSchema.from_openapi(open_api_document, "/estimate-bundle", "post")
points = [schema.measure(payload, context=context) for payload, context in approved_calls]
memory = SchemaRTM(reader, schema.digest, points)

# Feed earlier actual outcomes, then execute and record any approved plan.
memory.observe("execution-1", first_point_index, actual_rejected)
application = schema_app({"preview": (schema, memory)}, bearer_token_bytes)
```

예측 요청의 JSON 필드는 `payload`, `context`, `schema_sha256`입니다. 반환값은 리비전과 거절 확률 또는 보류입니다. 다른 스키마 해시, 잘못된 입력, 인증 누락을 거부합니다. `snapshot()` 반환값은 호출자가 디스크에 저장하며 동일한 모델과 승인 범위에서 `restore()`할 수 있습니다. [인증·부하·복원 221](../research/results/rtm-autoresearch-221.json)

## 운영 검증 범위

인증된 로컬 HTTP 요청 320건에 네 읽기 작업자와 정정을 섞었습니다. 리비전 혼입은 0건, 캐시가 찬 요청의 p95는 4.52ms였고 디스크에서 복원한 응답은 같았습니다. 다른 실험에서 준비 중 Qwen 순전파를 한 번 실행해 두 범위에서 계산을 공유했습니다. 서버 준비에 약 4.12초가 걸렸으며, 준비 직후 범위별 첫 응답은 5.52ms와 1.36ms였습니다. [HTTP 운영 모형 221](../research/results/rtm-autoresearch-221.json) · [초기 계산 공유 224](../research/results/rtm-autoresearch-224.json)

1.0 시간 예측 정책의 새 공개 CI 기록은 예측 가능한 작업이 6건이었습니다. MAE는 RTM 20.96초, 동일 관계의 직접 계산 20.96초, 최근 기록 평균 54.50초였고 최소 12건의 표본 기준을 채우지 못했습니다. 이 실험은 1.0 시간 예측 경로의 공개 작업 로그를 재생했습니다. [실제 CI 재생 223](../research/results/rtm-autoresearch-223.json)

이 구조는 원시 계측 자체를 얻을 수 없는 생산 환경의 숨은 변수, 승인된 문법으로 표현할 수 없는 실제 원인, 효과가 있는 임의 도구 호출의 자동 탐색을 검증하지 않았습니다. 외부 고객 트래픽에서 서비스 안정성·처리량·지연은 실측 자료가 필요합니다.

## 재현

Python은 [고정 체크포인트와 CPU 런타임](rtm-service.md#모델과-시작)을 사용합니다. 스키마와 실제 전송 시험에는 `jsonschema==4.26.0`, `mcp==2.3.0`, `flask==3.1.3`이 추가로 필요합니다. 아래 명령은 로컬 도구 실행과 GitHub에 보존한 공개 CI 메타데이터의 재생에 사용합니다.

```sh
export PYTHONPATH="$PWD:$PWD/tests"
weights=research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_unlogged_conditions.py
python research/evaluations/rtm_composed_discovery.py
python research/evaluations/rtm_schema_transports.py
python research/evaluations/rtm_schema_model_load.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_schema_http_load.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_schema_http_warmup.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_operations_fresh_replay.py --checkpoint "$rtm_checkpoint" --evidence research/results/rtm-autoresearch-223-evidence.json
```
