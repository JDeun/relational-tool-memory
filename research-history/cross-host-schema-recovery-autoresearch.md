# 서로 다른 호스트에서 스키마 원장 복구

## 실행 304 · GB10 백업을 macOS에서 인수

GB10 Linux ARM64에서 고정 Qwen과 승인 범위 안 새 조합 예측을 활성화한 영속 CLI를 구동한다. 실제 OpenAPI HTTP와 MCP stdio에서 승인받은 점으로 개입하고 따로 둔 새 조합 24건의 결과를 확인한다. 공식 `backup` 명령으로 첫 백업을 뜬 뒤 OpenAPI 범위에 모순을 기록하고 두 번째 백업을 뜬다. 최신 백업의 리비전과 응답은 별도로 보관한다. 시험 인스턴스를 강제 종료하고 두 백업과 선언을 macOS ARM64의 새 디렉터리로 전송한다. 운영자의 승인 동작을 재현하는 수동 복구 시험이다.

파일 해시와 두 원장의 리비전으로 최신 백업과 옛 백업을 구분한다. 새 서비스 자격증명으로 최신 리비전의 24개 응답을 복원해야 한다. 영향받은 범위는 보류하고 다른 범위에서는 예측 분류를 보존한다. 복원된 서비스에서 낡은 리비전으로 쓴 이벤트를 거부하고, 올바른 리비전에서 모순을 철회하면 24개 확률을 복원해야 한다. 확률은 같은 판정을 내리고 두 호스트 간 차이의 최댓값이 0.00001 이하여야 한다. 최신·이전 백업 및 복원 후 원장을 독립 감사하고, 현지 파일에서 첫 예측까지 120초 이하를 기준으로 한다. 자동 노드 전환과 승인된 고객 트래픽은 별도 증거가 필요하다.

[실행 304 결과](../research/results/rtm-autoresearch-304.json)에서 GB10 주 서비스를 강제 종료하고 맥에서 최신 백업을 인수했다. 맥에 전송한 파일 검사, 원장 감사, CPU 모델 준비와 24개 첫 예측에 69.29초가 걸렸다. 두 전송에서 예측 또는 보류와 리비전이 일치했으며 두 호스트 사이 확률의 최대 차이는 약 0.00000127이었다. 이전 OpenAPI 원장의 리비전은 7, 최신 백업은 8, 복원 뒤 철회를 기록한 리비전은 9였다. MCP 리비전 7은 세 원장 모두에서 일치했다. 도구를 실제 실행해 앞선 관계를 확인한 사례는 24건이고 고객 트래픽은 0건이다.

GB10에서 `primary`로 실험을 실행하면 증거 폴더를 생성한다. 복원 호스트의 빈 전용 디렉터리로 `manifest.json`, `older.sqlite3`, `newest.sqlite3`, `witness.json`을 옮긴 뒤 `restore`를 실행한다. 두 호스트의 모델과 어댑터는 같은 체크포인트 및 가중치 버전으로 준비한다. 복원 시험은 새 로컬 자격증명을 만든다.

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime"
weights=research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_cross_host_schema_recovery.py primary \
  --directory "$source_evidence_path" --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_cross_host_schema_recovery.py restore \
  --directory "$standby_evidence_path" --checkpoint "$rtm_checkpoint" --weights "$weights"
```

## 실행 306 · 복구 시작 시 승인한 최소 리비전 확인

스키마 서비스의 시작 옵션 `--minimum-scope-revisions`에 운영자가 최신 원장에서 확인한 범위별 최소 리비전을 제공한다. 파일은 현재 스키마 선언의 모든 범위를 한 번씩 지정한다. 서비스는 기존 원장을 처음부터 감사하고 초기 바인딩과 리비전 하한을 검증한 뒤에만 HTTP 요청을 받는다. 하한에 못 미치는 유효한 이전 백업과 감사에 실패하는 원장은 기동을 중단한다. 새 인스턴스가 증거를 추가하면 같은 하한으로 재시작할 수 있다. 설정이 없는 실행에서는 현재 초기화 절차를 사용한다.

304에서 보존한 두 물리 백업과 같은 선언을 사용한다. 이전 백업, 리비전 범위가 빠진 파일, 최신 백업의 사건 해시를 훼손한 대조, 존재하지 않는 원장을 모두 거부한다. 최신 백업으로 시작해 같은 24개 응답을 확인하고, 새 증거로 리비전을 높인 뒤 같은 하한을 가지고 재시작한다. 변경 대상은 기존 승인 작업의 수동 복구 경로다. 원장 복제, 자동 리더 선출, 실제 고객 트래픽은 별도 검증 대상이다.

[실행 306 결과](../research/results/rtm-autoresearch-306.json)에서 GB10의 실제 두 백업을 사용했다. 이전 백업, 원장 누락, 하한 파일의 스코프 누락, 사건 해시 훼손 네 경우 모두 HTTP가 시작되기 전에 거부했다. 최신 원장의 24개 응답을 재현했고 모순 철회 뒤 다시 시작한 원장의 OpenAPI·MCP 리비전은 각각 9와 7이었다. 검증한 확률의 차이는 0이고, 로컬 회귀 35건을 별도로 통과했다.

같은 제품 커밋과 GB10의 원본 백업으로 macOS ARM64에서도 검증 전체를 반복했다. 네 기동 실패 조건을 차단했고 기존 24개 예측 판정과 복구 후 두 범위의 리비전이 일치했다. GB10 응답과의 최대 확률 차이는 약 0.00000127이었다. 기동 거부 네 번과 성공 사례의 재시작·감사를 모두 포함한 현지 실행은 77.74초였다. [macOS 복제 결과를 포함한 실행 306](../research/results/rtm-autoresearch-306.json)

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" python research/evaluations/rtm_minimum_scope_recovery.py \
  --evidence "$source_evidence_path" --checkpoint "$rtm_checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors
```

## 실행 417 사전 등록 · 리비전이 같은 두 백업 구분

GB10의 실제 OpenAPI·MCP 원장 백업 두 개에서 승인된 복구 원장과 유효한 분기 원장을 만든다. 분기 원장은 두 경로에서 동일한 이전 원장을 이어받지만 OpenAPI의 특정 사건에서 갈라진다. 그 뒤 같은 내용의 사건을 양쪽 원장에 넣어 리비전과 마지막 사건 해시를 일치시킨다. 기존 기동 검증이 두 경로를 모두 승인하는지 확인한다. 두 원장은 모두 독립 재생 감사에 통과해야 하며, 같은 요청에 대한 예측에서 차이가 확인되어야 한다.

후보는 스코프의 초기 바인딩부터 승인된 리비전까지 사건 해시를 순서대로 결합한 SHA-256을 운영자가 고정할 수 있게 한다. 같은 승인 자료로 원본과 이후 사건이 정상적으로 추가된 원장을 시작하고, 같은 리비전의 분기나 초기 선언이 바뀐 원장은 거부해야 한다. 기존 정수 리비전 파일과 기존 감사 출력은 그대로 사용 가능해야 한다. 차단은 준비 상태를 열기 전에 발생해야 하며, 실제 승인에 쓰는 해시의 신뢰는 별도 운영 절차의 책임이다. 고객 표본은 포함하지 않는다.

### 실행 417 결과

GB10에서 실제 시험 백업으로 만든 두 원장은 재생 감사에 모두 통과했다. 각 원장의 OpenAPI 리비전 9와 MCP 리비전 7이 같았고 OpenAPI의 마지막 사건 해시도 같았다. 이전 방식으로 두 원장을 복구하자 같은 요청에서 승인 원장은 보류하고 분기 원장은 거절 확률 0.929747을 냈다. 처음부터 승인 리비전까지의 해시를 제공하자 같은 분기 원장의 제품 명령이 HTTP 시작 전에 종료됐다. 원본으로 복구한 뒤 정상 철회를 기록한 리비전 10은 같은 승인 파일로 다시 열렸고 거절 확률 0.929747을 복원했다. 변경한 초기 스키마와 사건 ID가 다른 저장 행의 회귀도 확인했다. [실행 417](../research/results/rtm-autoresearch-417.json)

기존 시작 조건의 검증 코드는 `de73b241e2041988bfa32f6310fa2f67212e67ff`이며 새 시작 조건과 실제 CLI의 검증 코드는 `c7fd2125e783a1be25c3c969cc35cca8e156629b`이다. 이전 실행 304에서 수집한 두 GB10 백업과 원문 판정은 원본 증거 경로를 그대로 사용했다. 로컬 컨테이너에서 다른 체크포인트의 토크나이저를 사용한 첫 시도는 체크포인트 바인딩에서 차단됐다. 첫 원격 시도는 서비스 패키지 경로 누락으로 종료됐고 고정 런타임 경로를 지정해 다시 실행했다. 승인 고객 표본은 0건이다.

Mac의 Linux ARM64 컨테이너에서 동일한 고정 체크포인트를 사용한 첫 재시도는 검증 프로그램과 제품 CLI가 모델을 동시에 올린 뒤 종료 코드 137로 끝났다. 검증 프로그램에서 모델을 내린 뒤 두 CLI 검사를 순서대로 실행하도록 바꿨다. 코드 `a291510b46c77e796e101518d643cb75291d3d18`로 GB10과 Mac을 반복하자 두 원본 출력이 바이트 단위로 일치했다. 두 환경 모두 분기 원장의 HTTP 시작을 막고 정상 리비전 10 및 같은 예측 확률을 복원했다. [두 장비 재현](../research/results/rtm-autoresearch-417-cross-host.json)

```sh
PYTHONPATH="$PWD:$PWD/research/runtime" \
  python research/evaluations/rtm_recovery_prefix_replay.py candidate \
  --evidence "$source_evidence_path" --checkpoint "$rtm_checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors
```

## 실행 418 사전 등록 · 이력 해시의 감사 비용

같은 GB10 시험 백업에서 시작해 실제 원장 API로 16, 64, 256개의 추가 사건을 기록한다. 한 경로에서는 기록을 유지하고 다른 경로에서는 관측과 철회를 번갈아 활성 근거의 수를 일정하게 둔다. 추가 관측의 내용은 원래 백업의 동일 관측을 재생하며 고객 자료를 사용하지 않는다. 각 시점의 같은 원장 파일에서 기존 감사와 이력 해시를 계산하는 감사를 교대 순서로 각각 다섯 번 실행한다. 두 결과의 리비전과 해시 계산의 반복 일치를 강제한다. 전체 감사 중앙값이 30초 이하이며 이력 계산을 추가한 짝별 차이의 중앙값이 기존 중앙값의 10% 또는 75ms 중 큰 값 이하일 때 채택한다. 모델 로드, 파일 전송, 사고 조치의 시간은 이 측정과 별도로 둔다.

### 실행 418 결과

GB10에서 두 기록 방식과 세 가지 추가 사건 규모를 대조했다. 여섯 조건에서 기존 감사와 리비전이 일치했고, 이력 해시는 반복 계산마다 같았다. 추가 사건 256개에서 이력 검사를 포함한 감사 중앙값은 근거 유지 1.820초, 관측·철회 반복 1.745초였다. 여섯 조건 중 이력 검사로 늘어난 짝별 차이 중앙값의 최댓값은 2.67ms였다. 측정값은 등록한 감사 시간 기준을 충족했다. [실행 418](../research/results/rtm-autoresearch-418.json)

실행 코드는 `3658582024d91015064d830161b6c5345ae9854c`이며 결과 SHA-256은 `2fed96f74c76774d80eb55311f64011549914ca5b9931bee1173608cda234bfa`이다.

```sh
PYTHONPATH="$PWD:$PWD/research/runtime" \
  python research/evaluations/rtm_recovery_prefix_cost.py \
  --evidence "$source_evidence_path" --checkpoint "$rtm_checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors
```
