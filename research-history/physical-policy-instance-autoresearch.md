# 공급자 인스턴스가 실제로 바뀌는 제품 경로 시험

## R610 OpenAPI와 MCP 사이의 승인 근거 재현

R609의 opt-in 원장 계약을 실제 공급자 읽기에 연결한다. OpenAPI·MCP 공급자는 버전을 유지한 채 SQLite에 저장된 한 승인 지점의 검증 설정을 바꾸고, 바뀐 검증 상태의 해시와 실제 파서 결과를 서명한다. 두 승인지점 중 하나에서 첫 읽기와 둘째 읽기 사이에 설정을 바꾼다. 먼저 모인 일치 증거가 있어도 SDK와 HTTP 원장은 전체 계측 묶음을 승인해서는 안 된다. 이전 SDK처럼 인스턴스 일치 조건을 모르는 수집기가 두 영수증을 제출하는 경우에도 HTTP 원장이 독립적으로 거부해야 한다.

설정이 안정된 뒤 새 실제 영수증을 기록하고, 다른 전송의 기존 계측과 확률을 보존하며, 원장을 다시 열어 감사와 예측을 동일하게 실행한다. 실제 도구는 로컬 OpenAPI와 MCP의 CSV·UTF-8 읽기 검증기이고, 제품 HTTP 계약은 승인된 스키마와 SQLite 원장을 사용한다. 예측기는 기존 고정 참조를 사용하며 학습형 판독의 성능 채택은 별도로 판단한다.

### R610 결과

Mac과 GB10에서 같은 버전으로 등록된 OpenAPI·MCP 공급자의 두 승인 지점을 읽었다. 첫 지점의 두 영수증은 같은 인스턴스를 가리켰고, 둘째 지점에서는 후속 파서 검사 직전에 SQLite의 실제 설정을 바꿔 다른 인스턴스의 유효한 서명을 얻었다. SDK는 읽기 묶음을 거부했고, 두 영수증을 제품 HTTP 원장에 직접 제출했을 때 두 범위 모두 `409 stage_receipt_conflict`를 반환했다. 첫 지점 결과도 원장에 반영되지 않았다.

공급자 설정을 안정시킨 뒤 새 서명으로 계측을 기록했다. 각 범위는 다른 전송의 계측과 예측을 보존했다. 원장을 다시 열어 두 범위의 리비전 6과 네 예측을 재현했고, 결과 파일은 Mac과 GB10에서 바이트 단위로 일치했다. 제품 HTTP 핸들러는 로컬 ASGI 전송으로, 공급자 도구는 실제 OpenAPI와 MCP 전송으로 실행했다. [결과](../research/results/rtm-autoresearch-610-policy-instance.json) · [실행기](../research/evaluations/rtm_live_policy_instance.py)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
python research/evaluations/rtm_live_policy_instance.py --release bc57a0a
```
