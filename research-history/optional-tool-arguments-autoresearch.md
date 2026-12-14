# 새 도구 스키마의 선택 필드와 숨은 정책

## 실행 392 사전 등록

같은 승인 요청에서 선택한 중첩 인자가 생략됐는지, 명시적으로 null인지, 값이 있는지를 안정된 범주로 보존한다. 범주 이름과 도구의 업무 규칙은 가설로 미리 주지 않는다. 선언에서 승인한 인자의 경로만 계측에 추가하고, 기존 구성을 그대로 사용한 스코프와 동일한 실제 결과를 비교한다. JSON Schema는 생략과 null을 구분하며 SQLite는 생략한 열에 기본값을 적용한다. [JSON Schema의 null](https://json-schema.org/understanding-json-schema/reference/null) · [SQLite INSERT](https://sqlite.org/lang_insert.html)

독립된 OpenAPI·MCP 도구에 서로 다른 승인 정책을 둔다. OpenAPI는 SQLite의 기본값과 NOT NULL 제약, MCP는 별도 JSON Schema의 필수 속성과 수량 제약을 실제 결과로 사용한다. 각 도구에서 최초 예측에는 숨은 수량 한계를 제공하지 않는다. 실제 관측이 모순된 뒤 등록된 읽기 도구를 골라 현재 설정 한계를 확보한다. 그 후 모델이 선택한 개입을 실제 도구에서 실행해 근거를 추가한다. 같은 최초 관측, 실제 한계와 평가 요청을 받은 필드 상태 미지정 대조를 함께 측정한다.

주요 판정은 도구별 미접촉 요청 12건 이상, 후보의 정확한 예측 12건 이상과 오분류 0건, 후보·대조군의 동일 분모에서 확률 오차 비교, 선택 필드를 주장하는 요청에 대한 영속 원장 검증이다. 근거와 개입은 인증된 RTM 서비스로 기록한다. 실제 모순을 일으키는 결과가 새로 기록되면 보류하고, 철회 후 동일한 예측을 복원해야 한다. 프로세스를 강제 종료한 뒤 응답과 리비전을 다시 대조한다. 모든 도구와 데이터는 격리된 실험에 포함된다.

## GB10 결과

제품 커밋 `80eee174ca2ca94709c094da96b6686e3de4540e`에서 36개의 사전 제외 요청을 실제 OpenAPI와 MCP로 실행했다. 선택 필드 상태를 계측한 제품은 전송별 18건을 모두 맞혔다. 비교군은 같은 실제 관측, 계측과 추가 실행 결과를 받고 36건 모두 보류했다. 보류를 0.5로 점수화한 범위별 Brier는 비교군 0.25에서 OpenAPI 0.00525, MCP 0.00514로 줄었다.

제품은 두 전송에서 실제 수량 한계를 먼저 선택했고 OpenAPI 두 번과 MCP 한 번의 실험을 제안했다. 수량 표시가 같은 상태에서 별도 일시 중단으로 실제 모순을 만들었다. 그 관측을 기록하면 보류했고 철회하면 예측이 돌아왔다. 강제 종료 뒤 72개 응답과 네 스코프의 사건 원장 리비전이 일치했다. 시험은 형태가 알려진 승인 경로와 두 실제 도구의 통제된 자료를 사용했다. 승인 고객 요청 수는 0건이다. [원시 집계](../research/results/rtm-autoresearch-392.json)

저장소 루트의 시험 환경에 PyTorch, MCP SDK, Werkzeug 및 제품 의존성을 준비하고 고정 Qwen 체크포인트와 학습 가중치를 사용한다.

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime${PYTHONPATH:+:$PYTHONPATH}" \
python research/evaluations/rtm_schema_optional_arguments.py \
  --checkpoint "$rtm_checkpoint" --weights research/models/rtm-persistent-sparse.safetensors
```
