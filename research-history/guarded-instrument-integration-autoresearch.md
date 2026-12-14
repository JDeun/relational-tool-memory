# 자동 계측의 이름 치환과 결합 검증

## 실행 358 · 역할과 채널 이름 분리

OpenAPI의 학습상 계측 역할은 policy, 실제 MCP의 역할은 이름을 바꾼 layout에서 독립적으로 재발견했다. 미실행 승인점 36개는 잠정으로 읽었으며 두 계측이 함께 움직이는 42건과 단일 출처 대조 21건은 보류했다. 계측을 철회하고 실제 값을 다시 읽은 뒤 선택과 확률을 복원했다. 다섯 원장은 강제 종료와 백업 뒤 재생됐다. [358 원본 결과](../research/results/rtm-autoresearch-358.json)

실행 코드는 [4cce1df](https://github.com/JDeun/relational-tool-memory/commit/4cce1df), 실행기는 [af0199f](https://github.com/JDeun/relational-tool-memory/commit/af0199f), 결과 SHA-256은 1f634190869a7af8524fba076721fa61f758f6832ea7c4982ea4d4bc6b474668이다.

## 실행 359 · 보정 예열과 계측 역할의 통합

GB10에서 두 변경을 합친 트리로 같은 승인 스코프를 다시 실행했다. OpenAPI policy와 MCP layout을 다시 고르고, 공변·같은 출처·비승인 별칭은 보류했다. 확정 및 잠정 결과의 상태와 리비전을 복구 후 재생했다. 판독 보정은 처음 한 번 계산하고 활성 원장 재기동과 백업에서 재사용했다. 서비스 준비는 새 원장 10.89초, 활성 원장 4.05초, 백업 3.86초였다. 첫 가설 판독은 두 스코프 모두 0.40초 이내였다. [359 원본 결과](../research/results/rtm-autoresearch-359.json)

검증한 트리는 `git merge-tree --write-tree 8a77d32 78ebab1`의 2def74856690af7b5af597ea01198a4c0a34bdde이며 실행기는 [022fbbd](https://github.com/JDeun/relational-tool-memory/commit/022fbbd)다. 결과 SHA-256은 477361d7f034145854b9395f06f600a4941f8bd50a44e6f80d23500eb1691237이다. 변경은 [예열 PR 232](https://github.com/JDeun/relational-tool-memory/pull/232)와 [자동 계측 PR 235](https://github.com/JDeun/relational-tool-memory/pull/235)에서 각각 관리한다.

## 실행 360 · 두 역할과 순서의 수학적 검증

같은 계열의 진리표를 같은 가중치로 두면 두 이진 문맥을 서로 바꾸는 치환으로 사후 확률이 바뀌지 않는다. 미관측·수락·거절을 조합한 81가지 증거 상태와 네 질의의 324개 경우를 유리수로 전수 확인했다. OpenAPI와 MCP 개입 64회에서 직교 대조 8/8개는 관련 채널 하나를 골랐고, 결합 대조 4/4개는 두 개를 골랐으며, 공변 대조 8/8개는 모두 보류했다. 이 결과는 모델 내부 가설 분포와 물리적 채널 선택의 통제 검증이다. 두 자동 역할을 실제 서비스 선언에 함께 연결하는 검증은 남아 있다. [360 원본 결과](../research/results/rtm-autoresearch-360.json)

실행 커밋은 [8008276](https://github.com/JDeun/relational-tool-memory/commit/8008276), 결과 SHA-256은 0c288c2f7846be4838f758022e20b27650aed73df783f3860c4c86b76a750cfe다. 세 시험의 승인된 고객 표본은 0건이다.
