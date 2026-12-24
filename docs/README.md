# RTM 연구 성과와 문서 목록

RTM은 관측에서 기억할 관계를 제안합니다. 실제 검사로 경쟁 설명을 가려내고, 확인된 관계는 동결 Qwen 내부에서 읽습니다. 관측과 개입 근거는 리비전 원장에 남습니다. 정정이나 철회가 들어오면 예측에 쓰는 관계를 다시 계산합니다. [원래 개념](concept-freeze-v0.3.md) · [현재 구조도](autonomous-relation-memory.md#구조) · [어댑터 결합 위치와 수식](observed-relation-design.md#데이터와-모델-경로)

[한 상태 병합과 정정 기준](merged-write.md) · [반복 보정 실측](recurrent-write.md) · [Dory2.0 실험과 재현 절차](dory-experiment.md) · [베이스 검토](dory-base.md) · [신뢰도와 쓰기 크기 및 재판독 비용](replica-trust.md) · [원인별 내부 쓰기와 복사본 검증](cause-conditioned-write.md) · [질문에 따른 쓰기 세기와 조회 순서](selective-strength.md) · [학습한 내부 쓰기와 출처 선택의 반복 시험](learned-writer.md) · [17층 판독 비용과 문장 단서의 효과](early-gate.md) · [새 문항에서 질문별 기억 선택과 처리 비용](tail-pair.md) · [기준 요청을 믿을 수 있는 조건과 원장 확인](known-probes.md)

## 완료 판정

**학습 가능한 모델 내부 기억의 쓰기·정정과 미경험 도구로의 기능 전이를 구현했습니다.** 공개된 네 기능의 보류 실험에서 학습된 슬롯의 추가 가치를 확인했습니다. RTM 서비스 1.0의 API와 복구 절차도 지원 범위에서 재현했습니다. [학습형 모델](persistent-rtm.md) · [RTM 서비스 1.0](rtm-service.md)

| 검증 범위 | 현재 판정 |
| --- | --- |
| 내부 기억의 학습과 미경험 도구 | 모델이 학습한 방식으로 경험과 관계를 쓰고 정정합니다. 훈련에서 보지 못한 네 실제 도구 구현과 독립 환경 96개에서 검증했습니다. 기능을 기계가 읽을 수 있는 입력으로 제공합니다. [내부 쓰기와 전이](../research/results/rtm-autoresearch-207.json) · [활성 용량 대조](../research/results/rtm-autoresearch-211.json) |
| 관계의 발견과 내부 기억 | 확인 가능한 이진 조건과 제한된 관계 문법에서 검증했습니다. 스키마 서비스가 처음 로그에 없던 조건을 확인하기 위해 사전 승인한 읽기 도구를 선택하며, 필요한 근거가 부족하면 보류합니다. [계측을 선택하는 제품 경로](schema-discovery.md#실행-중-읽기-계측-추가) |
| 새 스키마에서의 읽기 예측 | 운영자가 허용한 범위 안의 새 조합을 예측합니다. 실제 OpenAPI·MCP의 새 조합 24건에서 오류 0건이었고, 가설이 충돌한 20건을 보류했습니다. 강제 종료 뒤 74개 응답과 여섯 원장의 리비전이 일치했습니다. [활성화 조건](schema-discovery.md#기존-관측-범위-안의-새-조합-예측) · [제품 검증](../research/results/rtm-autoresearch-297.json) |
| 실행기용 학습형 가설 판독 | 승인한 스코프의 원장에서 실제 계측과 개입을 복원합니다. OpenAPI·MCP의 통제 시험에서 실행을 확인한 22건은 확정, 미실행 42건은 잠정으로 표시했고 승인 밖 별칭 22건은 보류했습니다. 정정과 읽기를 섞은 요청 195,858건에서 불일치 0건과 백업 재생을 확인했습니다. [판독 구조와 설정](schema-discovery.md#실행기용-가설-판독) · [부하와 원시 요청 범위 검증](../research/results/rtm-autoresearch-352.json) |
| 원장 기반 내부 관계 기억 비교 | 실행기 전용 경로에서 같은 리비전의 승인 관측을 학습형 슬롯과 기존 가설 판독에 제공합니다. Mac과 GB10 각 장치에서 축 평균 후보는 기존 학습형 판독의 정답을 20/40건에서 40/40건으로 늘렸습니다. 기존 직접 가설 판독도 40/40건을 맞혔고 확률 오차가 더 낮았습니다. 모순·정정, 재시작과 백업 복원을 확인했습니다. [제품 비교와 R552 결과](../research-history/durable-learned-comparison-autoresearch.md#r552-결과) |
| 실행 전 학습형 비교와 실제 결과 채점 | 제품 수집 API가 같은 리비전의 두 확률을 기록하고 실제 도구 실행 영수증으로 채점합니다. Mac과 GB10에서 각 40건의 실제 결과와 42건의 재시작 후 재생을 확인했습니다. 학습형 판독은 업무 채택 기준에 미달했습니다. [제품 수집·복구와 성능](../research-history/live-learned-receipt-capture-autoresearch.md#r588-결과) |
| 미학습 구조의 능동 검사 | 통제 정책 512건에서 같은 구조를 쓴 직접 계산의 Brier는 0.21035, 공동 관계 배열을 읽은 동결 Qwen은 0.20223이었습니다. 제품 경로에서는 새 OpenAPI·MCP 스키마의 보류 예측 74건을 실제 결과와 대조했고, 두 장치에서 계측 철회·정정과 재시작 뒤 예측을 재현했습니다. [관계 배열의 Qwen 판독과 제품 검증](../research-history/physical-policy-instance-autoresearch.md#r621-결과) |
| 변경 근거를 반영한 미학습 구조 예측 | Mac과 GB10에서 연구 보류 시험을 통과했습니다. GB10 제품 API의 별도 16개 스코프에서도 실제 요청 1,024건을 결과 확인 전에 봉인했습니다. 변경 전후 서명을 함께 읽은 학습형이 같은 근거의 두 직접 대조보다 전체와 미학습 구조에서 개선됐습니다. 같은 제품 코드의 15분 혼합 부하와 강제 종료 후 복구도 통과했습니다. [독립 제품 효용](../research-history/held-parser-memory-autoresearch.md#r669-결과) · [혼합 부하와 복구](../research-history/held-parser-memory-autoresearch.md#r668-혼합-부하-결과) |
| 두 계측 역할의 적응 검사 | OpenAPI와 MCP에서 후보 세 개 가운데 실제 결과를 바꾸는 두 계측을 확인했습니다. 정책이 바뀐 뒤 선택된 계측도 바뀌었습니다. 한 계측만 작동하는 조건에서는 예측을 보류했습니다. [세 후보의 정책 전환](../research-history/physical-policy-instance-autoresearch.md#r628-결과) · [두 후보의 검사 횟수 비교](../research-history/physical-policy-instance-autoresearch.md#r626-결과) · [공유 출처와 예측 복구](../research-history/physical-policy-instance-autoresearch.md#r627-결과) |
| 세 역할 정책의 보류 | 기존 두 역할 판독은 검사하지 않은 조합에서 오답을 냈습니다. 여덟 조합의 실제 결과를 확인하는 선택형 경로는 세 역할 정책의 미사용 요청을 보류했고, 두 역할 정책으로 돌아간 뒤 Mac과 GB10에서 각각 168건을 맞혔습니다. [세 역할 대조와 복구](../research-history/physical-policy-instance-autoresearch.md#r629-결과) |
| 세 역할의 조건부 모델 판독 | 승인한 여덟 조합에서 세 역할의 독립 근거를 확인한 뒤, 요청의 세 번째 조건에 맞는 관계 배열을 동결 Qwen에 전달합니다. Mac과 GB10에서 전환 전후 각각 336건을 맞혔으며, 세 번째 값을 고정한 같은 Qwen은 각각 35건을 틀렸습니다. [세 역할 Qwen 판독 실험](../research-history/physical-policy-instance-autoresearch.md#r630-결과) |
| 최초 관측에 없던 요청 경계 | 승인된 정수 필드의 경계와 세 이진 계측의 관계를 실제 실행으로 확인합니다. Mac과 GB10에서 요청 본문 조건의 미사용 요청 90건씩과 실행 문맥 조건의 69건씩을 맞혔습니다. 경계 근거를 철회하면 보류하고 새 서명 기록과 재시작 뒤 예측을 복원했습니다. [요청 본문 조건](../research-history/physical-policy-instance-autoresearch.md#r639-결과) · [실행 문맥과 동일 예산 대조](../research-history/physical-policy-instance-autoresearch.md#r643-결과) |
| 어댑터의 성능 | 동일 정보를 받은 베이스 Qwen과 학습한 텍스트 DoRA에 대한 개선을 확인한 과제가 있습니다. 직접 통계 계산도 함께 남겼으며, 어댑터의 범용 우위는 미확인입니다. [동일 정보 비교](../research/results/rtm-autoresearch-173.json) |
| 단일 노드 배포 | Mac과 Linux ARM64에서 실제 체크포인트, 인증 API, 영속 원장, 백업과 복구를 검증했습니다. 서비스 토큰은 하나의 신뢰 경계를 전제로 합니다. [지원 범위와 운영 방법](rtm-service.md) |
| 선택형 다국어 대화 | 로컬 Gemma로 공개 독해 네 언어 89/96, 실제 SQLite 예측을 연결한 응답 8/8건을 확인했습니다. 사실 확인 API는 별도 업무 문항에서 두 턴의 정정을 12/12건 맞혔습니다. 필드와 원문 발언을 고르는 통합 전 연구 후보는 처음 보는 업무 스키마의 12/12건을 맞혔으며 미확정 4/4건을 보류했습니다. [대화 경로 검증](commercial-readiness.md#선택형-대화-경로) · [신규 업무 스키마 검증](../research/results/rtm-autoresearch-325.json) |
| 이번 연구의 완료 범위 | Mac과 GB10에서 재현 가능한 공개·통제 시험으로 판정합니다. 고객 트래픽과 고객 환경에서만 확인할 수 있는 검증은 제외합니다. [완료 기준과 배포 범위](commercial-readiness.md) |

## 원래 구상과 현재 검증 범위

복원된 대화에서 사용자는 언어 패턴과 별도의 도구 경험 기억을 제안했습니다. 성공뿐 아니라 실패도 보존하고, 개별 경험을 남겨 둔 채 관계 지식을 학습해 새 도구와 상황에서 행동을 판단하는 구상입니다. 사용자가 제기한 질문과 후속 설계 제안의 귀속은 원문과 사고 리니지에 기록했습니다. 아래 P01~P23은 대화에서 정리된 설계 원칙입니다. 원문이 확인되는 범위는 지정 대화 38개 메시지입니다. [복원 대화](../research-history/transcripts/2026-11-28-rtm.md) · [사고 리니지](thought-lineage.md) · [원문과 원칙의 범위](concept-freeze-v0.3.md#4-원문-설계-원칙-p01p23)

| 원래 구상과 후속 설계 원칙 | 확인한 범위와 남은 검증 |
| --- | --- |
| **개별 경험과 관계 지식의 상보성** (T04·T14·T16·T21, P02–P03) | 학습형 모델에서 개별 경험과 쌍의 관계 슬롯을 함께 사용할 때 정확도가 개선됐습니다. 제품 원장은 선택한 스코프에서 승인된 실패 유형을 공급자 영수증에 연결하고, 코드만 정정한 뒤 독립적인 실제 재실행과 백업 복원으로 확인할 수 있습니다. 새로운 지점의 실패 유형을 예측하는 학습형 판독은 동일 근거의 직접 열거 대비 채택 기준에 미달했습니다. [제품 원장의 실패 유형](schema-discovery.md#실행-결과의-실패-유형) · [판독 성능과 실제 검증](../research-history/typed-failure-memory-autoresearch.md) |
| **기존 언어 모델을 살리고 내부 기억을 학습** (T04·T27, P01, D-037) | 학습한 쓰기 모듈이 새 관측으로 지속 관계 상태를 동결 Qwen과 같은 모델에 갱신합니다. 일반 질의는 원래 백본을 사용합니다. 배포된 1.0 HTTP 서비스는 검증된 기존 관계 행 재구성 경로를 사용합니다. [내부 상태의 설계 목표](parallel-mathematical-pilot-v0.6.md#1-설계-대상과-백본-선택의-정정) · [학습형 Qwen 경로](persistent-rtm.md) |
| **도구 이름을 넘어 기능을 전이** (T21, P08–P09) | 도구 이름 없이 공개 기능과 조건을 받는 어댑터가 사전 실행 경험이 전혀 없는 TOML, JSON 중복 검사, 16진 디코딩, ASCII의 결과를 예측했습니다. 영어·한국어 설명만 받은 로컬 Gemma도 같은 네 기능의 기술자를 선택해 미경험 도구 예측에 연결했습니다. [전이의 원래 조건](functional-transfer-v0.1.md#1-기능에-의한-전이가-성립할-조건) · [기능 기술자 기반 평가 207](../research/results/rtm-autoresearch-207.json) · [자연어 연동 217](../research/results/rtm-autoresearch-217.json) |
| **잠정 인과 가설과 새 근거에 따른 구조 변화** (T14·T23·T25·T31, P04–P07·P15–P16·P18–P19) | 허용된 네 경쟁 가설을 대상으로 한 학습형 RTM을 검증했습니다. 후속 구조 탐색은 승인된 원시 계측으로부터 직접 수치 비교와 두 비교의 결합을 만들고, 실제 개입과 정정으로 결과를 확인합니다. 측정할 수 없는 채널이나 더 넓은 가설 문법은 후속 범위입니다. [원래 수정 원칙](concept-freeze-v0.3.md#3-지식과-불확실성의-경계) · [실제 개입·정정·전이 215](../research/results/rtm-autoresearch-215.json) · [스키마 기반 발견](schema-discovery.md) |
| **조건·시간·관측의 정보량과 독립성** (T31, P11·P17) | 서비스는 등록한 두 입력을 재확인하고, 별도 활동 뒤에도 변화가 지속되면 새 시점을 검증합니다. 승인 영수증을 쓰는 선택형 스코프는 거절 여부가 같아도 실패 유형의 지속 변화를 판별합니다. 현재 시점에서 확인하지 않은 유형은 보류하고 이전 근거는 원장에 보존합니다. 실제 활동 간 정보 독립성과 일반적인 환경 변경 감지는 추가 평가 대상입니다. [시점 전환의 제품 시험](../research/results/rtm-autoresearch-266.json) · [실패 유형만 바뀐 시점의 제품 시험](../research-history/typed-failure-memory-autoresearch.md#r513-실패-여부가-같은-시점-전환과-독립-재확인) · [출처·공유 오류 실험](autoresearch-cycle-v1.md#실행-출처-검증과-잡음-조건의-개입-비교) |
| **베이스 지식으로 가설을 만들고 실제 행동으로 시험** (T21·T31, P10·P13–P14) | 동결 Qwen으로 주어진 계측 후보를 정렬했습니다. 허용된 단일 필드 개입을 서비스가 제안하고 실행기는 결과를 돌려줍니다. 제공된 계측의 선택, 후보 목록 밖의 새 계측 설계, 일반적인 자율 탐색 정책은 서로 다른 범위입니다. [1.0의 도구 호출 계약](rtm-service.md#api-계약) |
| **실제로 일어난 결과와 목표·보상·행동 선택을 분리** (T37의 질문과 T38의 제안, P20–P22) | 같은 Qwen 예측을 거절을 줄이는 목표와 거절 여부를 확인하는 목표에 재사용했을 때 서로 다른 도구 조건을 골랐고 모델의 기억은 바뀌지 않았습니다. 장기 경로와 RL 정책으로의 일반화는 별도 연구입니다. [목표 분리 계약](functional-transfer-v0.1.md#6-목표와-행동-정책의-분리) · [Qwen 목표 대조 208](../research/results/rtm-autoresearch-208.json) · [경로 선택 120](../research/results/rtm-autoresearch-120.json) |
| **기억 구조 자체의 추가 가치 검증** (P12·P23) | 실행 211에서 같은 파라미터 수와 학습 예산으로 개별 기록 슬롯에 대비한 관계 쌍 슬롯의 추가 가치를 확인했습니다. 정책의 정확한 생성 규칙이 주어지는 직접 계산은 두 방식보다 정확했습니다. 더 넓은 운영 과제로의 일반화는 남아 있습니다. [활성 용량 대조 211](../research/results/rtm-autoresearch-211.json) · [동일 정보 비교 173](../research/results/rtm-autoresearch-173.json) · [실제 운영 대조 194](../research/results/rtm-autoresearch-194.json) |

더 넓은 도구 사용 지능과 월드모델은 사용자에게 장기 연구 방향이었습니다(T06·T08). 도구 생성과 전체 모델 재학습 등은 후속 후보로 정리했고, 원래 대화에서 확정한 1.0 구현 항목으로 취급하지 않습니다. [원문의 연구 방향](thought-lineage.md#1-시간-순서와-논리-변화) · [초기 검증 후보와 장기 연구](concept-freeze-v0.3.md#5-v0와-장기-비전)

복원 구간에 앞선 v0.1 재구성에는 도구·필드·단위·데이터를 그래프로 연결해 관련 도구와 필드를 고르는 생각도 남아 있습니다. 당시 대화의 전사본은 저장소에서 확인되지 않습니다. [초기 재구성 v0.1](concept-freeze-v0.1.md#provenance-and-thought-lineage) · [원문 보존 범위](../research-history/source-manifest.md#범위와-무결성)

## 연구 성과

| 질문 | 측정 결과 | 근거 |
| --- | --- | --- |
| 기억이 실제 모델 예측에 연결되는가 | 66,625개 파라미터의 주소 지정 어댑터가 동결 Qwen3.5-0.8B-Base의 11번 층 뒤에서 관계를 읽습니다. 실제 JSON·CSV·SQLite에서 확인 관계 36건이 맞았고 재검사 후 확률 복원 오차는 0이었습니다. | [내부 어댑터 설계](observed-relation-design.md) · [실험 185](../research/results/rtm-autoresearch-185.json) |
| 최초 로그에 없던 조건을 찾는가 | 읽기 도구를 골라 32/36건의 조건을 발견하고 실제 검사로 관계를 확인했습니다. 고정 계측 순서 대조는 9/36건이었으며, 필요한 원시 계측이 제한되면 보류했습니다. | [실험 189](../research/results/rtm-autoresearch-189.json) |
| 같은 정보를 받은 베이스 모델보다 나은가 | GB10 FP32의 ZIP·TAR에서 네 조건 모두 베이스 Qwen 및 DoRA 텍스트 비교의 조건별 최선치보다 Brier가 0.00969~0.09742 낮았고, 요청 토큰은 38.89~42.42% 적었습니다. | [실험 173](../research/results/rtm-autoresearch-173.json) |
| 새 도구로 전이하는가 | Base64·INI·UTF-8과 HTTP API·MCP stdio·Flask에서 도구당 4개 일화, 총 24개 일화의 관계를 모두 확인했습니다. 보류 입력은 도구당 512건이며, 같은 비율을 텍스트로 준 Qwen보다 Brier가 낮았습니다. HTTP·MCP·Flask는 같은 이항 AND 규칙을 서로 다른 실행 경계에서 검증했습니다. | [라이브러리 평가 195](../research/results/rtm-autoresearch-195.json) · [통합 평가 196](../research/results/rtm-autoresearch-196.json) |
| 기존 가설에 없는 정책에도 학습형 기억이 유용한가 | R553의 보류 정책 512개에서 축 평균 기억의 Brier는 같은 개발 자료의 경험 빈도 직접 판독보다 0.01859 낮았습니다. 95% 쌍체 구간은 [0.00807, 0.02954]였습니다. 분포를 아는 정확 직접 판독의 Brier가 가장 낮았습니다. R554의 새 정책 576개에서도 두 분포를 정확히 열거한 판독이 같은 과거 근거를 읽은 학습형 혼합보다 정확했습니다. | [새 정책 비교 R553](../research-history/durable-learned-comparison-autoresearch.md#r553-결과) · [과거 관측 비교 R554](../research-history/durable-learned-comparison-autoresearch.md#r554-결과) |
| 실제 운영 기록에서도 이득이 있는가 | 작업 중 고정 계산 단계를 계측한 뒤, 보류 CI 작업 26건에서 평균절대오차가 단순 대조 99.96초에서 RTM 50.61~50.62초로 줄었습니다. 동일 관계를 직접 계산한 오차는 50.62초였습니다. | [실험 194](../research/results/rtm-autoresearch-194.json) |
| 최초 관측에 없던 문자열 제약을 찾는가 | 네 실제 도구에서 한계 계측을 먼저 골라 개입했고, 미사용 원문 160건을 맞혔습니다. 동일 근거를 받은 단순 대조도 160건을 맞혔고 Brier는 단순 대조 0, RTM 0.00534였습니다. | [조건 분리 412](../research/results/rtm-autoresearch-412.json) · [동일 관측 대조 414](../research/results/rtm-autoresearch-414.json) |
| 두 계측 역할을 추가 확인하면 미사용 요청을 더 읽을 수 있는가 | 새 OpenAPI·MCP 스키마에서 학습형 정답을 96건에서 192건으로 늘렸습니다. 별도 정책의 보류 시험에서도 288건 중 두 조건 정책의 192건을 모두 맞혔고 단일 조건 정책 96건은 보류했습니다. 같은 근거의 직접 규칙 비교는 두 시험에서 전체 요청을 맞혔습니다. | [동일 근거 기준선과 확인 개입](../research-history/paired-novel-schema-relations-autoresearch.md) |
| 더 넓은 입력에서 누락된 조건을 찾는가 | 여섯 옵션을 쓰는 실제 검증기에서 관계 기록은 초기 요청에 없던 활성 필드 154개를 확인했습니다. 같은 호출 예산의 직접 열거는 202개를 확인했고 예측 오차도 더 낮았습니다. 관측끼리의 연결을 보존하는 표현은 두 통제 분포의 전수 계산에서 확률이 다른 근거를 구별했습니다. | [여섯 필드 실제 개입과 표현 분석](../research-history/multi-field-relational-transfer-autoresearch.md) |
| 실행 중 정정과 복구가 가능한가 | 실제 HTTP·MCP·Flask의 근거를 서비스에서 정정해 예측을 정확히 복원했습니다. 로컬 혼합 부하에서 생존 검사 16건이 통과했고, 같은 정정 8건 중 1건만 새 리비전으로 기록됐습니다. Linux 실행에서는 강제 종료와 백업 복원 뒤에도 기억과 예측이 일치했습니다. | [제품 API 197](../research/results/rtm-autoresearch-197.json) · [혼합 부하 198](../research/results/rtm-autoresearch-198.json) · [Linux 복구](../research/results/rtm-service-release-linux-arm64-v1.json) |
| 일반 질의가 영향을 받는가 | 영어 ARC-Challenge 64개 문항의 전체 어휘 로짓과, 한국어·영어 단문 16개의 생성 토큰이 RTM 사용 전후 일치했습니다. 관련 없는 관계 기억을 강제로 삽입하는 방식은 ARC에서 개선 기준에 미달했습니다. | [ARC 실험 195](../research/results/rtm-autoresearch-195.json) · [한국어·영어 생성 198](../research/results/rtm-autoresearch-198.json) |

Brier는 이진 확률과 실제 결과의 제곱 오차 평균이며 낮을수록 좋습니다. 결과의 채택은 각 실험에서 어떤 정보를 비교군과 공유했는지, 어떤 가설 문법과 보류 조건을 사용했는지에 따라 판정합니다. [사전 등록과 판정 기준](../research-history/autoresearch-program.md)

### 채택하지 않은 결과

- 초기 학습형 Track B는 공개 M4 보류 비교의 여러 조건에서 단위 교호항과 직접 통계를 이기지 못했습니다. 실제 Git 변경 이력에서도 세 관측 결합의 예측 이득은 재현되지 않았습니다. [M4 비교](../research/results/rtm-autoresearch-125.json) · [Git 변경 이력](../research/results/rtm-autoresearch-175.json)
- 작업 시작 시점이나 짧은 초기 CI 검사를 계측한 시점의 운영 예측은 채택 기준에 미달했습니다. 고정 계산 단계 완료 후의 경로를 서비스에 적용했습니다. [시작 시점 191](../research/results/rtm-autoresearch-191.json) · [초기 계측 192](../research/results/rtm-autoresearch-192.json) · [채택 경로](autonomous-relation-memory.md#운영-시간에-사용할-관계)
- 평가한 BF16 백본에서는 작은 정정의 일부가 기대 방향으로 반영되지 않았습니다. 정정 계약을 확인한 구성에는 FP32를 적용했습니다. [BF16 전이 169](../research/results/rtm-autoresearch-169.json) · [FP32 대조 170](../research/results/rtm-autoresearch-170.json)

## 설계와 연구 기록

### 현재 설계와 배포

- [학습 가능한 내부 관계 기억](persistent-rtm.md)에는 모델 구조도, 쓰기와 정정 수식, 학습 가중치 사용과 재현 절차가 있습니다.
- [새 스키마와 조건 발견](schema-discovery.md)에는 승인된 개입, 두 비교의 결합, HTTP·MCP, 인증 및 운영 평가가 있습니다.
- [배포 후보와 운영 검증](commercial-readiness.md)에는 실제 CI 표본 확대, 실행기 권한 분리, 영속 저널, TLS, 부하, 복구 방법이 있습니다.
- [자율 관계 기억](autonomous-relation-memory.md)에서 후보 학습, 추가 계측, 개입, 정정의 전체 흐름을 확인할 수 있습니다.
- [관측 결합 설계](observed-relation-design.md)에는 모델 내부 어댑터의 수식, 데이터 흐름, 주소 지정, 정정과 캐시의 계약이 있습니다. [학습한 주소 지정 어댑터](../research/models/addressed.pt)
- [서비스 1.0 운영 문서](rtm-service.md)에는 고정 모델 리비전, 컨테이너, API, 백업과 복구 방법이 있습니다. [서비스 계약 CI](../.github/workflows/rtm-service.yml)

### 개념에서 첫 모델 실험까지

| 순서 | 문서 |
| --- | --- |
| 개념과 출처 | [개념 기준선 v0.3](concept-freeze-v0.3.md), [v0.2](concept-freeze-v0.2.md), [v0.1](concept-freeze-v0.1.md), [사고 리니지](thought-lineage.md), [원문 감사](transcript-audit-2026-11-28.md), [원문 출처 등록부](../research-history/source-manifest.md) |
| 논리와 정식화 | [논리 설계](logical-design-v0.1.md), [설계 추적성](design-traceability-v0.1.md), [정식화 노트](formalization-notes-v0.1.md), [관측·범위 계약](evidence-contract-v0.2.md), [관계 정정](relation-revision-v0.2.md), [통합 참조](integrated-memory-v0.1.md) |
| 수학과 검증 | [수학 설계 v0.2](mathematical-design-v0.2.md), [v0.1](mathematical-design-v0.1.md), [정리·반례 검증](mathematical-verification-v0.2.md), [검증 경계](verification-status-v0.2.md), [수학 설계 종료 관문](m3-exit-gate.md) |
| 검증 세부 계약 | [정보 가용성](mathematical-admission-v0.2.md), [표현력](mathematical-expressivity-v0.2.md), [불확실성](mathematical-uncertainty-v0.2.md), [역미분·최적화](mathematical-optimization-v0.2.md), [수치 정밀도](mathematical-numerical-v0.2.md), [신경 재생](mathematical-neural-replay-v0.2.md), [대조군·계산 예산](mathematical-comparators-v0.2.md) |
| 실험 설계와 식별 | [통합 설계 판정](design-integration-review-v0.1.md), [병렬 연구 트랙](parallel-research-tracks-v0.1.md), [실험 판정 기준](evaluation-plan-v0.1.md), [기능 전이 계약](functional-transfer-v0.1.md), [관계 기억 기여의 식별](memory-identification.md), [M4 평가 계약](m4-evaluation-v1.1.md) |
| 최초 GB10 기준선 | [초기 동결 설계와 구조도](pre-gb10-design-v1.0.md), [설계 검증 장부](pre-gb10-verification-v1.0.md), [GB10 장비·실험 계약](pre-gb10-experiment-v1.0.md), [당시 로드맵](research-roadmap.md) |

### 실험과 근거

- [Autoresearch 실행 결과](autoresearch-cycle-v1.md), [사전 실험 등록](../research-history/autoresearch-program.md), [병렬 실험 등록부](../research-history/parallel-experiment-register.md), [의사결정 기록](../research-history/decision-log.md), [측정 결과 파일](../research/results/)
- 후속 실험 199–200에서 기록 오류와 재전송에 대응하는 독립 실행 집계를 로컬에서 검증했다. 두 실험은 현재 서비스의 배포 검증 범위와 별도로 기록한다. [후속 연구 결과](autoresearch-cycle-v1.md#독립-실행-기록을-이용한-오류와-재전송-검증)
- 후속 실험 201–206은 실행 출처 인증, 공유 오류 탐지, 제품 API 연결을 시험했다. 기록 오류 복구와 개입 계획 후보의 채택 판정도 남겼다. [출처와 잡음 조건의 후속 연구](autoresearch-cycle-v1.md#실행-출처-검증과-잡음-조건의-개입-비교)
- 후속 실험 207–217은 학습 가능한 내부 쓰기, 새 도구 전이, 실제 Qwen과의 연결, 희소 개입에 맞춘 가중치와 자연어 기능 추출을 검증했다. [실행별 비교와 실패 기록](autoresearch-cycle-v1.md#학습형-내부-쓰기와-미경험-도구)
- 후속 실험 218–224는 최초 로그에 없던 조건과 새 조합의 발견, OpenAPI·MCP 연동, 모델의 동시 요청과 복원을 검증했다. 당시 공개 CI 표본은 6건이었고 후속 독립 구간을 더 확보했다. [결과와 적용 범위](schema-discovery.md#운영-검증-범위)
- 앞선 공개 CI 작업 26건에 이어 새 구간에서 29개 고유 커밋의 42개 작업을 재생했다. 동일 관계의 직접 계산과 차이는 약 0.01초였다. 스키마 서비스에는 10분간 32,548건의 통제 부하를 보내 SQLite 잠금, 강제 종료와 승인 증거의 복원을 검증했다. [공개 CI 후속 검증](../research/results/rtm-autoresearch-291.json) · [운영 검증과 배포 범위](commercial-readiness.md)
- 공개 CI의 별도 99개 작업에서 RTM과 직접 계산의 평균절대오차는 약 36.85초로 같았다. 실제 작업 한 건은 완료 전에 예측 해시를 GitHub에 등록하고 종료 뒤 채점했다. [전향 등록과 99건 비교](../research-history/public-ci-chronological-holdout-autoresearch.md)
- 새 조합의 가설 충돌을 보존하는 시험 294·296과 실제 영속 제품에서의 복원 시험 297을 보존했다. [실패·채택 기준과 재현 절차](../research-history/offgrid-real-transport-autoresearch.md)
- 같은 버전으로 표시된 진단 경로가 실제 경로와 달라질 때, 한 번의 실행에서 읽은 파서 표식으로 다음 검사를 고르는 후보가 통제 시험의 기준을 통과했다. 두 장애 집단에서 기존 버전 확인 대비 Brier가 각각 0.04559·0.05744 낮았다. [경로 표식과 독립 정정 재생](../research-history/diagnostic-route-revalidation-autoresearch.md#r530-결과)
- Mac과 GB10의 제품 원장은 서명된 실행 단계와 승인 계획을 대조해 값 변조와 이전 계획의 서명 재사용을 차단했다. 새 실행으로 장치별 40개 예측을 복원했다. 동일 근거의 학습형 판독은 기존 가설 판독보다 오차가 컸다. [서명·복구와 판독 비교](../research-history/diagnostic-route-revalidation-autoresearch.md#r531-결과)
- 서명된 첫 진단으로 공용 검사 또는 경로별 검사를 고르는 두 호출의 계측을 제품에 연결했다. Mac과 GB10에서 두 공급자 영수증을 묶어 원장에 기록하고, 정책 전환과 잘못된 분기의 증거를 차단했다. [제품 적응 계측 시험](../research-history/diagnostic-route-revalidation-autoresearch.md#r533-결과) · [후속 학습형 판독 비교](../research-history/durable-learned-comparison-autoresearch.md#r534r536-같은-출처에서-반복된-정상-기록에-대한-민감도)
- 새 검증기 네 개와 독립 정책 1,280개에 서명형 계측을 적용했다. 정상 정책에서 같은 호출 예산의 고정 검사 대비 Brier가 0.01952 낮았다. 같은 근거를 사용한 Qwen 관계 판독의 추가 이득은 확인되지 않았다. [Mac·GB10 보류 시험과 정확 기대 오차](../research-history/diagnostic-route-revalidation-autoresearch.md#r537-결과)
- 이전 진단 표시가 있을 때 첫 서명에서 현재 공용 검사값을 읽고, 두 번째 호출에서 별도 경로를 검사한다. 보류 정책 256개에서 기존 적응형보다 Brier가 0.00675 낮았고, 같은 두 호출을 쓴 고정 대조와 두 값 및 예측이 일치했다. [장애 조건 보류 시험과 재생](../research-history/diagnostic-route-revalidation-autoresearch.md#r538-결과)
- 다른 원인을 가르는 추가 검사를 첫 표식으로 골랐다. 장치별 보류 정책 6,144개에서 무통보 전환의 Brier가 반복 진단보다 0.01973 낮았고 정상 열화 한도를 충족했다. 같은 근거를 받은 내부 관계 판독은 정정 후 64개 개발 사례에서 복구됐으며 정확 대조 대비 추가 효용 기준에는 미달했다. [서명된 선별 개입](../research-history/diagnostic-route-revalidation-autoresearch.md#r543-결과) · [내부 상태 정정](../research-history/diagnostic-route-revalidation-autoresearch.md#r542-결과)
- 제품은 서명형 선별 진단의 순서와 검사 역할을 검증하고, 승인 채널을 첫 영수증과 두 번째 영수증에서 합칩니다. Mac과 GB10의 OpenAPI·MCP에서 장치별 보류 예측 40개가 정정, 재시작과 백업 복원 뒤에 재현됐습니다. 별도 통제 시험에서 양성 대조의 민감도와 특이도를 독립적으로 검산했습니다. [제품 복원](../research-history/diagnostic-route-revalidation-autoresearch.md#r544-결과) · [대조 품질의 경계](../research-history/diagnostic-route-revalidation-autoresearch.md#r545-결과)
- 두 조건의 순서와 0·1 표기를 바꿔 읽은 관계 기억은 보류 정책 256개에서 같은 횟수로 읽은 개별 기억보다 Brier가 0.04736 낮았다. 동일 근거의 직접 계산과의 차이는 0.00061이었다. 한 번 읽는 증류 후보는 여덟 번 읽은 교사의 성능을 유지하지 못했다. [관계와 개별 기억 비교](../research-history/durable-learned-comparison-autoresearch.md#r547-결과) · [한 번 판독 시험](../research-history/durable-learned-comparison-autoresearch.md#r548-결과)
- 같은 확률과 정정 기능을 보존한 채 관계 상태를 일괄로 쓰고 순차 조회에 재사용했다. 내부 기억에서 쓰기 한 번과 읽기 네 번의 p95가 GB10에서 70.1%, Mac에서 33.2% 감소했다. 256개 관측의 쓰기 중 추가 최대 RSS도 장치에 따라 64.18~71.55% 줄었다. [판독 비용](../research-history/durable-learned-comparison-autoresearch.md#r550-결과) · [전체 관측 한도](../research-history/durable-learned-comparison-autoresearch.md#r551-결과)
- 두 도구 중 어디를 추가로 호출할지 선택해 새 정책 384개의 Brier를 검사 추가 없음 대비 0.02790, 같은 호출 예산의 대상 고정 방식 대비 0.00236 줄였다. 별도 시험에서 두 도구의 관측을 함께 읽는 학습형 방식은 기존 학습형보다 개선됐으나, 독립 정책의 열화 한도와 같은 근거의 직접 판독 대비 채택 기준을 충족하지 못했다. [추가 검사](../research-history/cross-tool-field-alignment-autoresearch.md#r578-결과) · [공동 판독](../research-history/cross-tool-field-alignment-autoresearch.md#r580-결과)
- 훈련 때 없던 두 정책 구조의 384개 새 사례에서 보호된 학습형 전이는 훈련 문법을 쓰는 직접 열거보다 Brier가 0.01297 낮았다. 같은 학습기의 대상 단독 판독과 거리 기반 직접 판독 대비 개선은 0.01 기준에 미달했다. 두 장치에서 실제 개입과 정정을 재현했다. [새 정책 구조 보류 시험](../research-history/held-relation-topologies-autoresearch.md#r581-결과) · [남은 오차 분석](../research-history/held-relation-topologies-autoresearch.md#r582-결과)
- 네 필드 함수표의 관측 일관성을 유지하는 학습형 판독은 새 구조에서 이전 학습형보다 Brier가 0.02104 낮았다. 별도 보류 정책 384개에서 승인 조합 한 건을 추가 실행해 0.02175를 줄였다. 활성 필드 수만 쓰는 직접 대조 대비 학습 이득, 동일 예산에서 여러 필드를 함께 검사하는 이득은 사전 기준에 미달했다. [관계 판독](../research-history/conditioned-spectral-memory-autoresearch.md#r583-결과) · [실제 개입](../research-history/conditioned-spectral-memory-autoresearch.md#r586-결과)
- 정상 입력도 앞단에서 거절하는 도구에서, 기존의 서명된 단계 결과를 함께 읽으면 새 정책의 전체 Brier가 0.01346 낮았다. 기존 승인 규칙이 다른 경로에서도 유지된 집단의 열화와 동일 증거의 균등 직접 판독 대비 오차로 채택 기준에 미달했다. [실제 원인 진단](../research-history/clean-input-admission-autoresearch.md#r590-결과) · [서명 단계의 새 정책 검증](../research-history/clean-input-admission-autoresearch.md#r592-결과)
- 실행되지 않은 파서 단계는 결과를 기록하지 않고, 서명된 두 설정의 진단으로 관계를 학습했다. 새 정책 중 파서가 가려진 125건에서 한 설정만 진단한 같은 구조보다 Brier가 0.01819 낮았다. 동일 증거의 균등 직접 판독이 더 정확했다. [관계의 식별 범위](../research-history/learned-stage-memory-autoresearch.md#r595-결과) · [보류 실행](../research-history/learned-stage-memory-autoresearch.md#r597-결과)
- 개발과 보류 분할에 같은 관측이 주어져도 파서의 조건부 확률이 반대가 되는 경우를 확인했다. 새 실행으로 관계를 다시 학습하자 처음 보는 구조의 예측은 개선됐다. 보정 시 본 구조에서는 직접 빈도가 더 정확했고, 관측 일치도로 개별 경험과 관계를 합친 판독은 보류 채택 기준에 미달했다. [정확 위험 및 독립 실행 R598–R600](../research-history/stage-transfer-risk-autoresearch.md)
- 실제 실행 경로를 읽기 전용 조회로 확인하자 같은 호출 예산으로 파서를 한 번 더 검사한 경우보다 Brier가 0.03446 낮았다. 제품 원장은 그 경로를 독립적인 서명 계측으로 등록할 수 있다. 동일 근거에 대한 학습형 예측의 추가 가치는 채택 기준에 미달했다. [경로 확인과 제품 검증 R601–R603](../research-history/effective-route-memory-autoresearch.md)
- 정책이 바뀐 뒤 유지·반전·프로필 재배치·독립 구조 가설을 같은 실제 검사로 갱신했다. 반전 구간에서 기존 관계 유지의 오차를 줄였고, 전체에서는 균등 기준선을 넘지 못했다. 다양한 승인 상태를 확인하는 것이 같은 상태의 반복 검사보다 더 많은 구조를 구분할 수 있음을 전수 계산했다. [버전별 학습과 구조 식별 R604–R606](../research-history/route-local-forecast-autoresearch.md)
- 승인 조건을 능동적으로 골라 확인하면 고정 순환보다 오차가 줄었다. 같은 정책의 쌍 검사에서는 학습형 판독이 균등 기준을 넘지 못했다. 제품 원장은 서명에 담긴 정책 인스턴스가 서로 다른 검사 쌍을 거부했고, 실제 OpenAPI·MCP 공급자 설정 변경에서도 이를 재현했다. [능동 검사와 원장 계약 R607–R609](../research-history/active-approval-structure-autoresearch.md) · [실제 공급자 시험과 쌍 관측의 식별 검증 R610–R611](../research-history/physical-policy-instance-autoresearch.md)
- 승인 상태를 능동 선택하자 고정 순환보다 Brier가 0.00767 낮았고, 같은 정책의 쌍 검사에서도 학습형은 균등 기준선을 넘지 못했다. 제품에서는 적응형 검사의 두 서명이 같은 공급자 정책 인스턴스에 속하는지 선택적으로 확인한다. [능동 검사와 원장 계약 R607–R609](../research-history/active-approval-structure-autoresearch.md)
- 병렬 수학 탐색 [001](parallel-mathematical-pilot-v0.1.md), [002](parallel-mathematical-pilot-v0.2.md), [003](parallel-mathematical-pilot-v0.3.md), [004](parallel-mathematical-pilot-v0.4.md), [005](parallel-mathematical-pilot-v0.5.md), [006](parallel-mathematical-pilot-v0.6.md), [007](parallel-mathematical-pilot-v0.7.md), [008](parallel-mathematical-pilot-v0.8.md), [009](parallel-mathematical-pilot-v0.9.md), [010](parallel-mathematical-pilot-v0.10.md), [011](parallel-mathematical-pilot-v0.11.md), [012](m3-exit-gate.md#탐색-012의-관문-기여--단일-병합-게시), [013](parallel-mathematical-pilot-v0.13.md), [014](parallel-mathematical-pilot-v0.14.md), [015](parallel-mathematical-pilot-v0.15.md)
- [근거 등록부](evidence-register.md), [선행연구 감사](prior-art-audit-v0.1.md), [ToolMaster 비교](toolmaster-audit.md), [관계 수정 선행연구](revision-prior-art-v0.1.md), [기능 전이 선행연구](transfer-prior-art-v0.1.md), [강화학습과 선행연구](related-work-and-rl.md), [당시 선행연구 기록](../research-history/prior-art-lineage.md)
- [2026-12-11 정리 전 README의 주요 실험 목록](https://github.com/JDeun/relational-tool-memory/blob/b8a9e08aa9df54c1c68ab0bd19a7e700cf1ecdf0/README.md#현재-상태)
