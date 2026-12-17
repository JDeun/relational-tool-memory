# Relational Tool Memory (RTM)

RTM은 도구 경험에서 관계를 학습하는 LLM 어댑터입니다. 개별 도구 경험과 학습한 관계 슬롯을 모델 내부에 함께 보존하고, 새 관측과 정정이 들어오면 내부 쓰기를 다시 실행합니다. 허용된 실제 도구 검사로 경쟁 가설을 비교하며, 확인한 결과를 후속 예측에 씁니다. [학습형 모델 구조도와 재현](docs/persistent-rtm.md)

## 현재 상태

**원래 구상의 내부 기억 쓰기와 미경험 도구 전이를 학습형 RTM에서 구현했습니다.** 현재 학습 가중치는 네 가지 공개 검증 기능을 지원하며, 로컬 Gemma를 사용해 영어·한국어 설명을 기능 기술자로 바꾸는 선택 경로를 제공합니다. RTM 서비스 1.0은 단일 신뢰 경계의 CPU 노드에서 기존 관계 확인·판독 경로를 제공합니다. [원래 구상과 현재 검증 범위](docs/README.md#원래-구상과-현재-검증-범위) · [서비스 1.0](docs/rtm-service.md)

| 성과 | 확인한 결과 |
| --- | --- |
| 언제 다시 확인할지 판단 | [새 요청 8,192건](research-history/experience-trust.md#r923926-재확인-선택-결과)에서 예상 오차 감소로 두 번을 고르면 무작위 두 번보다 Brier가 0.56% 줄었습니다. [원인만 바꾼 후속 시험](research-history/experience-trust.md#r937944-원인만-바꾼-환경-쌍의-결과)에서 무작위 대비 이득은 불확실했습니다. [별도 8,192건](research-history/experience-trust.md#r932935-새-요청에서-재확인-선택-결과)에서 직접 선택은 무작위보다 오차가 0.38% 작았고 세 백본의 내부 보정은 채택 기준에 미달했습니다. |
| 확인 결과를 기억할 가치 | [8개 응답의 모든 조합을 재생](research-history/experience-trust.md#r1060-재확인-응답을-보존한-효과)했을 때, 변화가 있는 환경에서 확인으로 줄어든 오차의 59.5%는 이후 요청에서 발생했습니다. 안정 환경을 섞었을 때 전체 이득은 불확실했습니다. |
| 어떤 과거 경험을 남길지 판단 | [새 환경의 64쌍](research-history/experience-trust.md#r949964-새-환경의-기록-적용과-자동-조절-결과)에서 출처가 맞는 경험을 적용하면 규칙 변경 중에는 Brier가 0.00758 높아졌고 복귀 후에는 0.00543 낮아졌습니다. 변경 확률에 비례한 자동 조절은 전체 성능을 개선하지 못했습니다. [복귀 후 재사용 시험](research-history/experience-trust.md#r10161017-새-환경에서-복귀와-재사용-결과)에서도 전체 이득은 불확실했습니다. |
| 변화 경보를 기다리면 더 정확할까? | [첫 경보 시험](research-history/experience-trust.md#r10421043-첫-경보와-예측-결과)에서 안정 환경 32곳 중 1곳에서 오경보가 났고, 실제 변화는 32곳 중 21곳에서 진행 중에 감지했습니다. 경보를 기다렸다가 예측을 바꾸면 변화 중 오차가 커졌습니다. |
| 내부 보정이 정확도를 높이나? | 같은 요청의 관측 전후를 비교한 [OLMo](research-history/experience-trust.md#r983-olmo-중간-결과)와 [Qwen](research-history/experience-trust.md#r983-qwen-중간-결과)은 이전 내부 방식보다 개선됐습니다. 같은 모델에서 보정을 끈 대조보다 낫다는 증거는 아직 없습니다. |
| 미경험 도구의 기능 전이 | 대상 실행 경험을 주지 않은 네 도구의 3,072개 질의에서, 같은 크기의 활성 쓰기 모듈을 가진 개별 경험 대조보다 Brier가 0.06183에서 0.01244로 낮아졌습니다. 도구 정책을 미리 아는 직접 계산의 Brier는 0이었습니다. [용량 대조](research/results/rtm-autoresearch-211.json) |
| 실제 개입과 학습형 Qwen 기억 | 새 환경 12개에서 두 번씩 실제 도구를 실행해 경쟁 가설을 구분했습니다. 미경험 도구의 후속 예측 24건에서 기존 가중치 대비 Brier가 0.05857에서 0.00547로 낮아졌고, 정정 두 건은 예측과 가설을 정확히 복원했습니다. [종단 확인](research/results/rtm-autoresearch-215.json) |
| 자연어에서 기능 기술자 선택 | 로컬 Gemma가 영어·한국어의 알려진 기능 16건을 모두 고르고 모호하거나 무관한 설명 8건을 모두 보류했습니다. Qwen RTM을 통한 대상 구현의 실제 실행 결과는 16/16건을 맞혔습니다. [설명에서 실행 예측까지](research/results/rtm-autoresearch-217.json) |
| 도구 관계의 발견과 정정 | 최초 원장에 없던 조건을 32/36건에서 계측했습니다. 새 라이브러리·HTTP·MCP·Flask 평가에서는 24개 일화의 관계를 모두 확인했습니다. [발견 실험](research/results/rtm-autoresearch-189.json) · [도구 전이 결과](docs/README.md#연구-성과) |
| 베이스 모델과의 비교 | 독립 ZIP·TAR 평가에서 같은 정보를 준 Qwen 및 DoRA 텍스트 비교 중 가장 좋은 방식보다 Brier가 0.00969~0.09742 낮았고, 입력 토큰은 38.89~42.42% 적었습니다. [동일 정보 비교](research/results/rtm-autoresearch-173.json) |
| 변경 근거를 읽은 새 도구 예측 | Mac과 GB10에서 새 도구 네 가지의 보류 요청 1,024건으로 사전 기준을 통과했습니다. 같은 변경 증거를 받은 직접 계산과 경험 빈도의 Brier는 각각 0.16854와 0.15867, 학습형 RTM은 0.15400이었습니다. 미학습 구조에서도 두 대조보다 개선됐습니다. [독립 시험 및 적용 범위](research-history/held-parser-memory-autoresearch.md#r665-결과) |
| 공개 CI 보류 평가 | 별도 공개 CI 구간의 고유 커밋 71개에 속한 작업 99건을 재생했습니다. 평균절대오차는 RTM 36.85초, 동일 관계의 직접 계산 36.86초, 최근 기록 평균 103.75초였습니다. [공개 CI 재생 결과](research/results/rtm-autoresearch-420.json) |
| 새 조건과 도구 스키마 | 처음 로그에 없던 수치 조건을 24/24 환경에서 찾았습니다. 운영자가 활성화한 두 실제 OpenAPI·MCP 스코프에서 범위 안 새 조합 24건을 맞혔고, 가설이 충돌한 20건은 모두 보류했습니다. [발견과 스키마 경로](docs/schema-discovery.md) · [영속 서비스 검증](research/results/rtm-autoresearch-297.json) |
| 실행 문맥에서 관계 발견과 복구 | OpenAPI·MCP에서 승인 문맥의 경계를 찾아 공동 미사용 요청 69건을 모두 맞혔습니다. 같은 초기 관측과 추가 호출 횟수를 받은 고정 순서 비교군은 12건을 맞히고 57건을 보류했습니다. 경계 근거 철회 후 적응 검사 순서를 바꾸자 실제 복구 호출이 10건에서 5건으로 줄었습니다. [동일 예산 비교](research-history/physical-policy-instance-autoresearch.md#r643-결과) · [복구 호출 비교](research-history/physical-policy-instance-autoresearch.md#r645-결과) |
| 함께 작동하는 두 조건 | 승인된 요청 본문과 실행 문맥의 두 수치 조건을 독립적인 실제 검사로 확인했습니다. OpenAPI·MCP의 미사용 요청 155건을 모두 맞혔고, 같은 횟수를 실행한 고정 순서 비교군은 7건을 맞혔습니다. [복합 조건의 발견과 복구](research-history/compound-request-conditions-autoresearch.md#r651-결과) |
| 다국어 대화에서 도구 입력으로 | 네 언어에서 등록한 중첩 스키마의 확정 초안 16건을 실제 OpenAPI·MCP에 전달해 예측과 결과를 맞혔습니다. 미확정 입력 24건은 보류했습니다. GB10에서 16건을 재생했고 호출 직전 바뀐 정책도 실행 전에 차단했습니다. [다국어와 GB10 시험](research-history/schema-pinned-workflow-payload-autoresearch.md) |

승인된 스키마와 입력을 쓰는 Linux 단일 노드에서 배포 후보를 검증했습니다. GB10에서 두 서비스를 별도 원장으로 운영해 15분 동안 일반 예측 43,044건과 비교 수집을 처리했고, 한 서비스의 강제 종료 중에도 다른 서비스가 예측을 제공했습니다. 선택형 로컬 대화 API는 네 언어 공개 독해와 읽기 전용 RTM 예측 연결을 지원합니다. 연구 완료 판정은 Mac과 GB10에서 재현할 수 있는 공개·통제 시험을 기준으로 삼으며, 실제 고객 트래픽과 고객 환경에 접근해야 검증할 수 있는 조건은 범위에서 제외합니다. [배포 범위와 검증 결과](docs/commercial-readiness.md)

새 스키마에서 읽은 조건과 실제 개입을 학습형 관계 기억에 기록하고, 정정과 백업 복원 후 예측을 되살렸습니다. 같은 원장 리비전의 전향 평가에서 학습형 단독 판독은 320건의 혼합 집단에서 구조 판독보다 Brier 점수가 높았습니다. 구조 판독이 보류할 때만 학습형을 쓰는 방식은 통제 배치 20건을 정확히 보완했지만, 별도의 330건 보류 배치에서는 보완이 0건이었습니다. 운영 기본값은 구조 판독이며, 두 판독의 비교는 승인된 섀도 범위에서 할 수 있습니다. [전향 비교](research-history/prospective-hypothesis-shadow-autoresearch.md) · [보완 방식과 적용 한계](research-history/structural-hypothesis-fallback-autoresearch.md)

OpenAPI·MCP 경로는 실행 트랜잭션에서 정책 버전을 확인하고 예측 요청에 일치하는 영수증만 채점합니다. GB10 ARM64의 디스크 부하 시험에서 15분 동안 실제 동작 172,115건에 불일치가 없었고, 전체 p95는 34.93ms였습니다. 재시작 뒤 영수증 12건을 재실행 없이 각각 한 번 복구했습니다. [조건부 실행 및 운영 검증](docs/commercial-readiness.md#도구-정책-버전으로-실행을-제한하는-예측) · [GB10 집계](research/results/rtm-autoresearch-447.json)

별도의 정책 버전 비교에서는 OpenAPI·MCP의 미관측 수량 한계까지 포함한 실행 결과 156건을 모두 맞혔고, 정책 충돌 12건을 실행 전에 차단했습니다. 사전 관측을 이용한 독립 빈도 비교군의 Brier 0.24519에 대해 RTM은 0.00537이었습니다. 통제 시험의 수치 기준과 등록 목록 검증을 통과했습니다. [비교 결과와 적용 범위](research-history/version-bound-external-reference-autoresearch.md)

## 문서 읽는 순서

| 확인할 내용 | 문서 |
| --- | --- |
| 성과, 실패와 완료 범위 | [연구 성과와 문서 목록](docs/README.md) |
| 학습 가능한 내부 쓰기와 기능 전이 | [모델 구조, 수식, 가중치 사용과 재현](docs/persistent-rtm.md) |
| 관측에 없던 조건, API·MCP와 동시 요청 | [스키마 기반 가설 발견과 HTTP 예측](docs/schema-discovery.md) |
| 실제 CI 표본, 내구성, 배포와 복원 | [배포 후보 및 운영 검증](docs/commercial-readiness.md) |
| 관계 발견, 개입과 Qwen 내부 결합 | [자율 관계 기억 구조도](docs/autonomous-relation-memory.md#구조) · [관계 어댑터와 수학적 계약](docs/observed-relation-design.md) |
| API, 컨테이너와 복구 | [RTM 서비스 1.0 운영 문서](docs/rtm-service.md) |
| Qwen·Gemma·OLMo 이식과 공개 벤치마크 | [백본·크기 비교와 새 도구 실행 시험](research-history/cross-backbone-autoresearch.md) |
| 최초 개념·설계·검증에서 현재까지 | [설계와 연구 기록의 읽는 순서](docs/README.md#설계와-연구-기록) |

## 로컬 검증

```sh
node research/reference/freeze-feasibility-v1.mjs
node research/reference/freeze-gold-evaluation-v1.1.mjs
node research/runtime/check-parity.mjs cpu
```

앞의 두 명령은 Node만 필요합니다. CPU 대조는 PyTorch가 설치된 Python을 사용하며 `PYTHON`으로 실행 경로를 지정할 수 있습니다. 실제 Qwen과 HTTP 서비스의 재현은 해당 환경의 설치·실행 문서를 따릅니다. [연구 검증 워크플로](.github/workflows/research-contract.yml) · [로컬 서비스와 모델 준비](docs/rtm-service.md#모델과-시작)

## 연구 기록

기준선, 후보와 채택 기준을 평가 전에 고정하고, 성공·실패와 판단 근거를 보존했습니다. [Autoresearch 전체 결과](docs/autoresearch-cycle-v1.md) · [사전 등록](research-history/autoresearch-program.md) · [실험 등록부](research-history/parallel-experiment-register.md) · [의사결정 기록](research-history/decision-log.md)

Qwen·Gemma·OLMo의 여덟 백본에서 RTM을 시험했습니다. 0.8B부터 12B까지 ARC-Challenge·MMLU·Belebele·GSM8K를 평가했고, 두 독립 OpenAPI·MCP 시험에서 예측을 봉인한 뒤 실제 결과 2,048건을 채점했습니다. 두 번째 시험에서 대형 백본 네 종이 직접 구조와 경험 빈도 대비 기준을 통과했습니다. [백본별 점수, 실험 기준과 원본 기록](research-history/cross-backbone-autoresearch.md)

내부 판독의 추가 이득을 확인하기 위해 같은 관계 분포의 정확 합산과 직접 보정을 대조로 사용했습니다. 미달 사례와, 두 원인을 구분할 수 없는 관측을 기억 갱신에서 분리한 결과를 기록했습니다. [내부 판독과 정확 합산 비교](research-history/internal-rtm-readout-autoresearch.md)

한 번의 검사 기회가 있을 때 Qwen의 승인 문구 판단은 선택에 도움이 됐습니다. 같은 문구 판단을 사용하면 내부 RTM과 직접 계산의 차이는 불확실했습니다. [검사 선택과 내부 RTM 실험](research-history/active-internal-rtm.md)

도구를 다시 확인할 기회가 두 번에 한 번이라면, 검사로 예측 오차가 얼마나 줄어들지 계산해 선택하는 방식이 목표의 불확실성만 보고 고르는 방식보다 유리했습니다. 새 요청 2,048건에서 Brier가 0.17488에서 0.16878로 낮아졌습니다. [검사 시점 선택](research-history/experience-trust.md#r726727-전향-결과)

별도의 전향 시험 2,048건에서 검사 기회를 64회 전체에 배분하자 같은 예산으로 두 요청마다 한 번씩 검사할 때보다 Brier가 0.17701에서 0.16945로 줄었습니다. 매번 검사하면 0.16728이었습니다. [동적 배분 결과와 한계](research-history/experience-trust.md#r729730-전향-결과)

기존 규칙의 일부를 재사용하면 같은 유형의 변경을 파악하는 데 도움이 됐습니다. 규칙의 유형까지 바뀌면 이 가정이 오히려 예측을 악화시켰습니다. 동결 OLMo 12개 시험에서 기억을 주입하면 같은 판독기에서 기억을 제거한 경우보다 개선됐지만 동일한 기억을 직접 계산한 방식보다 우수하다는 기준은 한 번도 통과하지 못했습니다. [경험 신뢰도와 기억 제거 시험](research-history/experience-trust.md)

**과거의 규칙과 새 검사가 충돌하면 어떻게 할까?** 통제한 OpenAPI·MCP 시험에서 실제 규칙 변경과 검사 경로 오류를 구분했습니다. 변동 조건 1,024건에서 유용한 시점에 독립 경로로 확인하면 같은 경로 반복 대비 Brier가 0.18108에서 0.17487로 내려갔습니다. 별도 2,048건에서 재확인 자체도 틀릴 가능성을 허용하자 0.16682에서 0.16411로 내려갔습니다. 동일한 기억을 주입한 OLMo는 0.16457이었습니다. 이 두 실험에서 얻은 개선은 검사 선택과 신뢰도 계산으로 설명됩니다. [독립 확인 결과](research-history/experience-trust.md#r736737-전향-결과) · [오류가 있는 재확인](research-history/experience-trust.md#r741742-독립-시험-결과)

과거 경험의 출처가 맞는 경우와 틀린 경우에 같은 가중치를 준 2,048건에서 새 증거로 신뢰도를 갱신하면 Brier가 0.17479였습니다. 항상 사용하면 0.19742, 항상 무시하면 0.17788이었습니다. [신뢰도별 비교](research-history/experience-trust.md#r747749-전향-결과)

**과거 기록의 출처를 알려 주는 안내 자체가 틀릴 때**도 시험했습니다. [새 목표 2,048건 중 초기 256건](research-history/experience-trust.md#r795796-결과)에서 가상 안내의 정확도가 급변하면 최근 관측에 더 빨리 적응한 방식이 전 기간 누적보다 직후 여덟 환경의 Brier를 약 0.007 줄였습니다. 첫 환경에서는 안내를 무시할 때보다 0.0043~0.0055 나빴습니다. [같은 원칙을 Qwen과 OLMo에 적용한 실험](research-history/experience-trust.md#r798-결과)에서 내부 주입의 추가 이득은 확인되지 않았습니다.

[별도 전향 시험](research-history/experience-trust.md#r803804-결과)에서는 같은 안내 체계를 쓰는 네 환경의 현재 관측을 비교했습니다. 과거와 다른 세 환경의 판단이 일치할 때만 과거를 더 반영하면, 품질 급변 직후 과거만 쓰는 방식보다 Brier가 0.00738~0.00749 낮았습니다. 서로 다른 품질의 안내를 하나로 묶으면 안내 무시보다 0.00096 나빴습니다. 네 환경이 같은 단계에 도달해야 하는 직접 계산 정책입니다.

[어떤 도구끼리 경험을 공유할지 추정한 독립 시험](research-history/experience-trust.md#r806807-결과)은 기준에 미달했습니다. 서로 다른 품질의 안내가 섞이면 전부 묶는 방식보다 Brier가 0.000945 낮았지만, 각각 따로 관리하는 방식보다 0.000086 높았습니다. 출처별로 품질이 같다고 볼 근거가 약할 때에는 정보를 합치기 전에 분리한 방식과 비교해야 합니다.

**신뢰도 점수만 조정하는 방법의 한계도 확인했습니다.** [같은 요청에 서로 다른 과거를 준 비교](research-history/experience-trust.md#r786-결과)에서 신뢰도가 50% 이하인 기록을 보류하면 잘못 연결된 기록의 피해가 줄었지만, 올바른 기록을 덜 활용한 손실이 더 컸습니다. [세 자료의 목표 6,144건](research-history/experience-trust.md#r788-결과)에서 정답을 미리 보고도 신뢰도에 따라 사용 비중이 낮아지지 않는 공통 규칙으로 얻을 수 있는 최대 개선은 약 0.000172였습니다. 행동과 두 경로의 예측을 고정한 결과입니다.

여러 도구에 걸쳐 기록 품질이 바뀌는 경우에는 도구를 만나는 순서에 따라 결과가 달라졌습니다. 처음 지정한 순서는 일곱 기준을 통과했지만 같은 32개 환경의 순서를 바꿨을 때는 1,024개 중 322개(31.4%)만 모두 통과했습니다. [순서에 따른 한계](research-history/experience-trust.md#r769-순서-민감도-결과)

출처가 맞아도 실행 규칙이 바뀌면 예전 경험을 쓰는 데 주의해야 합니다. [실제 원인을 알려 준 진단](research-history/experience-trust.md#r778-결과)에서는 두 집단 모두 오차가 약 0.00343 줄었습니다. 같은 원인을 관측만으로 판단하도록 [Qwen과 OLMo에 내부 보정을 추가한 실험](research-history/experience-trust.md#r779-결과)에서는 직접 계산을 이기지 못했습니다. [어떤 항목을 다시 확인할지 선택한 독립 시험](research-history/experience-trust.md#r780781-결과)은 개선 폭이 기준에 못 미쳤습니다. [내부 기억으로 확인 항목을 고른 개발 실험](research-history/experience-trust.md#r783-결과)에서는 Qwen의 평균 오차가 조금 줄었지만 미학습 유형에서는 증가했습니다.

**원래 규칙이 돌아왔을 때는 과거 기록이 유용했습니다.** [기존 요청 24,576건의 시간 순서 재생](research-history/experience-trust.md#r908-직접-계산과-복귀-결과)에서 출처가 맞는 경험을 사용하면 규칙 복귀 후 1,423건의 Brier가 일괄 제외보다 0.00533 낮았습니다. 규칙이 바뀐 동안에는 시험 집합마다 방향이 달랐습니다. 복귀 시점은 채점에만 사용했고 모델이 스스로 그 시점을 감지하는 능력은 아직 확인되지 않았습니다.

**기억을 복원하는 기능과 도구 예측 성능을 따로 검증했습니다.** [OLMo·Qwen·Gemma의 원인별 내부 갱신](research-history/experience-trust.md#r912979980-세-백본-완료)은 근거를 철회하고 다시 적용했을 때 이전 출력을 복원했습니다. 같은 24,576건을 세 집합으로 나누면 세 모델 모두 모든 집합에서 내부 갱신을 끈 경우보다 평균 오차가 컸습니다. 아홉 비교 중 네 곳은 95% 구간 전체가 손해였습니다.

[세 모델 모두 과거 경험을 의심한 시점](research-history/experience-trust.md#r997-완전-제외-결과)에 그 경험을 완전히 제외하면 세 집합 모두 오차가 커졌습니다. [재확인 위치를 고른 OLMo 실험](research-history/experience-trust.md#r10001001-olmo의-수치-동률과-재확인-후-선택-결과)에서는 첫 응답 전에 수학적으로 같은 두 확률을 비교했습니다. 덧셈 순서만 바꿔도 384개 환경 중 65곳에서 선택이 바뀌었습니다. 실제 응답 이후에만 원인 판단을 사용하자 기존의 작은 평균 개선도 사라졌습니다.

[기록 하나를 뺐을 때와 넣었을 때의 차이를 학습한 실험](research-history/experience-trust.md#r1006-직접-학습-결과와-r1007-실행-방법)에서 출처가 맞는 경험을 계속 쓰는 경우와 비교했습니다. 규칙 변경 중에는 Brier가 0.00205 줄었지만 검사 오류 중에는 0.00096 늘었습니다. [복귀 뒤의 손실](research-history/experience-trust.md#r1008-신뢰-조절-이득의-분해)까지 합치면 자동으로 경험을 약화하는 방식의 이득은 불확실했습니다.

[세 모델의 예측을 미리 공개한 후속 시험](research-history/experience-trust.md#r886889-새-요청-결과)에서 새 요청 8,192건 중 초기 1,024건의 Brier는 기록 출처를 확인하자 0.18671에서 0.18136으로 2.86% 줄었습니다. [모의 신호를 더한 별도 비교](research-history/experience-trust.md#r890-신뢰-구간별-결과)에서는 출처가 맞을 확률이 20% 미만이면 배제, 80% 초과면 사용이 두 선택 중 유리했습니다. 중간 구간의 최선은 확정하지 못했습니다. 같은 모의 신호에서 직접 계산 0.18357, 내부 보정을 더한 Gemma 0.18359, Qwen 0.18372, OLMo 0.18395로 세 모델 모두 추가 이득은 확인되지 않았습니다.

[예측을 먼저 공개한 새 요청 시험](research-history/experience-trust.md#r848851-독립-요청-시험-결과)에서 8,192건 중 초기 1,024건을 평가했습니다. 같은 요청에서 맞는 과거를 확인해 반영하면 확인 전보다 Brier가 0.00426, 잘못 연결된 과거를 확인해 배제하면 0.00467 낮아졌습니다. 확인 대상을 고정한 별도 비교에서는 직접 계산 0.19484, 내부 보정과 결합한 Qwen 0.19461, OLMo 0.19496이었습니다. 두 모델 모두 추가 이득 기준을 충족하지 못했습니다.

[잘못 연결된 과거를 다른 서명 기록으로 교체](research-history/experience-trust.md#r867-결과)하면 확인 후 확률이 같아도 기존 내부 보정은 1,024건 중 OLMo 74건, Qwen 66건에서 50% 기준 판단이 바뀌었습니다. 원본을 다시 주면 모두 복원됐습니다. [정정한 확률만 쓰는 새 방식](research-history/experience-trust.md#r868-결과)은 잘못된 내용의 영향을 차단했지만 두 집합에서 모두 직접 계산보다 오차가 컸습니다. [모의 출처 신호 시험](research-history/experience-trust.md#r869-결과)에서는 같은 기록의 복제본을 독립 증거로 세는 것이 신호를 무시할 때보다 나빴습니다.

**내부 어댑터의 추가 이득은 아직 입증되지 않았습니다.** 합성 입력에서 관계 방향을 읽는 정확도는 Qwen과 OLMo에서 개선됐습니다. 새 환경에서 재확인한 256개 요청에서는 직접 계산 0.13009, OLMo 0.13549, Qwen 0.13706으로 직접 계산의 예측 오차가 가장 작았습니다. [별도 256건의 Qwen 시험](research-history/experience-trust.md#r772773-결과)에서도 현재 요청과 관련된 정보만 골라 넣었을 때의 오차가 0.12122로 직접 계산 0.11872보다 높았습니다. [관계 판독 실험](research-history/experience-trust.md#r750-결과) · [새 실행과 혼합 예측의 한계](research-history/experience-trust.md#r756758-독립-시험-결과) · [45,312개 목표 요청의 실험 구성](research-history/experience-trust.md#실험-단위와-재현)

[두 경험을 함께 판단하는 전향 시험](research-history/experience-trust.md#r820821-결과)에서 초기 256개의 Brier는 과거 무시 0.21508, 관계 확률 직접 계산 0.20115, 같은 크기의 이차 보정기를 쓴 직접 계산 0.20835, Qwen 내부 보정 0.20443, OLMo 내부 보정 0.20591이었습니다. 두 모델 모두 학습한 직접 보정기보다 나았지만, 보정 없이 계산한 관계 확률이 가장 정확했습니다. 두 기록이 모두 잘못 연결된 경우에는 과거를 무시하는 편이 유리했습니다.

[네 도구 집합에서 반복한 출처 확인](research-history/experience-trust.md#r827830-결과)에서는 초기 1,024개의 평균 오차가 확인하지 않을 때 0.19761, 두 기록 중 하나를 균등하게 확인할 때 0.19210, Qwen이 확인 대상을 고르면 0.19105였습니다. 같은 검사 예산의 직접 선형 선택은 0.19085였습니다. 과거 증빙을 확인하는 효과와 모델 내부에서 선택하는 효과를 구분해야 합니다.

[모델 내부의 기억 갱신을 직접 학습한 실험](research-history/experience-trust.md#r840841-결과)에서는 두 모델 모두 근거를 철회하거나 다시 넣을 때 이전 출력을 정확히 복원했습니다. 확인 대상을 미리 정한 개발 자료 1,024개에서 Qwen의 오차는 0.20878에서 0.20741로, OLMo는 0.20848에서 0.20760으로 줄었습니다. 같은 정보로 이전 상황과 정정량의 관계를 직접 계산한 방식은 0.18963으로 더 정확했습니다. [직접 계산과 내부 보정을 결합](research-history/experience-trust.md#r843-재학습-결과)하면 OLMo 0.18953, Qwen 0.18965였습니다. 두 모델 모두 직접 계산 대비 이득의 95% 구간에 0이 포함됐습니다.

[경험의 출처를 바꾼 비교](research-history/experience-trust.md#r844-결과)에서 잘못 연결된 경험을 쓸 때의 손실이 맞는 경험을 버릴 때의 약 4배였습니다. [출처 확인 신호의 모의시험](research-history/experience-trust.md#r846-결과)에서는 신호 품질이 일정할 때 과거 검증 기록이 도움이 됐고, 급격히 나빠지면 오히려 오래된 기록이 많을수록 손해가 커졌습니다.
