# RTM 연구 결정 기록

작성: 2026-11-28. 아래는 복원된 원 대화 이후의 연구 관리·설계 제안 기록이다. 과거 사용자 발언으로 소급하지 않으며, 개별 수식 후보의 명시 승인을 가정하지 않는다. 원문은 [T01~T38](transcripts/2026-11-28-rtm.md).

| ID | 결정/제안 | 근거 | 상태 / 재검토 조건 |
| --- | --- | --- | --- |
| D-001 | 원문, 사고 리니지, 개념 및 알고리즘 버전을 분리 보존 | 사용자 요청, T35, [원문 감사](../docs/transcript-audit-2026-11-28.md) | 적용. 새 대화는 별도 추가 |
| D-002 | M1~M8을 상위 이슈로 관리 | 연구 단계 및 종료 관문 필요; 네이티브 milestone 연결 제약 | 운영 대안 적용; 네이티브 기능 확보 시 중복 없이 이관 |
| D-003 | 외부 그래프·텍스트·통계 메모리와 내부 결합을 비교 | [ToolAtlas/KATE/Engram 비교](../docs/prior-art-audit-v0.1.md) | 연구 가설. 단순 대조군 동등 시 복잡성 축소 |
| D-004 | M4는 LLM 없이 메모리 단독 검증, 이후 M5/M6 분리 | 모델 언어 능력·샘플링 효과와 기억 효과를 분리하려는 후속 계획 | 제안된 실행 순서, 성능 미검증 |
| D-005 | 고정 슬롯/가산형 v0.1을 역사적 후보로 유지하고 scope·시간·반복 의존성 문제 우선 해결 | [추적성 감사](../docs/design-traceability-v0.1.md), [정식화 메모](../docs/formalization-notes-v0.1.md) | 수정 후보, 아직 동결 아님 |
| D-006 | 가산형 정확 제외 재계산은 기본 계약이지 연구 신규성/학습 성과 아님 | 고정 기여분의 단순 합산 성질 및 기존 revision/aggregation 연구 위험 | 연구 주장 제한. M1에서 근거·선행성 검증 |
| D-007 | P10, P15, P16 등 장기 요구를 V0에서 완전 구현했다고 주장하지 않음 | v0.3, P01~P23 감사 | 적용 범위 명시. 단계별 별도 테스트 후 주장 변경 |

| D-008 | 관측·유효 구간·commit 시각·snapshot seq 분리; 정확/명시 기능 전이 범위 | [evidence 계약 v0.2](../docs/evidence-contract-v0.2.md), 시간/범위 반례 | 후보, 참조 검증 통과; 전체 schema/policy 미완료 |
| D-009 | group-normalized contribution 및 바뀐 그룹 전체의 차분 적용 | [관계 정정 v0.2](../docs/relation-revision-v0.2.md), [검증 JSON](../research/results/evidence-contract-v0.2.json) | 32 tests/2,000 transitions; ρ=1의 타당성 및 비용은 미검증 |
| D-010 | TMS/AGM, provenance, IVM, bitemporal 및 unlearning의 선행성을 연구 경계로 추가 | [선행연구 감사](../docs/revision-prior-art-v0.1.md) | 초록 수준; 전체 방법/코드 및 신규성 감사 미완료 |

| D-011 | 공개 descriptor 및 사전 관측 조건의 동등성으로 제한된 기능 전이 baseline; 미래 policy/prior 및 query outcome 차단 | [기능 전이 계약](../docs/functional-transfer-v0.1.md) | 합성 fixture 후보, learned transfer 아님. 실제 descriptor provenance·split 및 replay 통합 남음 |
| D-012 | group-smoothed categorical outcome, missing mass, prior 대비 관측·기권·validation threshold; 원인 추론과 utility 분리 | [기능 전이 계약](../docs/functional-transfer-v0.1.md), [47개 검증 기록](../research/results/outcome-transfer-v0.1.json) | 후보, 실험적 calibration 및 다목표 정책 효과 미검증 |
| D-013 | affordance, domain adaptation, successor features, calibration/rejection의 선행성을 P08/P09/P19/P20~22 연구 경계로 추가 | [전이 선행연구](../docs/transfer-prior-art-v0.1.md) | 초록/부분 자료; 독립 신규성 및 전체 알고리즘 비교 미완료 |

| D-014 | 기존 evidence/outcome 함수 직접 결합, append-only registry와 capture snapshot에서 적격 기여 재구성; 단일 실행 객체의 atomic validation | [통합 참조](../docs/integrated-memory-v0.1.md) | 후보. 실제 지속성·동시성·source 인증·raw provenance 미구현 |
| D-015 | 통합 예측에서 categorical grouped delta와 full recomputation을 대조하고 목표별 utility 순위를 분리 | [통합 검증](../research/results/integrated-memory-v0.1.json) | V8 fixture 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46113643278) 통과; 실제 학습/전이/효용 미검증 |

| D-016 | 사용자 요구에 따라 M3 수학 설계를 명시적 종료 관문으로 관리하며 성능 실험 M4로 이동 금지 | [M3 종료 관문](../docs/m3-exit-gate.md) | 적용. M3 미종료; 남은 blocker를 해결해야 함 |
| D-017 | V0 standalone 수학 후보: 9 fields/36 pair kernel, group-normalized E/R, positive epsilon, probability floor, frozen prior, projected optimization | [수학 v0.2](../docs/mathematical-design-v0.2.md) | 후속 설계 제안, 최종 동결 전; 실제 학습·일반화·LLM 및 P15/P16 장기 연구 미검증 |
| D-018 | exact rational, reduced derivative 및 full tensor directional witness로 수학 계약 검증; proof/finite check/효용 구분 | [검증](../docs/mathematical-verification-v0.2.md) | V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46114719611) 성공; 남은 수학 감사 필요 |

| D-019 | v0.2 독립 vector/scalar reverse AD 대조 및 sigmoid/tanh 안정 도함수 보충, projected optimizer의 수치 종료 상태 명시 | [수학 최적화 보충](../docs/mathematical-optimization-v0.2.md), [검증 JSON](../research/results/math-backward-v0.2.json) | 57,006 좌표 및 14 test groups V8 통과; [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46115277882) success. optimizer tolerance/budget은 이번 계약 후보, 최종 동결 전. 실제 학습·M4 금지 |

| D-020 | 공통 broad admissibility와 exact match 분리, 선행 capture와 train-fit vocabulary/별도 label cutoff의 단일 replay 계약 | [정보 가용성](../docs/mathematical-admission-v0.2.md) | 후보, 16 witness V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116019172) 통과; raw source/전체 partition·budget/training freeze 미완료 |
| D-021 | pair kernel의 marginal 대비 구분 신호는 인정하되 unrestricted hierarchical set pooling보다 큰 표현력 주장 금지; generic 및 width/parameter controls 정의 | [표현력/대조군](../docs/mathematical-expressivity-v0.2.md) | T12/T13 논증 및 15 pair/12 oracle fixture 확인. finite comparator/compute·학습 성능 미검증. M4 금지 |

| D-022 | group-uniform estimand, missing-label sharp partial bounds, fixed-grid group-ratio risk upper를 분리 정의 | [불확실성](../docs/mathematical-uncertainty-v0.2.md) | 조건부 수학 후보, 10/10 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445). 실제 gate/cluster/frozen grid 및 calibration 미검증 |
| D-023 | rounded binary64 contribution의 정확 dyadic accumulator를 correctness oracle 후보로 정의; full replay 및 aggregation rounding bound | [수치 집계](../docs/mathematical-numerical-v0.2.md) | 9/9 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445), 600 transitions/3 full-shape. 기존 forward/backward 미변경, 속도/전체 수치오차 미검증 |

| D-024 | ER/EG/EG4 및 자연/width ablation의 유한 graph·역미분·statistical common-denominator controls 정의 | [유한 대조군](../docs/mathematical-comparators-v0.2.md) | 151,884 gradient 좌표/12 V8 test groups 확인. 학습·효용 미검증 |
| D-025 | shape-derived arithmetic proxy U 및 공통 budget cap, 모든 objective/gradient trial의 reserve/거부 비용 부과 | [계산 예산 계약](../docs/mathematical-comparators-v0.2.md#6-동일-계산-예산과-optimizer-계약) | 특수 연산 가중치 8과 relative cap grid는 후보; 실제 frozen batch/compute profile 및 최종 동결 전. M4 금지 |

| D-026 | 실제 E/R rounded contribution을 inference-only exact group replay에 연결; cache dependency에 parameter 내용 및 registry revision을 포함 | [neural replay](../docs/mathematical-neural-replay-v0.2.md) | 43 inference/52,503 좌표/7 fixture groups V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46120756466) 통과. 기존 학습 AD 및 개념 보존; production cache 최적화 및 전체 numerical bound 미검증. M4 금지 |

| D-027 | 사용자 방향에 따라 기존 query-conditioned A와 원래 개념 기반 persistent relation B를 병렬 검증 | [공통 계약](../docs/parallel-research-tracks-v0.1.md), [#14](https://github.com/JDeun/relational-tool-memory/issues/14), [#15](https://github.com/JDeun/relational-tool-memory/issues/15) | 연구 관리 결정. B 수식은 인터페이스 후보, 구체 구조/갱신 및 결과 미확정. 기존 v0.2·원문 보존. M4 차단 유지 |

이 기록은 개념 v0.3을 수정하지 않는다. 다음 버전에서는 승인/채택 여부, 근거 링크, 영향 받는 테스트를 추가한다.

| D-028 | 두 트랙의 M3 탐색 001 실행 및 실험 등록부 도입; A 퇴화 반례와 B1 단순 persistent cell state의 통계 동등성을 기록 | [탐색 001](../docs/parallel-mathematical-pilot-v0.1.md), [등록부](parallel-experiment-register.md) | 7/7 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46121968750). B2 fixed predictive rules는 후보이며 causal identification/structure discovery 아님. M4 차단 유지 |

| D-029 | A paired NLL+margin을 독립 수학 후보로 검증하되 R 사용 및 퇴화 탈출을 보장하지 않음을 기록 | [탐색 002](../docs/parallel-mathematical-pilot-v0.2.md) T21 | 모델 기본 objective 변경 없음, 실제 fitting 미실행 |
| D-030 | B 유한 공개 predicate grammar의 ADD/RETIRE/REACTIVATE와 ordered replay, actual committedAt validity 사용 | [탐색 002](../docs/parallel-mathematical-pilot-v0.2.md) T22 | 후보 정책, 초기 실패와 threshold 변경 보존. 새 변수·인과 발견 또는 posterior 아님; M3 미종료 |

D-029/D-030 후속 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46122733542): 14개 검증 step 성공. 초기 실패 artifact 보존. M3 유지.

| D-031 | A actual gate 및 B fixed predictive rule mixture/JS와 엄격한 structure path lineage read를 별도 검증 후보로 연결 | [탐색 003](../docs/parallel-mathematical-pilot-v0.3.md) T23–T25 | 현재 부적격 과거 구조 의존성이 있으면 기권. Fresh epoch는 별도 정책, 자동 partial invalidation 미구현 |
| D-032 | 양쪽 fixed family의 frozen registry/parameter/grid, first-complete validation-label cutoff, conditional alpha 분배 | [탐색 003 §4](../docs/parallel-mathematical-pilot-v0.3.md#4-ab-002--불변-평가-artifact의-초기-계약과-family-wise-threshold-accounting) | 10/10 V8. fixture 설정이며 실제 독립 표본/학습/효용 검증 및 최종 동결 아님 |

D-031/D-032 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46123421045): 15개 검증 step 성공. 설계 미동결, M3 유지.

| D-033 | A의 제한된 E 요약 충돌과 R-specific readout signal을 실제 그래프로 검증하고 richer E-only 반례를 보존 | [탐색 004](../docs/parallel-mathematical-pilot-v0.4.md) T26 | 표현력 존재 fixture. R 독점적 표현력/학습 우위 및 새로운 loss 채택 아님 |
| D-034 | B current-revision projected ordered history 및 unchanged prefix reuse/affected suffix replay 후보 | [탐색 004](../docs/parallel-mathematical-pilot-v0.4.md) T27 | 이전 publication 보존, 구조적 적격성만 확인. schedule/grammar provenance, gate, 비용 및 완전한 정보 제거 미검증 |

D-033/D-034 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46123886297): 16개 검증 step 성공. 초기 fixture 실패 및 설계 한계 기록 보존. M3 유지.

| D-035 | 원래 frozen LLM + trainable memory branch 방향 재확인; Qwen3 소형 dense base 및 SmolLM2 provisional 후보. N-gram/LoRA 필수 아님 | [탐색 005](../docs/parallel-mathematical-pilot-v0.5.md) | 후보 선택, 모델 다운로드/동결/학습 미실행 |
| D-036 | A/B 공통 residual interface, retention/gradient/cache contract 및 P17 conditional information 반례 | [탐색 005](../docs/parallel-mathematical-pilot-v0.5.md) T28–T30 | 9/9 V8, toy suffix/recurrence만 검증, B diagnostic representation/전체 P17 및 실제 LLM 미검증 |

D-035/D-036 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46124472845): 17개 검증 step 성공. 실제 LLM 미로드, M3 유지.

| D-037 | 사용자 재확인: 모델 내부 trainable memory layer/state가 목표; external DB/rule engine inference를 최종 architecture로 간주하지 않음; 최신 공개 backbone은 M6에서 재선정 | [탐색 006 §1](../docs/parallel-mathematical-pilot-v0.6.md) | Qwen4 출시 확인, 소형 open Base 미확인; 모델 선택/학습 미확정 |
| D-038 | B의 query-independent learned latent prototype state와 actual pre-query fixed-cohort publication을 별도 neural 후보로 검증 | [탐색 006](../docs/parallel-mathematical-pilot-v0.6.md) T31–T33 | 8/8 V8. 동일 A parameter layout, fixed slots/strict scope; P15/P16/P17 및 전체 설계 미완료 |

D-037/D-038 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46125194040): 18개 검증 step 성공. 내부 neural 후보의 수학 fixture이며 실제 학습/LLM/동결 없음.

| D-039 | P17: conditional information과 surprisal/신뢰도/의존성 분리; declared cluster 및 fixed ex-ante JS weighting을 A/B 내부 graph 후보로 검증 | [탐색 007](../docs/parallel-mathematical-pilot-v0.7.md) T34–T35 | 13/13 V8, 정보 모형/신뢰도는 후보; dependence estimator 및 실제 learning 미검증 |
| D-040 | B의 query-independent per-cluster state와 complete-cluster union read, partial cluster fail closed | [탐색 007](../docs/parallel-mathematical-pilot-v0.7.md) T36 | 6 publication/7,128 coordinate, old publication 보존. full scan/cost, arbitrary partial admission, G06 및 구조 학습 미완료 |

D-039/D-040 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46126097943): 19개 검증 step 성공. 고정 가중치/cluster fixture이며 학습 또는 M3 완료 아님.

| D-041 | B-dynamic의 bounded active partition 및 geometric birth/split/merge/retire를 모델 내부 tensor 후보로 추가 | [탐색 008](../docs/parallel-mathematical-pilot-v0.8.md) T37–T38 | A/B-static 유지. 18,687 structurally used params, hard disjoint assignment scale 변경, semantic merge 안전성 반례. 최종 policy 아님 |
| D-042 | actual pre-query dynamic tensor publication 및 current-revision projected ordered history, strict complete-view read | [탐색 008](../docs/parallel-mathematical-pilot-v0.8.md) T39 | 13/13 V8, failure 보존. Same-cap path dependence, no backdating, historical publication preserved. Schedule provenance/uncertainty/full cost 및 freeze 미완료 |

D-041/D-042 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46127850739): 20개 검증 step 성공. Geometry-only 정책의 반례와 초기 통합 실패를 보존한다. M3 유지.

Pilot 009: partial predictive lifecycle guard; 6/6 V8 fixtures, strict merge rejection and loose acceptance, finite-probe limits. See docs/parallel-mathematical-pilot-v0.9.md and research/results/math-parallel-pilot-v0.9.json. Probe admission and projected lifecycle integration pending; M3 unfrozen, no fitting.

Pilot 010: local formation/compression/revision and sharp missing-label gain bounds, 6/6 constructed distribution fixtures. Pilot 009 CI success. See docs/parallel-mathematical-pilot-v0.10.md. Actual neural integration and authoritative scope/probes pending; M3 unfrozen.

| ID | 결정 | 근거 | 상태/제한 |
| --- | --- | --- | --- |
| D-043 | dependency risk와 target/protected obligation을 별개로 유지하며 cluster 재정규화·합산 순서도 추적 | [탐색 011 T40](../docs/parallel-mathematical-pilot-v0.11.md) | dense read에서 모든 ready probe가 위험 범위에 포함될 수 있음; semantic locality 아님 |
| D-044 | 고정 실제 neural memory/head endpoint의 TV 상한을 protected 검사에 연결 | [탐색 011 T41](../docs/parallel-mathematical-pilot-v0.11.md) | 실수 연산 정리 및 binary64 fixture; interval enclosure/미등록 query 보장 아님 |
| D-045 | 필수 source correction 뒤 동일 corrected cohort에서 single proposal 및 first-complete validation labels를 평가 | [탐색 011 T42/계약](../docs/parallel-mathematical-pilot-v0.11.md) | local 20/20, 초기 실패 보존; selectedStructure만 기록하고 candidate operational publication은 후속 설계 |

Pilot 009/010의 Node 22 CI를 각각 21/22 verification steps success로 확인했다. 탐색 011도 M3 수학 후보이며 원래 개념 v0.3, A/B 후보 및 기존 실패를 보존한다. 실제 fitting/LLM/효용 실험을 시작하지 않았다.

## 2026-12-09 · GB10 전 설계 동결

| ID | 결정 | 근거 |
| --- | --- | --- |
| D-046 | 지속 관계 상태 B를 주 설계로, 질의 조건부 A를 동일 정보·예산 대조군으로 고정한다. | [최종 설계](../docs/pre-gb10-design-v1.0.md) |
| D-047 | NLL로 학습하고, 최종 동결 비교에서는 독립 reset별 정수 Brier gain·coverage·risk를 동시에 적용한다. | [정수 판정 증명](../docs/pre-gb10-verification-v1.0.md#정수-채택-경계의-증명) |
| D-048 | 최초 LLM 결합의 백본 리비전과 layer, 학습 어댑터와 장치 일치 기준을 고정한다. | [백본·결합](../docs/pre-gb10-design-v1.0.md#6-llm-내부-어댑터) · [GB10 실험 계약](../docs/pre-gb10-experiment-v1.0.md) |
| D-049 | 합성 실험의 확인용 평가는 사전 봉인한 평가자 전용 완전 정답을 쓰고, 학습·탐색의 결측 과정과 정수 판정 수치를 계승한다. | [v1의 불가능성 및 v1.1 평가 계약](../docs/m4-evaluation-v1.1.md) |

## 2026-12-14 · D-037의 실제 학습형 내부 쓰기

| ID | 결정 | 근거 |
| --- | --- | --- |
| D-050 | 동결 Qwen3.5-0.8B와 같은 모델에 개별 경험과 질의 전 관계 슬롯을 유지하고 관측 정정 시 학습한 쓰기를 재실행한다. | [모델 설계](../docs/persistent-rtm.md) · [실제 Qwen 208](../research/results/rtm-autoresearch-208.json) |
| D-051 | 제공된 네 공개 기능의 미경험 구현에서 관계 쌍을 학습하는 구조를 채택한다. 같은 용량 대조와 정책을 미리 아는 계산을 함께 남긴다. | [능동 쓰기 용량 대조 211](../research/results/rtm-autoresearch-211.json) |
| D-052 | 적은 실제 개입에 대응하도록 학습 입력의 관측량을 증강한다. 최초 기준에 미달한 212와 독립 보류 214, 실제 개입과 Qwen 결합 215의 판정을 모두 보존한다. | [실험 경과](../docs/autoresearch-cycle-v1.md#학습형-내부-쓰기와-미경험-도구) |
| D-053 | 로컬 Gemma의 기능 기술자 도출을 네 가지 지원 기능의 선택 경로로 사용한다. Qwen에서 직접 답하거나 작은 읽기만 학습시킨 후보는 채택하지 않는다. | [Qwen 질의 209](../research/results/rtm-autoresearch-209.json) · [학습 판독 216](../research/results/rtm-autoresearch-216.json) · [로컬 연결 217](../research/results/rtm-autoresearch-217.json) |

| ID | 결정 | 근거 |
| --- | --- | --- |
| D-054 | 승인된 입력·계측에서 수치 비교를 유도하고 실제 개입을 통해 후보를 줄인다. 두 단일 비교의 결합으로 조건부 정책을 지원한다. | [발견 218](../research/results/rtm-autoresearch-218.json) · [결합 222](../research/results/rtm-autoresearch-222.json) |
| D-055 | 새 스키마의 합의 텐서를 기존 학습 Qwen으로 읽고, 인증된 HTTP 진입점은 모델의 두 이진 판독을 준비 중 함께 계산한다. | [스키마 구조](../docs/schema-discovery.md) · [운영 모형 221](../research/results/rtm-autoresearch-221.json) · [초기 계산 224](../research/results/rtm-autoresearch-224.json) |
| D-056 | 현재 공개 운영 구간의 1.0 시간 예측은 표본 기준 미달로 판정한다. 외부 고객 부하에는 검증 범위를 확대하지 않는다. | [새 CI 재생 223](../research/results/rtm-autoresearch-223.json) |

| ID | 결정 | 근거 |
| --- | --- | --- |
| D-057 | 동결한 운영 정책의 평가 표본을 공개 CI 작업 17건과 고유 커밋 12개로 확대하고 커밋별 균등 가중을 함께 적용한다. | [225의 평가와 원시 기록](../research/results/rtm-autoresearch-225.json) |
| D-058 | 읽기와 실행기 토큰을 나누고 SQLite 커밋 이전에 증거 성공 응답을 발행하지 않는다. WAL 결함 수정이 확인되는 버전을 제외한 런타임의 원장은 롤백 저널을 사용한다. | [운영 계약](../docs/commercial-readiness.md) · [복구 226](../research/results/rtm-autoresearch-226.json) · [HTTPS 228](../research/results/rtm-autoresearch-228.json) |
| D-059 | 스키마 서비스의 고정 중립 판독 두 값을 모델과 실행환경 서명에 묶어 저장한다. 매 기동마다 검증된 체크포인트를 로드하고 캐시가 손상되거나 서명이 달라지면 다시 판독한다. | [복구 235](../research/results/rtm-autoresearch-235.json) · [사전 등록](autoresearch-program.md#실행-235--검증한-두-판독-기준값의-내구성-있는-재사용) |
| D-060 | 승인된 스키마·입력 및 연결 재사용을 전제로 한 단일 노드 배포 후보를 채택한다. 공개 CI의 독립 재생은 1.0 시간 예측의 운영 근거에 포함한다. | [5분 부하 236](../research/results/rtm-autoresearch-236.json) · [TLS 237](../research/results/rtm-autoresearch-237.json) · [새 CI 238](../research/results/rtm-autoresearch-238.json) · [과부하 239](../research/results/rtm-autoresearch-239.json) |
| D-061 | 기존 가설과 상충하는 실행 결과가 나오면 운영자가 등록한 읽기 계측에서 Qwen이 새 관측을 고르게 한다. 실행 증거에는 해당 리비전과 프로세스에 발급한 계획을 요구하며, 재기동에서는 고정된 후보 설명의 모델 순위만 재사용한다. | [네이티브 240](../research/results/rtm-autoresearch-240.json) · [Linux 243](../research/results/rtm-autoresearch-243.json) |
| D-062 | 스키마에서 명시적으로 허용한 문자열 열거값의 동등 비교를 개입 가설에 추가한다. 관련 근거가 부족한 범위에서는 예측을 보류한다. | [범주형 검증 245](../research/results/rtm-autoresearch-245.json) |
| D-063 | 동일 크기 지시 학습 Qwen의 기존 어댑터 직접 이전과 중립 판독 재보정은 배포 변경으로 채택하지 않는다. 동일한 어댑터 삽입 모양으로는 실제 도구와 대화 품질 기준을 함께 만족하지 못했다. | [구조 검사 250](../research/results/rtm-autoresearch-250.json) · [직접 이전 251](../research/results/rtm-autoresearch-251.json) · [재보정 252](../research/results/rtm-autoresearch-252.json) |
| D-064 | 선택형 대화 경로는 고정한 로컬 Gemma에서 일반 텍스트를 생성한다. 승인 예측을 명시한 요청에는 읽기 전용 RTM 확률과 리비전을 전달한다. 대화 모델 준비와 장애는 스키마 예측에서 독립적으로 처리한다. | [초기 검증 255](../research/results/rtm-autoresearch-255.json) · [공개 QA·실제 도구·장애 격리 256](../research/results/rtm-autoresearch-256.json) |
| D-065 | 운영 예측과 뒤늦게 관측한 결과는 같은 수집의 독립 기록으로 받고 로컬에서 가명화해 결합한다. 보류·오류·미확인 결과를 평가 표본에 유지한다. | [현장 결합 계약 시험 259](../research/results/rtm-autoresearch-259.json) |
| D-066 | 일반 대화의 사실 보존 지시 후보는 연구 기록에 남긴다. 새 표본에서 한국어 정정 기준을 채우지 못해 256의 제품 설정을 유지한다. | [기준 대화 257](../research/results/rtm-autoresearch-257.json) · [새 문항 비교 258](../research/results/rtm-autoresearch-258.json) |
| D-067 | 현재값·폐기값 명시와 문장 검사를 조합한 후보는 기존 오류를 모두 고쳤다. 새 표본과 실제 제품 시험으로 진행한다. | [정정 진단 260](../research/results/rtm-autoresearch-260.json) |
| D-068 | 시점 변경은 서로 다른 두 입력의 실제 재확인과 최신 관측의 일관성으로 검증한다. 이전 범위의 원장을 보존하고 검증된 후속 범위로 읽는 실행기를 후보로 채택한다. | [시점 변경 261](../research/results/rtm-autoresearch-261.json) · [Qwen 연결 262](../research/results/rtm-autoresearch-262.json) |
| D-069 | 단기 이상을 걸러낸 지연 재확인만으로는 새 시점의 예측 기준에 미달했다. 재확인 후 실제 개입을 추가해 관계 후보를 좁히는 방식을 독립 실험에서 채택한다. | [지연 재확인 264](../research/results/rtm-autoresearch-264.json) · [능동 재탐색 265](../research/results/rtm-autoresearch-265.json) |
| D-070 | 인증된 사실 확인 응답에서 사용자에게서 확인된 문자열을 검증한 뒤 정정을 게시한다. 새 업무 문항에서 언어별 기준을 통과했으며 기존 대화 및 도구 예측은 회귀 시험으로 확인했다. | [정정 경로의 독립 제품 시험 263](../research/results/rtm-autoresearch-263.json) |
| D-071 | 승인된 범위에서 시점 변경의 재확인과 능동 탐색을 서버 원장으로 관리한다. 시점 판정이 남아 있거나 확정 근거가 바뀌면 예측을 보류하고, 적격성이 회복되면 같은 범위에서 판독한다. | [시점 전환·정정·복구 266](../research/results/rtm-autoresearch-266.json) |
| D-072 | 시점 전환 제품 경로가 실제 도구의 연속 정책 변경과 비루트 Linux 10분 부하 관문을 통과했다. | [OpenAPI와 MCP 268](../research/results/rtm-autoresearch-268.json) · [Linux 완료 270](../research/results/rtm-autoresearch-270.json) |
| D-073 | 새 시점의 후보가 현재 입력으로 설명되지 않으면 등록된 읽기 도구로 추가 정보를 얻고, 후속 개입은 그 시점의 계측값에 묶는다. | [숨은 변수 검증 271](../research/results/rtm-autoresearch-271.json) |
| D-074 | 승인된 범위에서 대조 확률을 먼저 내구성 있게 기록하고 별도 권한으로 실제 결과를 제출한다. 중단된 시도와 결과가 없는 시도도 수집에 포함한다. | [네이티브 수집 273](../research/results/rtm-autoresearch-273.json) · [Linux 혼합 부하와 복구 278](../research/results/rtm-autoresearch-278.json) |
| D-075 | 데이터 소유자와 평가 검토자는 정확히 같은 수집 자료와 사전 등록 정책에 각자 서명하고, 검증기가 원본을 다시 채점한다. | [독립 승인 검증 275](../research/results/rtm-autoresearch-275.json) |
