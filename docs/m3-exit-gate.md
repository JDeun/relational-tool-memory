# M3 수학 설계 종료 관문

**2026-12-09 · v1.0 종료.** 개념·논리·수학·물리설계의 동결 범위와 G01~G09의 충족 근거는 [최종 설계](pre-gb10-design-v1.0.md)와 [검증 장부](pre-gb10-verification-v1.0.md)에 기록했다. 최초 실행은 [GB10 실험 계약](pre-gb10-experiment-v1.0.md)을 따른다.

## 동결 전 관문 기록

2026-11-28. 사용자 요구: 논리·수학적 설계를 완료하지 않은 상태에서 합성 데이터/모델 효용 실험으로 넘어가지 않는다. [#3](https://github.com/JDeun/relational-tool-memory/issues/3)의 종료 기준을 명확히 한다. 기존의 참조 CI 통과를 수학적 설계 완료로 간주하지 않는다.

기준 명세: [mathematical-design-v0.2](mathematical-design-v0.2.md), [mathematical-verification-v0.2](mathematical-verification-v0.2.md). 상태: **수학 명세 검토 중. M3 미종료, M4 차단.**

## 병렬 검증의 범위

사용자의 후속 방향에 따라 [Track A/B 계획](parallel-research-tracks-v0.1.md)을 기록한다. 아래 G01~G09는 기존 v0.2 Track A의 검증 근거를 계속 관리하며 Track B의 신규 구조 검증을 대체하지 않는다. #14와 #15를 별도 추적하고 #3 전체 종료 전 양쪽의 in-scope 수학·논리 계약, 공통 비교 및 명시적 범위 결정을 감사한다. Track B의 수학적 후보가 아직 확정되지 않았으므로 완료로 표시하지 않는다. 기존 G01~G09의 요구 수준을 낮추지 않는다.

## 1. 종료 요구사항

| ID | 필수 종료 조건 | 현재 증거 / 상태 |
| --- | --- | --- |
| M3-G01 | 정보 가용성과 시간·source·scope의 논리 및 수학 정의가 동일하고, 임의 미래/정답 정보 사용 금지 | [정보 가용성 보충](mathematical-admission-v0.2.md)에서 pre-action capture, broad scope, train-only vocabulary/label cutoff, 실제 replay→tensor 연결 및 16 witness 통과(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116019172)). source authenticity, 전체 split/call budget 및 training artifact freeze 남음 |
| M3-G02 | 고정 후보의 모든 텐서·parameter·read/write/revise 및 예외의 수학적 정의 | v0.2 §2–6/8에 명세; full-shape witness 확인. 후보 수치와 모델 경계는 아직 최종 승인/동결 전 |
| M3-G03 | exact group mass·replay, zero mass, probability floor, influence/stability의 가정과 증명 | T1–T6 및 rational witness, [수치 최적화 보충](mathematical-optimization-v0.2.md)의 포화 미분·bounded intermediate 감사. [정확 dyadic 집계](mathematical-numerical-v0.2.md) T17/T18: rounded terms의 long-delta drift 제거, aggregation error bound, 600 transitions 및 3 full-shape cases 확인; [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445) 성공. [실제 neural replay T19](mathematical-neural-replay-v0.2.md)에서 authoritative view→actual E/R terms→exact state→prediction을 연결, 43 full inference/52,503 좌표 대조 통과(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46120756466)). 전체 forward·backward/dtype 오차/production cache 비용 및 최종 검토 남음 |
| M3-G04 | 학습 objective, 데이터 weighting, 모든 parameter path의 미분 및 optimizer 계약 | v0.2 §7, T6/T7, 136 scalar 및 13 full-size directional checks; [역미분·최적화 보충 명세](mathematical-optimization-v0.2.md)에서 57,006 좌표 대조, 24 finite differences, projection/backtracking/포화·예외 검증 14/14 통과(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46115277882)). [유한 대조군/예산](mathematical-comparators-v0.2.md): 9 layout 전체 151,884 gradient 대조, 78 finite differences, shape-derived F/G 비용·capped evaluations 검증; [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46117542430) 성공. 실제 frozen data/artifact 및 학습 예산 최종 동결·검토 남음 |
| M3-G05 | relation inductive bias, 표현 한계, 기능 전이의 가정과 식별 불가능 사례 | T8/T9 및 [표현력 보충](mathematical-expressivity-v0.2.md) T12/T13: pair marginal counterexample, unrestricted hierarchical set pooling으로 포함되는 정확한 구조, 12 full-shape oracle cases, parameter-count 대조군 정의; [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116019172) 통과. [유한 대조군](mathematical-comparators-v0.2.md)의 generic/ablation/statistical 수식과 실제 forward/backward, parameter count, 공통 work proxy/cap 계약 12/12 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46117542430). 실제 비용 profile 및 최종 동결·검토 남음 |
| M3-G06 | prior/missingness/uncertainty/goal semantics, valid evaluation estimand | v0.2 §8, T5/T6/T9/T10 및 [결측·위험 보충](mathematical-uncertainty-v0.2.md) T14–T16: group estimand, sharp missing-label bounds 및 simultaneous conditional risk upper; 10 witness 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445) 통과. actual cluster independence, model gate/freeze, multiple-model grid·수치 경계·최종 검토 남음 |
| M3-G07 | 전체 P01~P23을 해당 수학 계약 또는 명시된 장기 연구 범위와 연결, 묵시적 범위 변경 없음 | 아래 추적성. P15/P16 등 장기 요구는 고정 pair에서 미해결임을 유지. 개념 v0.3 변경 없음 |
| M3-G08 | #9 근접 연구 수식·구현과 실질적 비교 및 #10/#11/#12 의존성 해결 | 열린 이슈들. 신규성 확정하지 않음 |
| M3-G09 | 독립 Node CI, reviewer 수준의 수식/차원/정리/반례 대조와 unresolved blocker가 없는 범위 동결 기록 | V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46114719611) 통과; 후속 [역미분 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46115277882)의 7개 검증 step 및 [G03/G06 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445)의 10개, [대조군 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46117542430)의 11개 및 [neural replay CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46120756466)의 12개 step도 성공. 외부 수학 리뷰와 최종 연구자 승인, 나머지 blocker 해결 및 동결은 미완료. |

**종료 판정:** 위 모든 in-scope 수학 및 논리 blockers를 해결하고, 검증한 범위와 검증하지 않은 장기 요구사항에 대해 명시적으로 버전을 동결할 때만 #3을 닫는다. 실제 efficacy는 M4에서 처음 측정하므로 성능 검증을 M3의 완료로 오인하지 않으며, 반대로 성능 실험을 수학적 불완전성의 대체물로 쓰지 않는다. 기존 M1/M2 종료 관문도 유지한다.

## 2. P01~P23 수학적 추적성

| 원칙 | 연결된 수학 계약 | 상태 및 한계 |
| --- | --- | --- |
| P01 | Fusion identity / perturbation (v0.2 §5, T4) | conditional identity 증명; 활성 memory의 실제 LLM retention은 후속 |
| P02 | 별도 E/R read (§4) | 전체 차원 수식 정의; 상보적 효용 미입증 |
| P03 | one-hot success/failure/missing (§1,3) | 성공·실패 모두, missing은 별개 |
| P04 | 정보 필터 $\mathcal F_c$, observation/assessment/hypothesis 분리 (§1) | 계약; 실제 feature lineage #10 |
| P05 | observational non-identifiability (T9/T11) | 상관/인과 구분; causal inference 미구현 |
| P06 | correction/ADD와 group replay (§8/T2) | exact 계산; semantic recovery 별개 |
| P07 | authoritative revisions 및 dependency/TV (§1,8/T2,T5) | 계산 계보; 실제 raw provenance #10 |
| P08 | 공개 feature/ID와 admissibility 구분 (§1–3) | shape witness, 실제 데이터 의미 누수 미검증 |
| P09 | pair kernel 및 transfer assumptions (§4,T8,T9) | 조건부 bound/반례; 학습된 전이 실증 미착수 |
| P10 | 능동 실험 | V0 고정 로그 밖, 장기 정책/비용 연구 |
| P11 | bitemporal/cutoff scope, group views (§1,8) | 정의; 구현 연동 남음 |
| P12 | explicit alternative models and counterexamples (§9,T8) | matched parameter/FLOP 비교의 상세 audit 필요 |
| P13 | $p_0$와 frozen language representation (§5) | standalone prior 정의; LLM prior/generation 미구현 |
| P14 | prior/evidence, proper score, MNAR (T5–T6,T9) | prior override 가능성/조건. neural override 보장 없음 |
| P15 | finite bank conditional posterior (§8.3,T11) | 제한적 형식화; 실제 likelihood/후보 검증/causal identification 장기 연구 |
| P16 | fixed-pair 한계, hypothesis bank version (§8.3,T8,T11) | 구조 발견은 미해결. V0의 결과를 P16 달성으로 해석 금지 |
| P17 | group weighting and bounded mass (§4,T1,T9) | 대수 검증; 독립성과 최적 weighting 가정/비교 남음 |
| P18 | full replay on changed groups/versions (§8,T2,T11) | 계산 재평가; 실제 경쟁 가설 재평가 미구현 |
| P19 | information mask, probability floor, selective risk (§8,T6,T9,T10) | 조건부 bound; empirical calibration/shift 별개 |
| P20 | observed outcome ≠ utility/reward (§1,5,T10) | 수식 분리 |
| P21 | predictive NLL independent of goal; one-step policy (§5,7) | 수식 분리; RL 정책 별도 |
| P22 | same q/p, goal-dependent utility (§5,T10) | 조건부 순위 비교; multi-step/goal holdout 후속 |
| P23 | fixed logs, equal support, architecture-vs-objective controls (§7,9) | 비교 계약; actual matched budget audit 남음 |

## 3. 다음 작업은 M3 내부에 한정

[검증 현황](verification-status-v0.2.md)에서 실제 수학적 성질과 미검증 연구 가설을 요약한다. G03의 [실제 tensor/admission/정확 집계 연결](mathematical-neural-replay-v0.2.md)을 검증했다. G06의 실제 gate/validation artifact 연결 및 G04/G05의 finite comparator와 shape-derived matched compute/optimizer 계약을 [보충](mathematical-comparators-v0.2.md)했다. 실제 frozen artifact/call/compute budget 및 G03/G06 실제 모델 연동, G08 선행 연구와 G09 최종 검토를 우선 해결한다. 장기 구조 발견 및 원인 추론을 완료라고 표시하지 않는다.

- G04 역미분·optimizer 수식 및 구현의 독립 [CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46115277882) 재검증은 성공했으며 전체 학습 budget/데이터 계약과 연결. [보충 명세](mathematical-optimization-v0.2.md)의 결과를 최종 감사에 포함한다.
- [admission/replay→tensor witness](mathematical-admission-v0.2.md)의 독립 CI 재검증은 성공했으며 남은 source/partition/training freeze·call budget 경계를 제거.
- [관계 표현력 및 대조군](mathematical-expressivity-v0.2.md)의 구체 finite comparator, group weighting/missingness, full cost/optimizer budget을 구체화하고 근접 방법의 원문/수식과 대조.
- 남은 P01/P10/P13/P15/P16 등 장기 범위와 V0의 경계를 사용자에게 확인 가능한 형태로 동결 기록. 미완료를 완료라고 표시하지 않음.

이 작업 큐는 M3가 끝나기 전 M4 generator, 성능 benchmark, 모델 학습 또는 논문화로 넘어가라는 지시가 아니다. 증명과 reference witness는 검증 수단이며 학습 실험의 시작이 아니다.


[병렬 탐색 001](parallel-mathematical-pilot-v0.1.md): A의 실제 graph에서 bypass/collapse와 correction response를 확인하고, B1 persistent fixed rule bank의 statistical equivalence(T20), B2 fixed predictive hypothesis score를 검증했다. 기존 A G01~G09와 B의 별도 요구/종료 관문은 유지한다. B의 장기 구조 발견 및 신경망 통합은 아직 정의 전이다. 탐색 결과는 [등록부](../research-history/parallel-experiment-register.md)에 누적한다.

병렬 탐색 001의 독립 [Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46121968750)는 전체 13개 step을 통과했다. 기존 및 새로운 track의 수학 검토/동결 조건은 그대로 유지한다.


[병렬 탐색 002](parallel-mathematical-pilot-v0.2.md) T21/T22: A paired objective의 history-dependence 하한 및 counterexample, B bounded grammar ADD/RETIRE/REACTIVATE와 ordered replay, committedAt correction. 11/11 V8, 12 finite differences, 6 replay states. B의 새로운 변수/인과 발견 및 A의 R 학습 보장은 미해결. 별도 모델 fitting이나 M4 진입이 아니다.

병렬 탐색 002 [독립 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46122733542)의 전체 14 step 성공. 양쪽 수학 동결/종료 조건은 유지한다.


[병렬 탐색 003](parallel-mathematical-pilot-v0.3.md) T23–T25: 실제 A/B outcome read 및 pre-outcome gates, B inherited structure lineage의 current admissibility 반례 및 conservative rejection, frozen model/registry/grid/first-complete validation cutoff/conditional family-wise bound. 10/10 V8. G01/G06의 제한적 통합이며 actual independent groups, full artifact/source provenance, numerical confidence bound, matched budget 및 구조 갱신 정책의 최종 동결은 미해결. 양쪽 설계 미동결, M4 차단.

병렬 탐색 003 [독립 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46123421045)의 전체 15 step 성공. 두 설계의 동결/종료 요구는 유지한다.


[병렬 탐색 004](parallel-mathematical-pilot-v0.4.md) T26–T27: 실제 E/R의 constrained representation collision과 richer E counterexample, current-revision projected ordered history의 unchanged-prefix reuse 및 suffix replay, actual structural-admissibility read. 8/8 V8. R-specific learning/efficacy, schedule/proposal lineage, full uncertainty gate 및 compute cost는 미해결. M3 미종료.

병렬 탐색 004 [독립 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46123886297)의 전체 16 step 성공. 양쪽 설계의 종료/동결 요구는 유지한다.


[병렬 탐색 005](parallel-mathematical-pilot-v0.5.md) T28–T30: A/B bounded bridge, conditional identity, KL bound, toy frozen-suffix derivative와 cache epoch dependency, surprisal vs conditional hypothesis information. 9/9 V8; 실제 LLM 및 B encoder/전체 P17, G07/G08/G09 미검증. M3 미종료.

병렬 탐색 005 [독립 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46124472845)의 전체 17 step 성공. 양쪽 설계의 종료/동결 요구는 유지한다.


[병렬 탐색 006](parallel-mathematical-pilot-v0.6.md) T31–T33: B neural query-independent bounded latent tensor write/read와 actual pre-query fixed-cohort publication/revision, gradient 및 slot permutation non-identifiability. 8/8 V8, 6 replay states/7,128 coordinates. 동일 19,002 parameter layout, P15/P16 dynamic structure, P17 independence, arbitrary query scope, actual training/LLM 및 두 설계의 최종 freeze는 미완료.

병렬 탐색 006 [독립 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46125194040) 전체 18 step 성공. 두 설계 미동결, M3 종료 요구 유지.


[병렬 탐색 007](parallel-mathematical-pilot-v0.7.md) T34–T36: conditional information chain과 duplicate counterexample, fixed ex-ante information/reliability/declared dependence-cluster weights의 mass bound 및 actual A/B graph derivatives, B safe complete-cluster union. 13/13 V8, 24 FD, 6 publication/7,128 coordinates. P17 automatic dependence/weight estimation과 G06 full gate, arbitrary admission 및 동적 구조 발견/효용/최종 동결은 미해결.

병렬 탐색 007 [독립 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46126097943) 전체 19 step 성공. 두 설계 미동결, M3 종료 요구 유지.


[병렬 탐색 008](parallel-mathematical-pilot-v0.8.md) T37–T39: bounded latent partition, distortion split/merge identity, disjoint weighted neural write, fixed-structure derivatives and projected actual pre-query publication. 13/13 V8. Same-cap path dependence, geometry-equal merge prediction change 및 mean collision 반례. Dynamic candidate 18,687 structurally used params vs 19,002 allocated; mass normalization/scope/control differences, semantic lifecycle, P15/P16/P17/P18, actual efficacy 및 양쪽 설계 동결은 미완료.

병렬 탐색 008 [독립 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46127850739) 전체 20 step 성공. 두 설계 미동결, M3 종료 요구 유지.

Pilot 009: partial predictive lifecycle guard; 6/6 V8 fixtures, strict merge rejection and loose acceptance, finite-probe limits. See docs/parallel-mathematical-pilot-v0.9.md and research/results/math-parallel-pilot-v0.9.json. Probe admission and projected lifecycle integration pending; M3 unfrozen, no fitting.

Pilot 010: local formation/compression/revision and sharp missing-label gain bounds, 6/6 constructed distribution fixtures. Pilot 009 CI success. See docs/parallel-mathematical-pilot-v0.10.md. Actual neural integration and authoritative scope/probes pending; M3 unfrozen.

## 탐색 011의 관문 기여 — M3 미종료

[탐색 011](parallel-mathematical-pilot-v0.11.md) T40–T42와 [실행 결과](../research/results/math-parallel-pilot-v0.11.json): local Node 24 고정 fixture 20/20. 기존 pilot 009/010 독립 Node 22 CI도 각각 21/22 verification steps 성공을 확인해 별도 기록했다.

| 관문 | 이번에 추가한 근거 | 계속 남는 조건 |
| --- | --- | --- |
| G01/G03 | complete cohort 내부 획득, source 정정 후 두 번째 publication, validation probe의 단일 proposal/first-complete label cutoff, 과거 view 불변 | 일반 scope·신규 source, 외부 source/chronology 인증, 선택 구조의 후속 publication 및 replay |
| G02/G03 | cluster 분모·binary64 합산 순서까지 포함한 의존성, actual A/B memory→head 유한 TV 부등식 | semantic locality, 모든 query/parameter의 수치 enclosure, 비용·정밀도 전체 감사 |
| G04/G06 | 동일 corrected rows 위의 실제 neural gain/missing-label bound 및 protected obligation | 적응적 다중 제안/반복 probe 사용의 통계, calibrated threshold, population retention |

정정 데이터 반영은 구조 제안의 수락과 독립이다. returned selectedStructure는 diagnostic 선택 기록이며 candidate를 persistent bank에 적용하는 전이는 미구현이다. 보호 probe는 dependency risk와 겹칠 수 있다. 이 고정 fixture 결과로 실제 학습/효용, 의미·인과 발견 또는 G01–G09 종료를 선언하지 않는다.

## 탐색 012의 관문 기여 — 단일 병합 게시

[참조 코드](../research/reference/math-parallel-pilot-v0.12.mjs)는 활성 슬롯 두 개의 합집합을 단일 병합으로 게시한다. 보존 슬롯을 유지하고, 새 슬롯은 부모 상태의 `next`를 받아 `next`를 하나 증가시킨다. 참조 구현은 011의 실제 수락 판정을 요구하고 합성한 후보가 그 판단의 `selectedStructure`와 완전히 같을 때에만 게시한다. 게시 레코드는 부모 cutoff, 현재 cutoff, 제안 식별자, 의존 관측과 검증 label revision을 보존한다.

게시 cutoff $b$는 모든 사전 등록 검증 label의 첫 완성 시점이다. 게시 이후 접수한 질의 $q$에 대해서만 후보를 읽는다. 또한 $b$ 이후부터 질의 cutoff까지 매 시점에 같은 적격 근거가 유지되고 판정에 사용한 label revision이 활성 상태여야 한다. 질의의 적격 근거도 게시 레코드와 일치해야 한다. 어느 한 조건이 깨지면 그 시점부터 이 게시의 예측을 제공하지 않는다. 이미 접수한 질의는 자신의 cutoff까지만 검사하므로 이후의 정정으로 값이 바뀌지 않는다.

[고정 검증 4/4](../research/results/math-parallel-pilot-v0.12.json)는 게시 이전 질의, 새 질의의 실제 probability, 중복 게시, 잘못된 부모, 늦은 게시, 근거 정정, scoring label 정정, 과거 조회 불변을 확인했다. 참조의 `null`은 후보를 사용할 수 없다는 표시다. 기본 상태의 재구성과 대체 예측은 기존 ordered replay를 호출하는 쪽의 책임이며, 이 참조에는 영속 저장·재시작 복구·동시 writer·복수 후보의 반복 게시를 포함하지 않는다. 고정 probe의 허용 변화량은 미등록 질의의 보존 근거로 사용할 수 없다. M3 전체는 계속 검토 중이다.

V0 물리설계에서는 원본 관측 로그, 모델 가중치, 파생 관계 상태를 각각 버전으로 관리한다. 파생 상태의 재사용 키에는 cutoff, 같은 cutoff의 이벤트 prefix 식별자, source 및 scope, 정책과 어휘 버전, 가중치 및 연산 순서의 버전을 포함한다. 고정 슬롯의 `36×33` binary64 상태 하나는 9,504바이트이며, 256개 에피소드의 `32`차원 key와 value를 각각 materialize하면 두 배열의 원소만 131,072바이트다. 이는 밀집 배열의 상한으로, 원본 로그·관측 계보·슬롯 메타데이터·임시 activation을 별도로 센다. 복구 시에는 원본과 버전이 맞는 관측에서 재생한 결과를 검증 기준으로 삼고, 선택 판정까지 재생할 수 있는 게시 포맷과 저장소의 원자적 전이는 후속 검증에 포함한다.
