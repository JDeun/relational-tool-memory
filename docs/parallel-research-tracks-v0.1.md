# RTM 병렬 연구 트랙 — A: 질의 조건부 관계 메모리 / B: 지속적 관계 지식

2026-11-28. 사용자 방향: 현재 방식의 검증을 계속하면서 원래 구상에 충실한 방식도 별도로 정식화하고 병렬 비교한다. 기존 [개념 기준선 v0.3](concept-freeze-v0.3.md), [원문](../research-history/transcripts/2026-11-28-rtm.md), [사고 리니지](thought-lineage.md)는 변경하지 않는다. 이 문서는 후속 연구 계획 및 가설의 분기이지, 원문에 없었던 알고리즘의 소급 확정이나 두 모델의 성능 검증 결과가 아니다.

## 1. 관리와 출처

- [#14 Track A](https://github.com/JDeun/relational-tool-memory/issues/14): 기존 [수학 v0.2](mathematical-design-v0.2.md), [검증 현황](verification-status-v0.2.md) 및 모든 기존 증거를 계승한다. 분기 기준 commit은 5b44c7040fc6e22e3e48a4c763f8c789beaf4567. 기준의 의미는 변경 전 설계/결과를 복원할 수 있다는 뜻이지 최종 수학 동결이 완료됐다는 뜻이 아니다.
- [#15 Track B](https://github.com/JDeun/relational-tool-memory/issues/15): 지속적으로 형성·수정되는 관계 지식과 개별 경험의 상보성, 경쟁 가설 및 관계 구조 갱신의 원래 문제를 독립적으로 정식화한다.
- #1/#2/#3은 공동 선행연구·논리·수학 관문이다. #9~#12의 공유 계약을 재사용한다. #13은 양쪽 비교의 사전 등록 관문이다. M4 본격 생성기/학습/효용 평가로 아직 이동하지 않는다.

연구 트랙은 논리적 구분이다. 새 장기 Git 브랜치나 저장소를 만들지 않고 동일 main의 versioned 문서, witness, evidence 및 issue로 관리한다. 기존 구현과 기록을 덮어쓰지 않는다.

## 2. 구별되는 수학적 가설

### A — Query-Conditioned Relational Memory (QCRM, 작업용 이름)

고정 파라미터 $\phi$와 역사적 evidence prefix $E_c$에서 query $q$의 admissible view $A_q$를 얻고,

$$
S_r(q,c)=\sum_{i\in A_q}w_i a_{ri}(q)u_i,\qquad
n_r(q,c)=\sum_{i\in A_q}w_i a_{ri}(q),
$$

E/R readout과 기존 fusion을 거쳐 outcome을 예측한다. 현재 9개 필드의 36개 고정 pair slot을 사용한다. 경험 및 파생 상태의 정정/철회와 재생은 이미 제한된 수학 witness로 검증됐다. 질의 의존적인 state는 미래 질의를 알기 전에 만들어 둔 독립적 일반화 지식과 동일하지 않다. 실제 성능, 충분한 generic pooling 대비 효율, 학습 중 memory bypass/representation collapse, 장기 구조 발견은 별도 문제다.

### B — Persistent Relational Knowledge (PRK, 작업용 이름)

원래 문제 T16/T21/T23/T25/T31 및 P02/P06/P07/P09/P13~P19로 돌아간다. 원문은 명시 graph/GNN, 특정 posterior family, tensor dimension, 업데이트 방법을 확정하지 않았다. 지속적 관계 지식의 상태와 revision contract를 다음의 **최소 인터페이스 후보**로 분리한다.

$$
E_c=\operatorname{Active}(L_{1:c}),\quad
K_c=\operatorname{Consolidate}_{\psi}(L_{1:c};\Pi_c),\quad
K_{c+1}=\mathcal U_{\psi}(K_c,L_{1:c},e_{c+1};\Pi_{c+1}),
$$

$$
p_B(y\mid q,c)=\mathcal D_{\phi}(q,\operatorname{Read}_E(q,E_c),
\operatorname{Read}_K(q,K_c)).
$$

$L_{1:c}$는 immutable event prefix, $\Pi_c$는 당시 이용 가능한 정책·사전 지식·schema/structure/config version이다. $K_c$의 형성/갱신은 **미래의 평가 query 또는 outcome을 입력으로 받지 않는다**. read는 query 조건 및 time/scope에 의존할 수 있다. 원본 관측은 별도 보존한다. K에는 관계의 유효 조건, 불확실성, 계산상 근거 연결을 정의해야 한다. 기록된 시점과 실제 유효 시점의 구분을 공유한다.

고정 rule과 version에서 incremental update를 제안하면 다음 commutation을 증명 또는 명시된 approximation bound로 검증해야 한다.

$$
\mathcal U_{\psi}(K_c,L_{1:c},e_{c+1};\Pi_{c+1})
\equiv\operatorname{Consolidate}_{\psi}(L_{1:c+1};\Pi_{c+1}).
$$

구조 탐색이 순서에 의존하는 경우 replay는 **같은 ordered prefix, proposal events, random seed/version**을 사용한다. 이전 구조와 posterior를 최신 상태에 소급 적용하지 않는다. 단순 active-set permutation invariance를 모든 구조 학습의 전제로 강제하지 않는다. 실제 update rule, latent state, 충분통계 및 structure policy는 아직 선택하지 않았다.

### 중요한 구분

B를 단순한 cache로 구현하면 A의 집계를 다른 시점에 계산한 것일 수 있다. 어떤 충분통계 $K_c$로 A의 모든 read를 정확히 재구성할 수 있다면 그 부분의 예측 함수는 동치이고, 비교해야 할 차이는 계산 비용/저장량/수정 의존성이다. 새로운 상태·관계·가설이 추가된 B는 동일 함수라고 미리 단정하지 않는다. 반대로 persistent state를 가졌다는 사실만으로 더 강한 함수 표현력, 인과 발견 또는 학습 효율이 증명되지 않는다.

## 3. B의 논리 및 수학 작업 순서

| 구간 | 해결할 계약 및 반례 |
| --- | --- |
| B0 원문·표현 선택 | 명시적 evidence-backed 관계, latent state, hybrid 비교. 원문 요구별 acceptance test 및 선행성. 하나의 표현을 임의로 원안이라 부르지 않음 |
| B1 지속 상태 | query-independent consolidation, scope/time 및 read contract, parameter/state 분리, ADD/CORRECT/RETRACT, historical replay, 계보 및 비용; persistent statistical baseline과 동치 여부 |
| B2 가설 및 근거 | 복수 후보, prior, 지지/상충 증거, 실제 group dependence 및 정보량의 정의. 가설의 자기확증과 label leakage, zero evidence, observational equivalence, MNAR 반례 |
| B3 구조 수정 | 후보 생성·추가·분리·병합·퇴역의 정의역 및 제약, 후보 탐색 비용, 과거 관측 재평가, 구조 version/replay. 미관측 변수의 식별은 별도 정보/개입 없이는 보장 불가 |
| B4 결합 및 학습 | bounded prediction, 파라미터 학습 vs 배포 시 기억 업데이트, 미분/비미분 경계, objective 및 퇴화해, 불확실성 및 목표별 효용. 실제 모델 학습 전 수학 감사 |
| B5 종합 수학 검증 | 정리·반례·independent witness·수치경계·표현력·비용, P01~P23 및 미해결 범위. B0~B4의 필수 계약과 한계를 명시해 동결 |

각 구간은 연구 단위이지 미리 확정한 모델 계층이나 구현 계획이 아니다. 독립성/likelihood/causal identification 등 필요한 가정이 만족되는지 조사하고, 지원되지 않는 원인 설명을 기록된 환경 사실로 바꾸지 않는다. 새 반례는 기존 유효 경험을 보존한다. 파생 가설의 폐기/수정과 잘못 수집된 observation의 correction/retraction은 별도 연산이다.

## 4. 공동 반증 조건과 비교 프로토콜 초안

| 비교 축 | 동일하게 제공할 정보 및 비교할 결과 |
| --- | --- |
| 입력·경험 | 동일 원시 event prefix, train-only 공개 feature, 같은 source/clock/scope, 실패·누락·반례 포함. A/B가 각자 다른 hidden label·외부 호출을 얻지 않음 |
| 고정 구조의 전이 | 미경험 조합, family/template/condition split 및 zero-shot/support-adapted 분리. 둘 다 기존 grouped statistics/retrieval/generic pooling보다 이득이 있는지 확인 |
| 단순 cache 대 지식 형성 | A와 A-equivalent persistent materialization, B fixed-structure consolidation, B structure-changing candidate의 대조. 수학적으로 같은 predictor와 구조적 기능 추가를 구분 |
| 정정과 새 반례 | clean/bad/revised/full replay, 새 반례 ADD와 잘못된 관측 CORRECT/RETRACT 구분. 동일 prefix의 계산 복원과 실제 의미 회복, unrelated prediction damage를 별도 측정 |
| 가설과 불확실성 | 구분 가능한 조건과 observationally indistinguishable worlds, 잘못된 prior 및 새 설명 후보. 원인을 추론할 수 없으면 기권. 누락 label의 partial bounds와 group-level selective risk |
| 자원 | 원본 archive와 파생 state 저장량, 쓰기/통합/수정/질의별 계산, 구조 탐색·학습 및 호출 비용, amortized total work. parameter match만으로 FLOP/memory/latency equality를 주장하지 않음 |
| 학습/정책 | 동일 관측과 정보 예산, 각 후보의 objective/학습 규칙 명시, memory ablation·head-only·generic persistent controls, utility/goal 변경에서 예측과 정책 분리 |

위 표는 아직 #13의 최종 사전 등록이 아니다. evaluation family, budget caps, 모델 선택 및 validation/test freeze는 학습 전에 공동 정의해야 한다. A/B에 서로 다른 기능이 있는 경우 공통 outcome/risk/비용 평가와 구조 수정 등 추가 capability 평가를 분리한다. B가 자율 구조 변경을 실현하지 못할 가능성, A 또는 단순 baseline이 더 효율적일 가능성, 둘의 결합이 필요한 가능성, 둘 다 반증되는 가능성을 모두 유지한다. 결과에 따라 더 단순한 방법을 택할 수 있다.

## 5. 실행 우선순위와 종료 관문

A의 기존 G01~G09 완료 조건은 유지한다. 특히 실제 G06 gate/validation artifact 연결, G01 freeze, G03 전체 수치 범위, 퇴화 조건의 분석, G07/G08/G09가 남아 있다. B는 B0/B1을 먼저 상세 논리·수학 정식화하고 B2/B3의 필수 조건과 불가능 사례를 검토한다. 두 트랙을 번갈아 진행하되 공유 evidence, scope, provenance, prediction semantics 및 비교 기준을 재사용한다.

M3의 최종 동결은 A와 B의 명시된 in-scope 수학 blocker가 해결되고 양쪽의 개념 범위·잔여 문제와 비교 가능성을 감사한 뒤 이루어진다. 어느 한 트랙의 범위를 축소/중단해야 할 경우 근거를 기록하고 명시적으로 연구 결정을 내린다. A의 기존 12-step CI 성공은 B의 수학 검증을 대신하지 않는다. 이 문서에서는 새로운 수치 테스트, 모델 학습 또는 성능 비교를 실행하지 않았다.


## 6. 첫 병렬 탐색 결과

[수학 탐색 001](parallel-mathematical-pilot-v0.1.md)에서 A의 퇴화 반례와 B1 explicit persistent count 및 B2 fixed hypothesis score를 실제 공통 Ledger fixture로 실행했다. [등록부](../research-history/parallel-experiment-register.md). B1은 기존 grouped marginal/interaction statistic과 동등하다는 제한을 기록했다. B의 최종 representation/structure, A의 실제 학습 및 양쪽의 비교 efficacy는 미검증이다. 정식 M4 진입 금지.


## 7. 병렬 탐색 002

[수학 탐색 002](parallel-mathematical-pilot-v0.2.md)에서 A의 paired memory-sensitive loss가 bypass를 구분하되 R 사용을 보장하지 않는 반례를 기록했다. B의 bounded finite grammar에서 관계 후보 추가/퇴역/재활성화를 수행하고 이전 관측을 재평가했다. 새로운 hidden variable, 실제 causal discovery 및 neural integration은 미완료. 공통 efficacy 실험 전 양쪽의 mathematical freeze를 유지한다.


## 8. 병렬 탐색 003

[수학 탐색 003](parallel-mathematical-pilot-v0.3.md)에서 A의 actual gate, B의 predictive mixture 및 outcome disagreement, path-dependent structure lineage의 기권 계약, fixed-family validation cutoff를 검증했다. B의 fresh epoch와 historical continuation을 별도 정책으로 취급한다. 새 관계 구조의 일반적 수정/정보량·독립성/표현력 및 양쪽 완결된 수학 설계는 아직 미완료.


## 9. 병렬 탐색 004

[수학 탐색 004](parallel-mathematical-pilot-v0.4.md)에서 A의 고정 E 요약과 R readout의 구분 신호를 실제 graph로 검증했지만 richer E-only도 해당 기록을 구별할 수 있었다. B는 query-independent current-revision projection과 최초 변경 이후 suffix replay를 별도 정책으로 검증했다. 기존 ordered continuation과 구분하며 완전한 causal unlearning이나 비용 개선을 주장하지 않는다. 두 후보의 설계 동결 전이다.


## 10. 병렬 탐색 005

[공통 동결 백본 계약](parallel-mathematical-pilot-v0.5.md)에서 A/B memory read를 동일 residual interface에 연결하는 제한 witness를 검증했다. B diagnostic map은 최종 neural 표현이 아니다. N-gram/LoRA를 backbone의 필요조건으로 두지 않으며 후보 checkpoint는 미동결. 실제 LLM 결합/학습은 후속 M6에 한정한다.


## 11. 병렬 탐색 006: 내부 모델 경계 및 B neural 후보

[내부 neural state 후보](parallel-mathematical-pilot-v0.6.md)는 B의 고정 명시 규칙/통계 reference와 별도인 학습 가능한 query-independent latent write/read graph다. 기존 A와 동일 19,002 parameter layout, 36×33 tensor state 및 fixed-cohort authoritative publication. 기존 명시적 가설/구조 수정의 논리 검증을 neural slot lifecycle 완료로 해석하지 않는다. 외장 DB 기반 reasoning이 최종 목표가 아니며 state/contributor lineage의 보존과 별도 backend 실행은 구분한다. Qwen4 출시 이후 checkpoint 접근성에 따라 실제 M6에서 backbone 재선정. 두 모델 미동결.


## 12. 병렬 탐색 007: P17과 공통 neural weighting

[정보량 및 클러스터 갱신](parallel-mathematical-pilot-v0.7.md)에서 A/B 공통 fixed weighting을 별도 검증했다. 동일 cluster 내 homogeneous repeat invariant, partial heterogeneous duplicate 및 raw-vs-weighted missingness 반례를 기록했다. B는 complete-cluster union에서 query-independent stored tensor subset을 사용할 수 있으며 partial cluster는 거부한다. 실제 dependence estimator/학습된 중요도, 구조 발견, G06, 공정 비용 및 설계 동결 미완료. 기존 후보 보존.


## 13. 병렬 탐색 008: B-dynamic neural 후보

[동적 latent slot](parallel-mathematical-pilot-v0.8.md)에서는 B-static의 36 fixed prototypes와 달리 최대 36 active slots를 evidence geometry로 birth/split/merge/retire한다. 실제 pre-query state와 projected ordered replay를 검증하되 same final evidence/same cap에서 path dependence가 있음을 기록했다. Geometry-only merge와 mean representation에 반례가 있어 최종 구조 정책으로 채택하지 않는다. A/B-static/explicit grammar reference 유지. Parameter usage 및 mass normalization이 다르므로 별도 matched controls 필요. 두 설계 미동결.
