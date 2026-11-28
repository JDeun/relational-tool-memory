# RTM 병렬 수학 탐색 008 — 유한 용량의 동적 신경 관계 슬롯 및 계보 재생

2026-11-28. 기준 commit 13dadee53c3acc89d638e4fb29a577fe5ddcc37c. [개념 v0.3](concept-freeze-v0.3.md)의 P02/P06/P07/P15/P16/P17/P18, [유한 grammar 구조 수정](parallel-mathematical-pilot-v0.2.md), [projected history](parallel-mathematical-pilot-v0.4.md), [B latent neural tensor](parallel-mathematical-pilot-v0.6.md), [공통 weighted memory](parallel-mathematical-pilot-v0.7.md)의 후속. **M3 수학 후보 및 고정 반례 fixture**다. 기존 A/B 수식과 결과를 보존한다. 모델 내부 tensor writer/reader를 연구하며 외부 DB에 추론을 위임하는 구조가 아니다. 실제 fitting, pretrained LLM 실행, held-out efficacy, hidden-variable discovery, 최종 설계 동결을 하지 않았다.

## 1. B-014 — 구조 변경의 정의역 및 설계 선택

기존 B v0.6/v0.7은 36개의 learned prototype을 미리 두고 각각에 soft kernel mass를 쓴다. 새로운 B-dynamic 후보는 bounded active slot의 분할 구조를 경험에 따라 형성한다. 관계 표현의 구조 변화는 P16의 한 부분이다. 관측되지 않은 변수의 생성이나 인과 그래프 발견과는 구분한다.

A는 기존 query-conditioned pair slots, B-static은 기존 query-independent learned prototypes로 유지한다. B-dynamic은 별도의 write/read 및 discrete structure policy이며 B-static의 대체 결정을 내리지 않았다.

고정 파라미터 φ, 동일 authoritative evidence view, v0.7의 사전 선언된 dependence cluster/reliability/information weight $w_i$를 사용한다. 다음은 추가 설계 선택이다.

- capacity C=36, declared row cap=256, explicit publication schedule cap=256.
- 구조 형성은 fully-known categorical features이며 $w_i>0$인 observation만 대상으로 한다. 누락/OOV source는 개별 경험 E에 보존하며 관계 슬롯에 억지로 할당하지 않는다. 따라서 A/B-static과 effective R source set이 다를 수 있음을 명시한다.
- 새 latent code $z_i=\frac1J\sum_{j=1}^J\tanh B_j[x_{ij}]$, J=9, $z_i\in[-1,1]^8$. 기존 learned embedding table의 값을 사용하므로 새 text encoder를 추가하지 않는다. 단순 평균은 초기 proposal geometry 후보일 뿐 기능 관계 의미의 충분통계라는 가정은 하지 않는다. outcome은 geometry에 직접 사용하지 않는다.
- 각 active slot의 member set $C_r$은 disjoint하며 union은 현재 eligible geometry rows 전체다. slot identity와 parent events는 versioned publication의 계보로 보존한다. 하나의 replay 내부에서 새 slot ID는 단조 증가한다. 다른 projected replay의 같은 숫자 ID가 같은 관계라는 보장은 없다. publication cutoff + local ID로 식별한다.

$$
m_r=\sum_{i\in C_r}w_i,\quad
\mu_r=\frac{\sum_{i\in C_r}w_iz_i}{m_r},\quad
D_r=\sum_{i\in C_r}w_i d(z_i,\mu_r),\quad
d(u,v)=\|u-v\|^2/8.
$$

positive geometry member weights만 포함하므로 active slot의 분모는 양수다. 모든 coordinate는 bounded다.

## 2. T37 — 유한 lifecycle과 distortion 계약

하나의 publication transition에서 이전 active slots의 member revision을 현재 valid revisions와 교차하고, 빈 slot을 RETIRE한다. 현재 weights로 center를 다시 계산한다. 미할당된 revision은 deterministic lexical order로 처리한다.

| operation | 후보 정책 |
| --- | --- |
| BIRTH | nearest center distance가 join=.02보다 크거나 기존 center가 없고 capacity에 여유가 있을 때 새 slot |
| ATTACH | 기존 nearest center에 할당. capacity 부족으로 먼 경험을 강제 할당한 경우 refused counter 증가 |
| SPLIT | 남은 capacity가 있고 slot 내 farthest-pair distance>.08. 두 anchor로 nearest partition 후 양쪽 mass≥.1, distortion이 엄격히 감소할 경우 parent를 새 두 child로 교체 |
| MERGE | center distance≤.005인 두 slot을 하나의 새 child로 합침 |
| RETIRE | 현재 surviving geometry members가 0인 slot을 제거 |

한 transition에 birth는 남은 capacity 범위 내, split 한 번, merge 한 번만 허용한다. 선택과 tie-break는 canonical order와 slot ID를 사용한다. threshold 비교의 작은 slack 1e-12는 binary64 경계의 방어적 규칙이지 수치 인증이 아니다. nearest center tie는 수치 거리와 ID에 의해 결정된다. thresholds 및 capacity는 이번 설계 후보이며 held-out 결과로 최적화한 값이 아니다. weak evidence/capacity saturation이 실제 예측에서 기권 조건으로 연결되는지는 후속 G06 작업이다.

**T37 partition invariant.** 초기 빈 partition에서 삭제는 eligible set과의 교차다. 새로운 row는 오직 하나의 slot에 넣으며 birth는 singleton을 만들고, split은 disjoint partition, merge는 disjoint union이다. 퇴역은 empty slot에만 적용한다. 귀납적으로 활성 membership은 geometry-eligible set의 partition이며 active count≤C이다. 따라서 evidence를 중복 소유하지 않는다. raw evidence archive는 slot retirement와 무관하다.

weighted Euclidean distortion의 centroid는 fixed membership에서 weighted mean일 때 최소다. split으로 partition을 세분하면 두 child가 기존 parent center를 공유하는 선택도 가능하므로 최적 child centroid의 total distortion은 증가하지 않는다. 구현은 실제 strict decrease를 검사한다. 두 slot A,B를 합칠 때 증가량은

$$
D_{A\cup B}-D_A-D_B
=\frac{m_Am_B}{m_A+m_B}d(\mu_A,\mu_B).
$$

즉 작은 center 거리와 bounded mass 아래 geometric cost 증가를 제한할 수 있다. 하지만 이 목적은 label/outcome predictive loss가 아니다. 같은 center라도 두 slot의 value/mass와 downstream nonlinear read가 달라질 수 있다. merge의 prediction equality를 보장하지 않는다.

실제 fixed tensor fixture: split 이전 distortion=1.2815973676794508, 이후=0. 별도 two-center fixture의 merge increment=0.00019636363636363634, weighted identity=0.00019636363636363634. 동일 center를 가진 opposite outcome rows를 merge한 actual read max probability difference=0.00002987838064621995. 이 반례로 geometry-only merge를 의미적으로 안전한 최종 정책으로 채택하지 않는다. 추가로 capacity=1일 때 forced assignment 1건을 기록했으며 근거를 누락하지 않았다. split은 explicit constructed parent와 실제 reachable bounded history(두 slot 사용→forced assignment→다른 slot 퇴역→split) 양쪽에서 검사했다. merge는 constructed parent fixture에서 검사했고 실제 운영 중 발생 빈도는 미측정이다.

## 3. B-015 / T38 — 내부 neural write/read, 가중치 보존 및 미분 경계

현재 geometry center를 모델 내부 relation tensor의 code로 연결한다. shared offset $s=\tanh C_1$ 및 shared scale $\gamma=1+\sigma(\eta_1)$를 사용한다. 모든 slot은 동일 learned transform을 공유하며 born slot마다 새로운 trainable matrix를 생성하지 않는다.

$$
c_r=\tanh(\mu_r+s),\qquad k_r=\tanh(W_cc_r+b_c).
$$

기존 B encoder의 row key/value $k_i,u_i$로부터

$$
a_{ri}=\mathbf1[i\in C_r]w_i\exp[-\gamma d_m(k_i,k_r)],\quad d_m(k,k')=\|k-k'\|^2/32,
$$

$$
(S_r,n_r)=\sum_i a_{ri}(u_i,1).
$$

E read는 v0.7 weighted episode read를 유지한다. R read는 동일 $z_r'=[S_r/(n_r+\epsilon);\log(1+n_r)]$, relation transform, query affinity, gated fusion, outcome head를 사용한다. 비활성 slot은 zero mass tensor로 padding한다. source geometry가 complete하지 않아 slot에 속하지 못한 경험도 E가 읽을 수 있다. 전체 query가 not-ready이면 E/R memory read는 꺼진다.

T38: disjoint membership과 bounded kernel 때문에 $0\le a_{ri}\le w_i$, $\sum_r n_r\le\sum_iw_i$, $|S_{rj}|\le n_r$. 기존 static B의 1/P soft assignment normalizer와 달리 hard ownership은 각 row를 한 slot에만 쓴다. 따라서 **normalization, geometry, active parameter와 구조 용량을 동시에 변경한 새로운 후보**다. 초기 결과로 A/B efficacy나 mass-matched superiority를 판단하지 않는다. 후속 static hard-partition control, normalization-matched control, fixed 36 prototype, E-only/Generic Pooling, A pair-slot 비교를 사전 등록해야 한다. 고정 용량을 서로 비교하더라도 storage 및 lifecycle/write/read FLOP은 별도 accounting해야 한다.

실행 reference는 기존 19,002 parameter allocation을 재사용하되 slot/scale block의 첫 9개 좌표만 공유 사용한다. 나머지 35×9=315 좌표는 data graph에서 사용하지 않는다. 따라서 structurally used parameter count는 18,687; 이는 모든 사용 좌표가 각 fixture에서 nonzero gradient라는 의미는 아니다. A와 B-static은 기존 19,002. 별도 parameter matching 후보 및 regularizer의 active-count normalization을 이후 정의해야 한다. 현재 기존 graphSetup의 unused static prototype 및 padding까지 실행하며 실제 compute 절감 주장을 하지 않는다.

discrete partition transition은 미분 가능하지 않다. training 후보는 구조를 고정한 구간에서 current φ의 embedding/key/value/center/readout을 differentiable하게 다시 계산한다. 현재 finite difference는 **partition 고정 조건부**의 NLL이다. 구조를 바꾸는 threshold crossing의 derivative, end-to-end differentiable structure learning, optimizer convergence는 미검증이다. 12 parameter blocks의 하나씩 활성 좌표에 대해 central FD 최대 discrepancy=2.24334995024833e-11, dormant scale 좌표의 data gradient=0 확인. 실제 fitting을 한 것이 아니다.

## 4. B-016 / T39 — 순서 의존적 구조 계보와 pre-query publication

동일 최종 evidence 및 동일 capacity=2에서 서로 다른 reachable arrival schedule이 다음 partition을 만들었다.

- a,z 먼저, mid 나중: ["a,mid","z"]
- a,mid 먼저, z 나중: ["a","mid,z"]

따라서 최종 active evidence만으로 state가 유일하게 결정되는 commutative set map이라고 할 수 없다. cutoff/구조 결정 schedule, policy/config, parameter contents, registry/vocabulary, arithmetic version, member/parent lineage를 함께 보존해야 한다.

단순 ordered continuation은 이전에 구조 선택에 기여한 부적격 row의 영향이 남을 수 있다. 별도 DynamicBank witness는 [탐색 004](parallel-mathematical-pilot-v0.4.md)의 projected-history 원리를 사용한다. 실제 MathLedger 및 FrozenEvidencePolicy, fixed source descriptor에 bound하여 publication c마다 사전 structure schedule의 view들을 재생한다. 현재 active valid revisions의 set으로 각 역사적 view를 투영하고 surviving cluster rows에 대해 denominator를 재계산한다. 새 corrected revision을 과거 cutoff로 backdate하지 않는다.

$$
\bar V_j^{(c)}=\operatorname{Reweight}(V_j\cap R_c),\quad
\bar S_j^{(c)}=U_\phi(\bar S_{j-1}^{(c)},\bar V_j^{(c)}).
$$

여기서 intersection은 revision ID 기준이다. 동일 ordered input prefix 및 fixed deterministic U라면 이전 cached state를 재사용해도 full projected replay와 같다(기존 T27의 귀납법). 최초 변경 cutoff 이후 suffix를 재계산한다. 매번 full projected oracle을 직접 대조한다. 이는 현재 살아 있는 raw row의 content dependency에 관한 보수적 계약이고, schedule/grammar/config/learned parameters에 남은 과거 영향의 unlearning은 아니다. 이전 publication을 변경하지 않으며 새 version을 생성한다.

이번에는 publication에서 실제 encoded E rows, derived slot center/key/scale 및 R tensor를 계산·저장하고, read에서 그것을 constant state로 주입해 기존 weighted neural readout을 실행한다. read는 미래 query를 사용해 membership을 다시 제안하지 않는다. fixture의 separate graphSetup은 reader parameter/query를 구성하지만 dynamic writer를 호출하지 않는다. cached read는 inference-only이며 differentiable write/read를 검증할 때에는 graph를 재구성한다.

**scope boundary:** 동적 slot 구조는 모든 source row의 기하학적 영향과 weight denominator를 받는다. B-static v0.7의 complete-cluster subset property가 그대로 성립하지 않는다. 실제 pre-capture publication(cutoff−1)이 있고 frozen policy/vocab 및 weighted authoritative current read rows가 publication rows 전체와 정확히 일치하는 경우에만 structural read를 허용한다. 현재 query cluster의 제외, 일부 eligibility change, 새/unknown support가 구조에 영향을 줄 수 있으면 prior diagnostic으로 fail closed 한다. arbitrary cluster subset을 허용하는 개선은 별도 scope-conditioned/projection publication 또는 구조 독립 분해가 필요하다. structurallyAdmissible은 최종 G06 decision acceptance가 아니며 no-known-mass/JS/coverage/capacity gate는 후속이다.

실제 ledger fixture의 projected publication:

| cutoff | active slots | 재사용 prefix transitions | 재계산 transitions |
| ---: | ---: | ---: | ---: |
| 17 | 2 | 0 | 1 |
| 19 | 2 | 1 | 1 |
| 21 | 2 | 1 | 2 |
| 23 | 1 | 0 | 4 |

stored/direct probability discrepancy=0, 비교된 state도 일치했다. correction 이후 이전 revision은 projected source에서 제거, corrected revision은 commit 이후에만 나타났다. retraction 후 과거 publication/예측은 동일. 별도의 unprojected ordered lifecycle replay 4 snapshots/maximum probability discrepancy=0. actual authoritative common view 3 rows를 사용하는 A와 B-dynamic의 paired probability vectors도 JSON에 기록했다. 동일한 관측 입력의 계산 witness이지 두 모델이 학습된 상태의 성능 비교는 아니다. full history scan, full oracle, full state serialization이 필요해 suffix reuse count를 실제 wall-clock gain으로 해석하지 않는다.

## 5. 반례와 다음 설계

평균 embedding은 서로 다른 field composition을 같은 latent code로 만들 수 있다. constructed embedding table에서는 서로 다른 field의 한 category 변화가 같은 평균으로 수렴하여 latent distance=0, slot 하나가 되었다. 실제 trained embedding에 대한 발생 확률은 모르며 평균 representation이 충분하다는 보장이 없다.

같은 geometry center에서도 prediction-changing merge를 확인했으므로 output-aware split/merge acceptance, retained evidence의 predictive distribution 및 uncertainty 변화를 별도로 정의해야 한다. 새 구조를 목표 outcome만 맞추도록 post-hoc 선택하면 미래/holdout leakage 및 model selection 문제가 발생한다. training-only chronological validation와 비용/불확실성까지 포함한 preregistration이 필요하다. 구조 자체의 semantic identifiability, 새로운 변수의 proposal, causal assumptions 및 P15/P16/P17/P18의 전체 충족을 주장하지 않는다.

A는 고정 관계의 inductive bias와 실제 fitting 조건이 남아 있다. B-static과 B-dynamic 및 explicit grammar reference도 모두 유지한다. 이후 B의 semantic/predictive lifecycle, A/B actual gate 및 scope contract, model-family selection, dependence/representation/cost, 원래 P01~P23의 종합 수학 감사와 근접 선행연구 비교를 진행한다. 모든 in-scope 수학/논리 blocker를 해결하고 양쪽 최종 설계 및 비교 계약을 동결하기 전 M4로 진입하지 않는다.

## 6. 검증 및 실패 이력

[코드](../research/reference/math-parallel-pilot-v0.8.mjs), [첫 7/7](../research/results/math-parallel-pilot-v0.8-initial.json), [통합 초기 5/11](../research/results/math-parallel-pilot-v0.8-integration-failure.json), [최종 13/13](../research/results/math-parallel-pilot-v0.8.json). 첫 lifecycle witness 후 actual writer/publication 분리 및 same-cap path counterexample, reachable split, weighted merge identity와 strict admission을 추가했다. integration refactor에서 active 변수가 relationGraph scope에 없어 6 test가 ReferenceError로 실패했다. reference를 structure.slots로 복구하고 malformed state 검증, geometry-equal prediction-changing merge를 추가했다. 검증 기준을 완화하지 않았고 실패 결과를 보존한다. v0.7에는 필요한 helper export만 추가했다. 최종 V8 13/13, independent Node CI 후속 확인. **학습 성능 실험 및 설계 동결 미착수.**


## 독립 Node CI 확인

[GitHub Actions run 46127850739](https://github.com/JDeun/relational-tool-memory/actions/runs/46127850739), commit `64dcdd3474c777ee766fb6f788f7ed257703efb0`, job `140926310641`: completed/success. 기존 19개 및 신규 Parallel bounded dynamic neural slot lifecycle and projected replay를 포함한 20개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.8-ci.json). 실제 학습/성능, 의미적 관계 발견, 계산 절감 또는 M3 완료의 증거는 아니다. 통합 실패와 geometric counterexample은 보존한다.
