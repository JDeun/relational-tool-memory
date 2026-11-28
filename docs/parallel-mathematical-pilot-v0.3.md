# RTM 병렬 수학 탐색 003 — 예측, 기권, 구조 계보 및 동결된 평가 계약

2026-11-28. 기준 commit 3ce23a058ab0478dfbc4c8b54e5cedeab2e0e4f2. [탐색 001](parallel-mathematical-pilot-v0.1.md), [탐색 002](parallel-mathematical-pilot-v0.2.md), [불확실성 수학](mathematical-uncertainty-v0.2.md), [정보 가용성](mathematical-admission-v0.2.md)의 후속. **두 아키텍처 모두 설계 미동결 상태다.** 이 작업은 고정 수학 fixture 및 연산 경계의 검증이며 fitting, M4 데이터 생성기, held-out efficacy benchmark, production inference 또는 실제 원인 발견이 아니다. A의 기본 학습 목적 및 B의 초기 구조 정책을 교체하지 않는다.

## 1. A-007 — 실제 E/R 예측의 증거 충분성 gate

동일 MathLedger historical view의 적격 support A_q에 대해 group weight w_i=1/|G_g(q)|를 고정한다. 관측 label이 있으면 known, null이면 missing.

$$
m(q)=\sum_{i\in A_q} w_i\mathbf1[y_i\ne\bot],\quad
b(q)=\sum_{i\in A_q} w_i\mathbf1[y_i=\bot],\quad
G=m+b.
$$

G=0이면 missing fraction은 undefined이며 기권한다. otherwise $f_{\bot}=b/G$. 실제 기존 vectorForward의 probability p와 독립적인 pre-outcome gate는 다음과 같다.

$$
\delta(q)=\mathbf1[\text{query ready}]\mathbf1[m\ge m_{\min}]
\mathbf1[G>0]\mathbf1[f_\bot\le f_{\max}].
$$

$$
\operatorname{accept}(q)=\delta(q)\mathbf1[\tau\ne\bot]\mathbf1[\max_y p_y\ge\tau].
$$

본 fixture의 minKnown=1, maxMissing=.4, confidence threshold는 테스트별 고정 값이다. 운영 모델의 추천 설정이 아니며 model selection 이전에 동결해야 한다. 이 gate는 common eligible group mass를 쓴다. 신경망의 실제 affinity가 낮거나 relevant evidence를 무시해도 raw known mass가 충분할 수 있으므로 relevance, 독립성 또는 calibration의 보장이 아니다. outcome argmax와 기권 여부, 불합격 이유를 분리한다.

**T23.** δ=0이면 어떤 확률값이나 confidence threshold도 acceptance를 가능하게 하지 않는다. actual A에 고정 head bias를 주어 success를 매우 높게 예측하도록 만든 결과, 모든 eligible 결과가 누락되어도 max confidence=0.9723416154314616이었다. gate가 이를 거부했다. query missing/OOV, known mass 부족, undefined/큰 missing fraction의 반례를 확인했다. 실제 학습된 A의 overconfidence를 측정한 것이 아니다.

## 2. B-006 — 경쟁 예측 가설에서 결과 분포로

[탐색 002](parallel-mathematical-pilot-v0.2.md)의 fixed finite grammar와 group-average penalized scores를 사용한다. 새로운 inference read adapter를 구성했다. 선택된 활성 predictive rule들의 score s_h로부터

$$
\omega_h=\frac{\exp s_h}{\sum_{k\in K}\exp s_k},
\quad p_B(y\mid q)=\sum_{h\in K}\omega_h p_h(y\mid a_q,n_q).
$$

각 rule은 예상 status에 .8, 나머지 네 status에 각각 .05의 확률을 준다. 이는 고정된 normalized **predictive component**다. weight는 기존 generalized score의 softmax이지 Bayesian posterior나 실제 causal probability가 아니다. A는 uniform prior mixture를 갖는 neural predictor이며 B는 동일 공개 prior를 입력으로 받되 valid rule mixture가 존재할 때에는 component probability를 그대로 혼합한다. B에서 prior는 unusable state의 diagnostic fallback이다. 이 차이를 숨기지 않으며, 양쪽의 fitted architecture 또는 동일 model class 비교라고 하지 않는다.

**T24.** nonnegative weights의 합이 1이고 component마다 simplex이면 혼합도 simplex이고 min probability≥.05이다. B의 rule disagreement를 entropy gap으로 정의한다.

$$
J(q)=H(p_B)-\sum_h\omega_h H(p_h)
=\sum_h\omega_h D_{\mathrm{KL}}(p_h\Vert p_B).
$$

KL nonnegativity로 $J\ge0$. 가설 index H의 분포 ω와 outcome Y의 conditional distribution p_h에 대한 mutual information이므로 $J\le H(\omega)\le\log |K|$. 양의 weight를 가진 모든 component prediction이 동일할 때 J=0이다. 가설 weight의 entropy 자체와 outcome prediction disagreement는 다르다. 참고 진단으로 최대 pairwise TV를 기록한다. J와 TV는 model-family disagreement의 측정이며 관측으로 확인한 causal uncertainty나 모집단 error bound가 아니다.

| 고정 fixture | success | other_error | J (nats) | 해석 |
| --- | ---: | ---: | ---: | --- |
| 두 가설 weight .5/.5, query에서 예측 일치 | .8 | .05 | 0 | 가설을 구별하지 못해도 outcome은 일치 가능 |
| 두 가설 weight .5/.5, query에서 예측 상충 | .425 | .425 | .3990147388199947 | 예측 불일치, TV=.75 |
| AND 채택 이후 weight .1/.1/.8 | .725 | .125 | .16477686547332238 | 새 구조의 점수가 실제 prediction에 반영 |

기타 세 class는 각각 .05. 마지막 행은 actual A와 동일 Ledger view의 4 known group으로 계산한 paired case이다. 이때 B-specific maxJS=1을 사용하여 mixture read 자체를 확인했다. 일반 gate fixture maxJS=.1이라면 J=.164...는 기권한다. 이 설정 선택은 mathematical witness 확인용이며 실험적으로 최적화한 policy가 아니다.

B는 공통 A_q에 대한 gate 외에도 fixed source cohort의 usable outcome mass를 따로 검사한다. auth/network가 unknown이면 outcome label이 있더라도 이 rule bank에 대해서는 missing으로 센다. B cohort denominator는 해당 source scope의 group rows로 정의하고, A의 broad-view denominator와 반드시 같지는 않다. B의 rule score에 쓰인 공개 두 predicate가 frozen vocabulary에서는 OOV인 경우 해당 구조를 읽지 않는다. usable structure가 없으면 prior-only diagnostic과 hard rejection을 반환한다. fallback을 successful prediction으로 세지 않는다.

**반례:** 모든 활성 가설이 같은 잘못된 예측을 한다면 J=0이고 confidence=.8이어도 실제 constructed target은 failure일 수 있다. 따라서 agreement는 정확성이나 calibration을 보장하지 않는다. missing mechanism, model misspecification, 관측 등가 가설, 새로운 변수의 불가능성은 기존 T9/T14와 동일한 한계다.

## 3. B-007 / T25 — 구조 상태 자체의 근거 누수

B의 history-dependent ADD/RETIRE/REACTIVATE는 현재 active evidence만의 함수일 필요가 없다. 예전에 구조를 채택할 때 사용한 증거가 지금은 부적격하더라도 active hypothesis set을 통해 간접 영향이 남을 수 있다. 현재 score에서 철회된 관측을 제외했다는 사실만으로 이 구조 계보가 제거되었다고 증명할 수 없다.

보수적인 초기 읽기 계약:

1. B의 ordered structure decision schedule의 마지막 cutoff는 query capture 직전이어야 한다. query-time proposal이나 최신 상태 fallback을 허용하지 않는다.
2. 구조가 마지막으로 갱신된 시각과 query capture 시각의 source cohort active/valid rows를 대조한다. 시간만 진행되어 expiry가 달라져도 stale 상태는 거부한다.
3. 모든 historical structure decision에 쓰인 **전체 cohort row**(점수를 계산하지 않은 missing/unknown row도 group 분모에 영향을 주므로 포함)의 revision ID가 현재 A_q에 속해야 한다. scoring에 쓰이는 두 predicate의 encoded knowledge도 검사한다.
4. 하나라도 불일치하면 해당 상태에 기초한 mixture를 반환하지 않고 prior-only diagnostic 및 기권을 선택한다. 과거 capture는 원래 schedule로 그대로 재생할 수 있다.

**T25의 범위.** 동일 rule/decision schedule 및 deterministic replay에서 각 historical transition의 raw contributor/denominator row가 현재 적격 evidence의 부분집합이면 이 fixed grammar transition은 현재 부적격 raw observation의 값을 직접 읽지 않는다. 이는 schedule/grammar 자체가 외부 hidden outcome에 의해 선택되지 않았다는 가정 아래의 제한된 information-set property다. 전체 proposal lineage, policy revision, 외부 source, adaptive decision schedule의 진위까지 증명하지 않는다.

실제 fixture: 새로운 AND가 채택된 상태에서 기존 관측을 CORRECT하면 old revision에 의존한 schedule의 읽기를 거부했다. 같은 원래 query의 prediction은 유지했다. query 직전에 **현재 evidence만으로 새 epoch**를 초기 단일 후보에서 시작하면 read가 가능해졌다. 새 epoch는 기존 구조를 그대로 이어받는 갱신과 다른 알고리즘이며 hysteresis를 잃을 수 있다. 어느 정책이 실제 수정 효율/학습에 더 나은지는 검증되지 않았다. 이 후보는 진실성이나 효율을 보장하는 대신 잘못된 구조 재사용을 fail-closed로 제한한다. expiry 및 query 동일 그룹 exclusion 반례도 확인했다.

B가 현재 strict path 아래 과거 관측 정정 시 기권한다는 것은 중요한 비용/coverage 한계다. 다음에 lineage-aware partial invalidation, affected proposal replay, explicit epoch/version 선택을 검토해야 한다. reference는 모든 과거 structure schedule과 row를 다시 읽는 correctness witness이며 production incremental read나 저장/계산 효율의 증거가 아니다.

## 4. AB-002 — 불변 평가 artifact의 초기 계약과 family-wise threshold accounting

기존 [T16](mathematical-uncertainty-v0.2.md)의 conditional simultaneous risk bound를 실제 A inference와 B mixture의 pre-outcome gate에 연결했다. 새 FrozenEvaluation witness는 다음을 고정한다.

- manifest와 train-only vocabulary, policy, prior revision; A parameter contents, B의 fixed grammar/structure schedule, gate 설정, 후보 threshold grid, alpha와 risk target, training evidence cutoff. 실제 학습 checkpoint가 아니라 고정 fixture parameters다. canonical serialization은 content equality이며 암호학적 인증 또는 durable registry는 아니다.
- held-out capture 전에 구성하며 validation/test capture는 frozen registry를 사용해야 한다. 새 학습 observation/정정·철회로 train active record가 바뀌면 평가를 거부한다. explicit same-split adaptive held-out support는 허용하지 않는다. 선언된 group/episode의 cross-split 중복 및 정정된 train group의 held-out group 중복도 거부한다. global family/template provenance 또는 실제 independence의 증명이 아니다.
- validation의 모든 선언된 capture에서 prediction을 각 decision cutoff로 재생한다. label은 모든 validation capture의 active observation record가 처음 갖춰지는 prefix에서만 읽는다(null status도 기록된 missing label로 포함). 직전 prefix에 완성된 validation records가 없었는지 검사한다. 이 판단은 같은 capture의 retracted entity를 재활성화하지 않는 기존 evidence replay에 의존한다. 따라서 label correction 후 현재 상태를 골라 threshold를 다시 선택하는 것을 허용하지 않는다. test capture가 이미 존재하는 label cutoff는 거부한다.
- B의 frozen initial schedule은 train cutoff에서 끝난다. 후속 query마다 같은 frozen train evidence로 query 직전 schedule publication을 결정론적으로 재계산한다. 새로운 held-out label을 점수에 사용하지 않는다. time/validity가 달라져 structure lineage를 사용할 수 없으면 기권한다. 이 publication 및 chronological sampling이 독립 cluster 가정을 깨뜨리지 않는지는 별도 실제 데이터 계약이 필요하다.

두 모델 A/B 및 각 모델 M개의 threshold가 사전에 정해진 경우 전체 error budget alpha를 모델별 alpha/2로 분배하고 기존 T16의 two one-sided inequalities 및 threshold union bound를 적용한다. group 수 G일 때 각 모델의 radius:

$$
h=\sqrt{\frac{\log(4M/\alpha)}{2G}}.
$$

수식은 동일 alpha와 M을 갖는 두 fixed model family의 bound다. 일반 K models라면 log(2KM/alpha). 이는 후보가 결과를 보기 전에 고정되고, frozen state에 조건화한 independent IID group과 evaluation law, group 내 missingness worst-case assumption이 성립할 때만 유효하다. test group의 결과는 사용하지 않았다. 같은 validation으로 추가 모델, loss, maxJS 등을 tuning하면 해당 family까지 accounting하거나 독립 validation이 필요하다. confidence upper bound의 directed rounding은 아직 구현하지 않았다.

실제 두 validation fixture group, grid [.5,.8], alpha=.05, risk target=.2로 실행했다. alpha/model=.025, radius=1.1264073214465788, 한 query label이 missing. 양쪽 threshold selection 결과는 null(reject-all)이었다. 이 결과는 작은 sample에서 certification을 과장하지 않는 검증이며 두 모델의 실제 calibration 성능을 측정한 것이 아니다. 현재 artifact는 통계적 sampling independence와 학습 data/weights의 진위, 학습 비용, 실제 inference threshold decision의 운영 배포를 보장하지 않는다.

## 5. 실행 기록, 결정 및 남은 범위

[코드](../research/reference/math-parallel-pilot-v0.3.mjs), [실행 결과](../research/results/math-parallel-pilot-v0.3.json), [누적 실험 등록부](../research-history/parallel-experiment-register.md). 기존 A forward, Ledger, B grammar 및 T16 함수 본체를 재사용했다. 두 기존 module에는 export/CLI guard만 추가했다. 최초 V8 9개 fixture 통과 이후 frozen policy/prior/vocab, first-complete label cutoff, declared cluster overlap, predicate encoding 경계 보완 후 저장된 source bodies를 실행해 최종 10/10 통과했다. 독립 Node CI는 별도 확인 기록을 추가한다.

A G06의 실제 gate/threshold adapter와 G01의 제한적 freeze 계약, B의 score-to-prediction 및 구조 계보의 반례/보수적 읽기 후보를 확보했다. 관계 메모리 자체의 학습 유도, 정보량/독립성, proposal 구조의 부분 재평가, latent/hybrid 표현, source authenticity, 전체 통계적 추정 대상 및 실제 matched workload, G07/G08/G09와 B0–B5의 최종 정의/동결은 남아 있다. 원래 연구의 목표를 좁혀 완료라고 표시하지 않는다. **수학설계가 계속 변하는 단계이며 모델 구현·학습·M4 성능 실험은 미착수다.**


## 독립 Node CI 확인

[GitHub Actions run 46123421045](https://github.com/JDeun/relational-tool-memory/actions/runs/46123421045), commit `49f76b202f2f5a3b149bd55a22c9e60f3b143a82`, job `140912636488`: completed/success. 기존 14개 및 신규 Parallel predictive mixture and frozen abstention contracts를 포함한 15개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.3-ci.json). 고정 수학 fixture의 독립 실행 확인이며 실제 fitting, calibration, efficacy, 인과 발견 또는 M3 완료의 증거가 아니다.
