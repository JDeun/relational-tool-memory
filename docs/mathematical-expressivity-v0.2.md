# RTM v0.2 관계 표현력과 대조군 예산 — G05 수학 감사

2026-11-28. [수학 v0.2](mathematical-design-v0.2.md) §4, [기존 반례 T8/T9](mathematical-verification-v0.2.md), [G01 공통 admission](mathematical-admission-v0.2.md), [M3 gate](m3-exit-gate.md) 보충. 아래는 수식으로 확인한 성질과 독립 수치 witness이며 M4 모델 성능 실험이 아니다. Deep Sets/일반 set pooling의 선행성은 [기존 지식 수정 선행연구 감사](revision-prior-art-v0.1.md)의 범위를 이어받는다. 새로운 문헌 전체 또는 구현을 재감사한 것은 아니다.

## 1. 제한된 관계 kernel의 수학적 성질

query와 관측의 pair signature $t_r(x)=[e_j;e_k;e_j\odot e_k]$에 대해 고정 $\gamma_r>0$,

$$
K_r(x,x')=P^{-1}m_j(x)m_k(x)m_j(x')m_k(x')
\exp[-\gamma_r\|t_r(x)-t_r(x')\|^2/(3d_e)].
$$

이는 Gaussian RBF의 feature-map composition에 mask의 외적을 곱한 kernel이다. 고정 encoder/slot에서 finite Gram $G=D G_{RBF}D/P$이며 $D$는 pair known mask diagonal. 임의 $v$에 대해 $v^\top Gv=(Dv)^\top G_{RBF}(Dv)/P\ge0$이므로 PSD이다. Gaussian RBF PSD라는 표준 kernel 성질을 사용한다(새 정리라고 주장하지 않음). missing pair는 zero row/column이며, mask가 있다고 strict positive definiteness가 보장되지는 않는다. 전체 query-dependent gate와 nonlinear readout 또는 E score가 같은 kernel이라는 뜻도 아니다.

## 2. T12 — marginal statistics와 구분 가능한 관계 신호

두 binary feature의 8차원 embedding을 모든 coordinate에서 $-a$ 또는 $+a$로 두자 ($0<a<\tanh 5$, $\gamma\in(1,2)$). 다른 feature는 고정한다. query가 $(0,0)$일 때 unscaled pair kernel은 두 feature 일치 시 1, 하나 불일치 시 $k_1$, 모두 불일치 시 $k_2$이다.

$$
k_1=e^{-\gamma(4/3)(a^2+a^4)},\quad
k_2=e^{-\gamma(8/3)a^2}.
$$

$x=a^2$, $b=e^{-\gamma(4/3)x}\in(0,1)$라고 두면 $k_2=b^2$, $k_1=b e^{-\gamma(4/3)x^2}<b$. 따라서

$$
1+k_2-2k_1>(1-b)^2>0.
$$

네 binary 조합의 Gram은 Walsh/parity basis에서 eigenvalues $1+2k_1+k_2,\ 1-k_2,\ 1-k_2,\ 1-2k_1+k_2$를 가지며 모두 양수다. $P^{-1}$ scaling은 부호에 영향을 주지 않는다. 이 조건에서 해당 4-point Gram은 rank 4이다.

두 기록 $H_0,H_1$에 00/01/10/11 observation을 각 한 개씩 동일한 독립 group으로 제공한다. $H_0$의 성공 결과는 00/11, $H_1$의 성공은 01/10에 해당한다. 두 기록에서 각 단일 feature와 outcome의 모든 marginal frequency는 동일하며 전체 성공/실패 빈도도 같다. 그러나 query 00에서 해당 slot의 성공 channel 기여는

$$
S^{(0)}_{r,\rm success}-S^{(1)}_{r,\rm success}
=\frac{1+k_2-2k_1}{P}>0.
$$

두 기록의 $n_r$는 같으므로 normalized relation coordinate도 다르다. 이로써 **해당 pair slot의 통계가 단변량 feature-outcome marginal count만으로 복원되지 않음**을 증명한다. 전체 predictor가 항상 이 신호를 이용한다거나 새 조합의 outcome을 맞힌다는 증명은 아니다. 교차조건 통계, 일반 nonlinear pooling, full feature-conditioned latent value도 같은 구분을 수행할 수 있다.

실행 witness: $a$ 5개 × $\gamma$ 3개, 15개 binary pair case에서 동일 marginals, formula, positive difference 및 모든 eigenvalue 양수를 확인했다. 이는 데이터셋 성능 실험이 아닌 수학적 반례의 계산 확인이다.

## 3. T13 — unrestricted hierarchical set pooling으로의 정확한 포함 관계

E의 ungrouped score를 $b_i=\exp(k_q^\top k_i/\sqrt{d_m})$, R의 assignment를 $a_{ri}(q)$로 두고 query-dependent per-observation map을 정의한다.

$$
\Phi_q(i)=[b_i u_i;b_i;\,
a_{1i}u_i;a_{1i};\ldots;a_{Pi}u_i;a_{Pi}].
$$

같은 적격 근거 집합 $A_q$와 group에 대해

$$
F(q,A_q)=\sum_{g:k_g>0}\frac1{k_g}\sum_{i\in G_g}\Phi_q(i).
$$

이 벡터의 첫 block은 E numerator/denominator without epsilon, 나머지 $P$ block은 정확히 $(S_r,n_r)$이다. 이후 기존 E denominator smoothing, slot $z_r$ 및 learned slot key/value, R attention, fusion, probability head를 결정적 함수 $\Psi_\phi$로 묶으면

$$
p_\phi(y\mid q,A_q)=\Psi_\phi(q,F(q,A_q)).
$$

**증명:** 각 block의 선형성을 이용해 group 합과 관측 합을 펼치면 수학 v0.2 §4의 식과 성분별로 동일하다. $\Psi_\phi$는 기존 readout의 합성이다. empty/missing query mask는 동일하게 적용한다. 따라서 고정 φ, q 및 group semantics에서 이 V0 E/R 모델은 충분한 차원과 query dependence를 가진 계층적 permutation-invariant set aggregation으로 표현 가능하다.

현재 차원은 $(P+1)(d_m+1)=37\times33=1221$. 이는 특정 per-item map이 relation kernel을 내부적으로 구현하는 **구성적 포함 증명**이지, 작은 generic MLP가 그 map을 같은 계산량으로 학습할 수 있다는 주장도 아니고 모든 Deep Sets의 universal approximation 정리를 재증명하는 것도 아니다. 그룹화 정보를 버린 단일 observation pooling과의 비교에는 같은 그룹 정보가 제공되어야 한다.

**중요한 결론:** RTM이 충분한 용량의 generic query-conditioned hierarchical set functions 전체보다 더 큰 함수 표현력을 가진다는 주장에는 이 후보 구조로 근거가 없다. 관계 구조는 명시적 inductive bias, group-aware revision 및 고정 파라미터/연산/정보 예산에서의 전이와 sample efficiency에 대한 가설이다. 기존 단순 메모리보다 우위가 없으면 축소한다. 이 결과로 전체 개념 v0.3이나 장기 structural discovery를 반증한 것은 아니다.

### 3.1 전체 tensor forward의 독립 대조

별도 numerical oracle은 실제 parameter layout을 읽어 $\Phi_q$를 1221차원으로 구성하고 group마다 평균, group 간 합을 계산한다. 이 상태에서 E/R, slot readout 및 probability를 재계산하여 기존 vectorForward와 직접 비교했다.

3개의 고정 parameter vectors × 4 query 조건(일반, unseen tuple, missing query, empty support) = 12개 전체 shape fixture. $m_E,m_R,n_r,p$의 모든 coordinate를 대조한 최대 절대 차이 $3.3306690738754696\times10^{-16}$. 이 계산은 실수 동일성 증명의 구현 확인이다. unrestricted set map oracle을 별도 학습된 generic comparator로 평가한 것은 아니다.

## 4. 강한 대조군의 수학적 정의와 active parameter budget

### 4.1 비신경망 비교

공통 $A_q$, 동일 group denominator로 다음을 정의한다.

- prior-only: frozen $p_0$.
- exact grouped counts: $X_q$의 결과만 집계, [group smoothing](functional-transfer-v0.1.md). empty exact subset이면 prior.
- grouped marginal count: 각 known single field의 match를 사전 정의한 $1/J$ weight로 합산한다. missing pair와 동일한 missing mask convention을 쓰며 해당 단변량 통계를 보존한다. 예측은 비음수 count에 positive smoothing을 적용.
- grouped interaction count: 각 known pair의 두 field 값이 모두 일치할 때 $1/P$ weight로 집계. learnable embedding/kernel을 사용하지 않는 강한 교차조건 대조군.
- episodic retrieval: 공통 eligible 후보의 공개 feature로 사전 고정한 similarity 및 deterministic TopK. 공통 view의 group denominator를 그대로 쓸지 선택 후 subgroup denominator를 쓸지 비교 조건에 명시하며, 서로 다른 두 통계적 가중치를 같은 방법이라 부르지 않는다. TopK/temperature는 학습·validation 전에 후보 grid로 지정한다.

상수 smoothing은 baseline마다 동일한 declared prior와 positive strength를 쓰되 모든 hyperparameter 선택은 별도 동결한다. 각 방법이 다른 증거 subset을 조회해도 source/call budget은 같아야 한다.

### 4.2 generic neural pooling 대조군

RTM E+R과 동일한 feature/hidden/key/value 및 E path, fusion/head를 공유한다. R branch만 다음의 query-conditioned nonlinear per-item value pooling으로 바꾼다.

$$
v_i^G=\tanh(A_2\tanh(A_1[u_i;k_i;k_q]+b_1)+b_2),\quad
m_G=\frac{\sum_i w_i b_i^{E}v_i^G}{\epsilon_R+\sum_i w_i b_i^{E}},
$$

여기서 $b_i^{E}=\exp(k_q^\top k_i/\sqrt{32})$는 E의 ungrouped affinity(이 식의 $b_1,b_2$는 MLP bias와 별개), hidden width 15, input dimension 96, output 32. 별도 36 pair slot/explicit Hadamard pair signature가 없다. 이 비교군은 arbitrary set-function class 전체가 아닌 구체적인 유한 용량의 generic candidate이다. 같은 모든 정보/그룹 구조를 읽고 nonlinear interactions를 학습할 수 있다.

R-specific parameter count는 $36\cdot8+36+(32\cdot8+32)+(32\cdot41+32)=1956$.
generic full-bias branch는 $96\cdot15+15+32\cdot15+32=1967$, +11개(전체 약 0.058%). 보조 exact-count candidate는 hidden bias의 첫 4개만 학습하고 나머지 11개는 0으로 고정하여 1956개. padding/dummy parameter를 세지 않는다. bias 제약 자체가 inductive bias를 바꿀 수 있으므로 full-bias comparator를 함께 비교해야 한다.

### 4.3 standalone active parameter 수

$V_j=4$ fixture 기준. 일반 vocabulary 크기에서는 각 모델에 같은 $8\sum_j V_j-288$을 더한다. head-only는 E/R/gate를 제거한다. E-only/R-only는 사용하지 않는 memory branch를 제거하고 gate와 output projection의 dimension을 32로 줄인다. R-only의 Wk/Wq는 query key를 만드는 데 사용된다.

| 후보 | hidden H | trainable parameters | E+R 대비 |
| --- | ---: | ---: | ---: |
| E+R | 64 | 19,002 | 기준 |
| E+generic full bias | 64 | 19,013 | +11 |
| E+generic exact count | 64 | 19,002 | 0 |
| E-only natural | 64 | 14,966 | -4,036 |
| R-only natural | 64 | 16,922 | -2,080 |
| Head-only natural | 64 | 5,861 | -13,141 |
| E-only width control | 91 | 19,070 | +68 |
| R-only width control | 78 | 19,050 | +48 |
| Head-only width control | 215 | 18,998 | -4 |

도출: E-only $152H+5238$, R-only $152H+7194$, Head-only $87H+293$. 폭을 조정한 대조군은 단순 제거와 구별한다. 동일 H의 자연 ablation은 기능 제거 효과, width control은 parameter-capacity 차이 완화에 사용하며 width 자체가 달라지는 점을 숨기지 않는다. trainable counts가 같다고 항상 모든 fixture에서 nonzero gradient가 있다는 뜻은 아니다.

### 4.4 compute/학습 budget은 아직 동등하지 않음

동일한 E+R과 E+G의 shared encoder/gate/head 및 input/call budget을 고정한다. R-specific dense linear MAC는 slot별 Wc 및 WR에 대해 $36(8\cdot32+41\cdot32)=56448$ per query이다. pair signature/거리/kernel 및 value aggregation의 비용 $O(NP(3d_e+d_m))$와 slot attention을 추가해야 한다. generic dense MAC는 $N(96\cdot15+15\cdot32)=1920N$, 그 외 activation/attention/aggregation 비용을 따로 센다. 단순 parameter match가 FLOP/time match가 아닌 이유다.

추후 M3 안에서 실제 comparator full-dimensional implementation, forward/backward primitive count, 동일 fixed support/query source 및 grouped objective, full-batch objective/gradient evaluation 횟수와 backtracking budget, optimizer selection 및 비용별 Pareto 비교 조건을 확정한다. parameter equality만으로 compute까지 같다고 쓰지 않는다. 본 작업에서는 **수학적 비교식과 parameter count를 정의하고 검사**했지만 generic finite-width comparator의 학습/독립 역미분, 실제 cost profile/예산 동결을 하지 않았다. G05/G04 전체 종료 전의 잔여 작업이다.

## 5. 기록 및 연구 범위

[math-admission-v0.2.mjs](../research/reference/math-admission-v0.2.mjs), [결과 JSON](../research/results/math-admission-v0.2.json), [정보 가용성 계약](mathematical-admission-v0.2.md). 16 test groups, 15 pair cases, 12 full-shape set-oracle cases의 실제 V8 실행 기록. 이로써 G05의 표현력 포함 관계와 counterexample, 공정 비교의 parameter 후보를 확보했다. 통계적 일반화 우위, 실제 sample efficiency, compute-equivalent performance 또는 RTM의 신규성은 검증하지 않았다. P15/P16 구조 발견은 미해결이며 학습·M4 성능 실험은 여전히 차단한다.


## 독립 Node CI 후속 확인

[GitHub Actions run 46116019172](https://github.com/JDeun/relational-tool-memory/actions/runs/46116019172), 검증 대상 commit `16417d79875dbb4406706e4913263b26b0afa266`, job `140889935121`: completed/success. 기존 7개 검증 step과 신규 Mathematical admission and relational expressivity가 모두 success임을 job metadata로 확인했다. [CI 기록](../research/results/math-admission-v0.2-ci.json). 최초 V8 실행 JSON은 유지한다. 이는 같은 수학 witness의 독립 실행 성공이며 실제 source authenticity, 학습·효용·신규성 또는 M3 전체 완료 증거가 아니다.
