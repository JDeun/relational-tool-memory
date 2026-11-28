# RTM v0.2 결측·불확실성·통계적 추정 계약 — G06

2026-11-28. [수학 v0.2](mathematical-design-v0.2.md) §7, 8.4 및 [검증 T5/T6/T9/T10](mathematical-verification-v0.2.md), [G01](mathematical-admission-v0.2.md)의 보충. V0 후보의 통계적 의미를 명확히 한다. 학습·calibration·성능 검증을 수행한 것은 아니다. [M3 gate](m3-exit-gate.md)를 유지한다.

## 1. 먼저 추정 대상을 고정한다

평가 query를 사전 선언된 group 단위로 묶는다. group $g$의 모든 query 수 $k_g$에는 결과가 누락된 query도 포함한다. $w_i=1/k_{g(i)}$, $G$는 nonempty group 수, $\sum_i w_i=G$. 선택한 empirical measure는 group을 균등 선택하고 그 안의 query를 균등 선택하는 분포다. raw call을 균등 선택한 분포와 일반적으로 다르다. 실제 환경에서 어떤 sampling unit을 독립 group으로 볼지 사전에 정해야 한다. 단순 retry ID만으로 독립성이 증명되지 않는다.

$Y_i\in\{0,\ldots,4\}$는 실제 관측 대상 결과 클래스, $R_i=1$은 결과 라벨이 확보됨을 의미한다. $R_i=0$인 결과는 null이며 other_error/transport_error로 바꾸지 않는다. 관측 status가 근본 원인을 나타낸다고 가정하지 않는다.

$$
c_y=\sum_i w_i R_i\mathbf1[Y_i=y],\quad
m=\sum_y c_y,\quad b=G-m.
$$

$m>0$이면 $c_y/m$은 **관측된 라벨 조건부** 결과의 empirical distribution이다. 기존 positive-smoothed count는 이 분포와 prior의 convex mixture이다. 학습의 group-weighted NLL도 known label mass $m$으로 정규화한다. MCAR/MAR 또는 관측 과정에 대한 추가 가정 없이 이를 전체 결과 분포에 대한 일치 추정량으로 부르지 않는다. Support group normalization과 evaluation query group normalization은 별도이다.

## 2. T14 — 결측 결과의 부분 식별 및 sharp coordinate bounds

완전 라벨이 주어졌다면 empirical class probability는

$$
\theta_y=(c_y+d_y)/G,\quad
d_y=\sum_i w_i(1-R_i)\mathbf1[Y_i=y],\quad
d_y\ge0,\quad\sum_y d_y=b.
$$

따라서

$$
\frac{c_y}{G}\le\theta_y\le\frac{c_y+b}{G}.
$$

증명: 알려진 class weight는 고정되고 나머지 missing weight는 모두 해당 class에 배정되거나 전혀 배정되지 않을 수 있다. 각 coordinate의 두 끝점이 실제 완성으로 달성되므로 marginal interval은 sharp하다. 다만 모든 coordinate의 상한을 동시에 달성할 수 없다. 고정 유한 행의 joint feasible set은 missing row의 5개 class assignment로 얻는 **이산 집합**이다. $d\ge0,\sum d=b$의 simplex는 그 convex hull이며 randomized completion/population mixture의 identified region이다. 이 구분을 지킨다.

관측된 success 1/2, missing 1/2라는 예에서 success 전체 확률은 [1/2,1]일 수 있다. 이는 추정량의 분산 때문에 생긴 confidence interval이 아니라 관측 정보 자체의 **식별 불확실성**이다. 더 많은 관측에서도 동일한 missing mechanism이면 단일 참값을 보장할 수 없다.

## 3. T15 — 기권 위험, scoring rule과 누락된 평가 결과

$query$ 실행 전에 고정된 model 및 gate로 $\hat y_i=\arg\max p_i$, $a_i\in\{0,1\}$ (accept)를 계산한다. tie-break는 고정 class order. gate는 query readiness, 사전 계산된 support mass/missingness gate, threshold로 결정하고 query outcome을 사용하지 않는다. witness의 ready는 threshold 외 모든 fixed pre-outcome gate를 통과했다는 입력 boolean이다. 실제 Ledger/model gate 산출과는 아직 연결하지 않았다.

$$
A=\sum_i w_i a_i,\quad
E=\sum_i w_i a_i R_i\mathbf1[\hat y_i\ne Y_i],\quad
M=\sum_i w_i a_i(1-R_i).
$$

coverage $=A/G$. $A>0$인 경우 전체 accepted selective risk의 sharp bounds는

$$
\frac E A \le r_{\rm emp}\le\frac{E+M}A.
$$

각 missing accepted label에 대해 predicted class 또는 다른 class를 선택하면 끝점이 달성된다(클래스 수≥2). 관측된 accepted label만의 risk $E/(A-M)$와 구분한다. $A=0$이면 전체 selective risk undefined, $A-M=0$이면 observed-only risk undefined이다. 0 coverage를 0 risk로 표기하지 않는다.

full NLL과 multiclass Brier는 기권 여부와 무관하게 전체 query 분포에서 평가한다. $\ell_i(y)$가 해당 score일 때

$$
L_{\min}=\frac1G\sum_iw_i[R_i\ell_i(Y_i)+(1-R_i)\min_y\ell_i(y)],
$$

$$
L_{\max}=\frac1G\sum_iw_i[R_i\ell_i(Y_i)+(1-R_i)\max_y\ell_i(y)].
$$

각 unknown target의 점수를 독립적으로 최소/최대로 만드는 class를 택하면 각각의 score interval은 sharp하다(다른 metric과 동시에 최적이라는 뜻은 아님). observed-only score는 $\sum_iw_iR_i\ell_i(Y_i)/m$이며 $m=0$이면 undefined이다. NLL은 $p_i(y)\ge10^{-4}$에서 $[0,\log 10^4]$, unnormalized multiclass Brier는 $[0,2]$. 완전 라벨 population에서 log score와 Brier의 기대값은 true distribution에서 최소화되지만, 제한된 모델/floor/regularizer와 MNAR에 대해서 실제 calibration을 보장하지 않는다. ECE는 observed-only bin statistic과 full label risk를 구별하며 이번 witness는 ECE bound를 구현하지 않는다.

## 4. T16 — independent group ratio의 동시 risk upper bound

기존 T10의 one-query-per-group/full-label 조건을 다른 관측 수와 missing label을 가진 독립 group의 ratio estimand로 확장한다. 모델, training artifact, 전체 nonthreshold gates, 후보 threshold grid $(\tau_1,\ldots,\tau_M)$가 validation 전에 고정됐다고 가정한다. validation group은 그 고정 training state에 조건화해 IID이며, 하나의 group 내 row dependence는 허용한다. 다른 group의 결과를 서로 support에 넣거나 평가 순서에 따라 모델을 갱신하면 이 가정이 깨진다. group cluster의 수 G가 독립 단위 수다.

한 group에 대해

$$
A_g(\tau)=k_g^{-1}\sum_{i\in g} a_i(\tau),\quad
X_g^+(\tau)=k_g^{-1}\sum_{i\in g}a_i(\tau)
[R_i\mathbf1(\hat y_i\ne Y_i)+(1-R_i)].
$$

둘 다 [0,1]에 속한다. 실제 accepted error numerator $X_g$는 $X_g^+$ 이하. 모집단 선택적 위험을 $r_\tau=\mathbb E X_g/\mathbb E A_g$ (양의 coverage일 때)로 정의한다. group별 risk의 단순 평균과 일반적으로 다르다.

Hoeffding의 one-sided inequality 및 $2M$개 사건 union bound로 확률 $1-\alpha$ 이상에서 모든 고정 grid 후보에 대해

$$
\mathbb E A_g\ge\bar A_g-h,\qquad
\mathbb E X_g\le\mathbb E X_g^+\le\bar X_g^++h,\quad
h=\sqrt{\frac{\log(2M/\alpha)}{2G}}.
$$

$\bar A_g-h>0$일 때

$$
U_\tau=\min\left(1,\frac{\min(1,\bar X_g^++h)}{\bar A_g-h}\right)
$$

가 simultaneous upper confidence bound이다. 분모가 양수가 아니면 인증 불가(null); risk=0이라고 가정하지 않는다. missing label을 최악의 오류로 처리하는 numerator는 missingness가 MNAR여도 점별로 valid하다. 그러나 independence, fixed-grid 및 동일 population 가정은 여전히 필요하다. 부분 식별 구간은 유한 관측에서 모르는 결과의 범위, 이 confidence bound는 group sampling 불확실성까지 포함한다. 둘을 혼동하지 않는다.

허용 risk target, 최소 accepted group 수, threshold grid와 $\alpha$는 실제 validation/holdout을 보기 전에 freeze한다. 조건을 만족하는 후보 중 empirical coverage 최대, 그다음 risk upper 최소, 그다음 threshold 최대를 택한다. 후보가 없으면 reject-all. 비양의 population coverage나 target shift에서 무조건 risk certificate를 주장하지 않는다. 이 방법은 conservative하며 작은 sample에서는 zero observed error여도 certify되지 않을 수 있다. 다른 model/hyperparameter를 동일 validation에서 선택한다면 그 전체 사전 등록 family에 대한 multiple-testing 계약 또는 독립 calibration split이 필요하다.

## 5. 검증 및 범위

[math-uncertainty-v0.2.mjs](../research/reference/math-uncertainty-v0.2.mjs)와 [결과](../research/results/math-uncertainty-v0.2.json).

- 10/10 test groups 통과(V8). 세 missing outcome의 모든 5^3=125 label completion에서 class/risk/NLL/Brier의 sharp endpoints 대조.
- 80개 유한 multinomial 설정에서 one-row-group 고정 selector의 count distribution을 완전 열거하여 bound 위반 확률을 검사. float64 확률 계산이며 정리의 전 범위 proof가 아니다. 다중 row group ratio는 별도 fixture로 확인했다.
- observed-only risk 0인 2-group 예시에서 full risk는 [0,0.5]. 2-group validation의 zero error만으로 10% risk target을 인증하지 않는다.
- confidence 수치 검증은 ordinary binary64 witness이다. 임계값에 거의 접하는 production 판정에서 directed rounding/interval arithmetic으로 confidence upper를 보수적으로 계산하는 별도 검증은 남아 있다.

현재 frozen model, 실제 independent sampling cluster, 평가 데이터 provenance, full preregistered grid, ECE/calibration 및 policy/goal 변경의 실제 결과는 검증하지 않았다. 기존 functional-transfer의 empirical threshold selector를 그대로 보존하고 새 보충 계약은 별도 reference로 구분한다. 최종 risk 목표/샘플 수를 이번 fixture에서 선택한 것이 아니다. G06의 수학적 정의와 반례를 확보했으나 G01/G04/G05의 최종 budget/split 계약 및 model gate 통합, 최종 수학 감사 전이다.

## 6. 선행성

Manski, 2005, [Partial identification with missing data: concepts and findings](https://doi.org/10.1016/j.ijar.2004.10.006) 공식 초록: 결측에 대한 식별 가정이 부족할 때 가능한 분포의 영역을 정의하는 접근. Hoeffding, 1963, [Probability Inequalities for Sums of Bounded Random Variables](https://doi.org/10.1080/01621459.1963.10500830) 공식 초록: 독립 bounded 변수의 합에 대한 확률 경계. 위 T14–T16은 해당 표준 개념 및 elementary inequalities를 RTM의 group-weighted estimand에 적용한 수학 계약이며 신규 통계 정리라고 주장하지 않는다. 이번 접근 범위는 공식 초록이며 전체 방법·원문 재현이 아니다.


## 독립 Node CI 후속 확인

[GitHub Actions run 46116589445](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445), 검증 대상 commit `76a2671719df9833f8ea902bf168528b72932b9d`, job `140891693244`: completed/success. 기존 8개 및 신규 Group estimands and uncertainty bounds, Exact dyadic aggregation and numerical replay를 포함한 전체 10개 검증 step이 success임을 job metadata로 확인했다. [CI 기록](../research/results/math-uncertainty-numerical-v0.2-ci.json). 최초 V8 결과 JSON은 보존한다. 학습·실제 calibration/효용·전체 수치 정합성·M3 완료의 증거는 아니다.
