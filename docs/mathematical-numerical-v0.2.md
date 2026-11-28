# RTM v0.2 장기 정정과 유한정밀도 집계 — G03

2026-11-28. [수학 v0.2](mathematical-design-v0.2.md) §4, 8–9, [T1–T4](mathematical-verification-v0.2.md), [최적화](mathematical-optimization-v0.2.md), [G01/G05](mathematical-admission-v0.2.md)의 보충. 실수 수식의 group delta equality와 실제 binary64 반복 갱신의 수치 계약을 구분한다. 현재 M3이며 neural 학습 또는 M4 효용 실험은 아니다.

## 1. 실제 부동소수점 반례

두 그룹의 해당 기여량이 $1$과 $2^{-54}$라 하자. IEEE binary64 round-to-nearest-even에서

$$
\operatorname{fl}(1+2^{-54})=1,\qquad
\operatorname{fl}(\operatorname{fl}(1+2^{-54})-1)=0.
$$

하지만 처음부터 해당 작은 그룹만 합산한 상태는 $2^{-54}$이다. 따라서 매번 반올림된 총합을 재사용하는 delta update는 장기간의 replay equality를 보장하지 않는다. 단지 결과를 absolute tolerance 안에 넣는 것만으로는 작은 실제 기여량의 유실 여부를 항상 구분할 수 없다. 이는 기존 reference의 실제 데이터에서 관측된 실패율이 아니라 constructed counterexample이다.

## 2. T17 — 정확한 dyadic accumulator의 불변조건

모든 유한 binary64 값 $x$는 $x=J(x)2^{-1074}$인 정수 $J(x)$를 가진다. sign bit $s$, biased exponent $e$, fraction bit integer $f$에 대해

$$
J(x)=(-1)^s
\begin{cases}
f,&e=0,\\
(2^{52}+f)2^{e-1},&1\le e\le2046.
\end{cases}
$$

$\pm0$는 integer 0 및 canonical +0으로 취급한다. NaN/Infinity는 거부한다.

고정 query/encoder/feature/admission에서 이미 계산된 binary64 ungrouped coefficients $a_{ri}\ge0$ 및 value coordinate $u_{ij}\in[-1,1]$를 입력으로 받는다. E slot의 coefficient는 affinity이고 R slot은 pair kernel assignment이다. 각 group의 pre-rounded summands를 다음 순서로 고정한다.

$$
\widehat w_{ri}=\operatorname{fl}(a_{ri}/k_g),\quad
\widehat v_{rij}=\operatorname{fl}(\widehat w_{ri}u_{ij}).
$$

이 순서는 기존 vector-forward가 사용하는 fl(1/k_g) 후 곱하기와 실수로는 동치이나 float64 bitwise 동일할 필요는 없다. 별도 수치 oracle candidate이며 기존 neural forward/역전파를 교체하지 않는다.

$$
Z_{rg}=\sum_{i\in G_g} (J(\widehat v_{ri1}),\dots,J(\widehat v_{rid}),J(\widehat w_{ri})),
\qquad Z_r=\sum_g Z_{rg}.
$$

변경 그룹의 전후 정수 벡터 차분을 사용한다.

$$
Z'_r=Z_r+\sum_{g\in\mathcal D}(Z'_{rg}-Z_{rg}).
$$

**증명:** 정확한 정수 addition/subtraction은 associative/commutative이고 unchanged group은 항이 동일하다. 따라서 T2의 group decomposition을 적용하면 $Z'_r=\sum_g Z'_{rg}$이다. 모든 accepted transition에서 동일한 rounded terms와 같은 group membership을 사용하면 전체 replay의 정수 상태와 일치하며 과거 업데이트 횟수와 무관하다. 유한 summand에서 $|\widehat v|\le\widehat w$ (monotone rounding, bounded $u$), 따라서 정확한 aggregate에서 $|\sum \widehat v|\le\sum \widehat w$ 및 mass≥0이다.

readout에 넘길 때에만 exact integer를 binary64로 한 번 round-to-nearest-even한다. 정수의 상위 53비트를 남기고 나머지 bit를 half와 비교해 ties-to-even으로 처리한다. 최종 rounded 값도 같은 정수 상태이면 bitwise 같은 값이다. positive/negative cancellation, subnormal 및 near-zero mass에 대해 intermediate rounded total subtraction을 하지 않는다.

query, policy, model/encoder, feature vocabulary, scope, validity/group rule 변경의 영향을 다 계산할 수 없으면 dependency version을 바꾸고 full rebuild한다. group membership 변화는 해당 그룹의 **모든** denominator 및 summand를 다시 계산한다. 참조는 full view를 받아 row content fingerprint로 변경 그룹을 판정한다. dependency key의 진위를 자동 인증하지 않으며 호출자가 올바르게 모든 coefficient와 value를 재계산했음을 전제한다. 실제 source cache 및 neural state의 causal-time contract와 연결하는 작업은 남아 있다.

## 3. T18 — aggregation 단계의 절대오차 및 저장량 상한

binary64 unit roundoff $\mu=2^{-53}$, 최소 양의 subnormal $\delta=2^{-1074}$. correctly-rounded basic operation, finite inputs, overflow 없음, round-nearest-even 가정에서

$$
|\operatorname{fl}(x)-x|\le \mu|x|+\delta/2.
$$

이 식은 normal에서의 상대오차와 subnormal의 absolute error를 함께 보수적으로 표현한다. $\gamma_k=k\mu/(1-k\mu)$라 한다.

$a=a_{ri}\ge0$, $|v|=|u_{ij}|\le1$, $k=k_g\ge1$, $t=av/k$. 앞의 division과 multiplication에서 각각 오차를 전개하면

$$
|\widehat v-t|
\le (2\mu+\mu^2)|t|+(1+\mu)|v|\delta/2+\delta/2
\le\gamma_2|t|+2\delta.
$$

정확하게 rounded terms를 더하고 마지막 한 번 round하면, $T=\sum_i t_i$에 대해

$$
|\widehat T-T|
\le\gamma_3\sum_i|t_i|+(3N+1)\delta.
$$

유도: $|\widehat T-T|\le\sum_i|\widehat v_i-t_i|+\mu|\sum_i\widehat v_i|+\delta/2$, 위 term bound와 $|\sum_i\widehat v_i|\le\sum_i|t_i|+\sum_i|\widehat v_i-t_i|$를 대입하고 $(1+\mu)\gamma_2+\mu\le\gamma_3$를 사용한다. mass coordinate도 $v=1$인 경우로 같은 bound를 적용할 수 있다. 극단적 cancellation 때문에 상대오차는 unbounded일 수 있지만 absolute bound는 유지된다.

V0 common view는 $N\le256$이고 $a\le300$을 검증용 상계로 둔다. 기존 standalone E affinity의 실수 상계 $\exp(\sqrt{32})<300$, R assignment≤1/36보다 보수적이다. 따라서 $\sum_i |t_i|\le300G\le76800$. aggregate arithmetic만의 절대오차 bound는

$$
\gamma_3\cdot76800+769\delta
\approx 2.558\times10^{-11}.
$$

이는 **이미 주어진 binary64 coefficient/value를 정확한 실수 입력으로 해석한 ideal grouped sum 대비** bound이다. encoder의 행렬곱, exp/tanh/sigmoid, softmax, parameter gradient, feature 산출 오차는 포함되지 않는다. correctly-rounded transcendental을 가정해 전체 모델에 이 수치를 적용하지 않는다. S/n readout에 대한 perturbation은 T3의 positive epsilon bound를 사용할 수 있지만 전체 nonlinear probability의 tight error를 별도로 계산해야 한다. 반올림된 ordinary summation과의 차이는 그 방법의 true error와 같지 않다.

정확 integer state의 한 coordinate는 final view에서 $|\sum \widehat v_i|, \sum \widehat w_i<2^{17}$이므로 $|Z|<2^{1091}$ (magnitude 최대 1091 bits, 부호 별도). 업데이트 중 old/new group이 섞인 임시 합은 더 클 수 있고 witness는 arbitrary-precision BigInt를 사용한다. 37개 (E+36 R) × (32+1) = 1221 coordinate. global integer state뿐 아니라 group별 contribution/fingerprint, 원본 archive, 재구성 입력을 저장한다. 따라서 fixed memory cost 또는 속도 우위가 아니다.

## 4. 검증 결과와 적용 범위

[math-numerical-v0.2.mjs](../research/reference/math-numerical-v0.2.mjs), [실제 결과](../research/results/math-numerical-v0.2.json).

- 9/9 test groups 통과(V8). binary64 bit decomposition, subnormal, signed ties, carry round-to-even, cancellation의 작은 증거 복원.
- 600 seeded transitions (add/correct/retract, group move, coefficient 및 dependency version 변화)에서 exact integer state와 독립 row-wise full replay 모두 일치. 반올림한 coordinate도 일치.
- 256-row cap의 1221차원 E/R state 3개 전체 shape 사례에서 정정/철회 및 cap 초과 거부를 검사.
- exact oracle과 ordinary full sum 사이 최대 절대 차이 9.094947017729282e-13. 테스트 중 largest integer magnitude bit length 1086. 이 차이는 empirical full-network error가 아니다.
- 별도 정상 fractional fixture는 exact integer product를 통해 두 연산의 rounding bound를 확인했다. 무한 상태에 대한 보장은 정수 항등식과 명시된 rounding 가정으로부터 나오며 유한 witness만으로 증명하지 않는다.

현재 수학 v0.2의 canonical full replay와 허용오차 reference를 유지한다. 새 BigInt 경로는 correctness oracle 후보이며 실제 vectorForward의 집계 및 backward graph를 변경하지 않았다. production cost/메모리, cache version 생성, arbitrary vocabulary, 더 낮은 dtype, 전체 forward/backward의 수치오차, source registry의 진위, 실제 group assignment 통합은 미검증이다. G03의 장기 delta/집계 오차 범위를 명시했으나 M3 종료는 아니다.

## 5. 선행성

Higham, 1993, [The Accuracy of Floating Point Summation](https://doi.org/10.1137/0914050) 및 [Accuracy and Stability, summation chapter](https://doi.org/10.1137/1.9780898718027.ch4): summation의 순서와 반올림 분석. Neal, 2015, [Fast Exact Summation Using Small and Large Superaccumulators](https://arxiv.org/abs/1505.05571) ([저자 원고](https://www.cs.toronto.edu/~radford/ftp/xsum.pdf)): 정확한 fixed-point accumulation과 최종 rounding. 이번 확인은 초록/검색에 노출된 요약 수준이며 전체 알고리즘을 재현한 것이 아니다. 정확한 dyadic summation/superaccumulator 자체 및 가산 group delta를 RTM 독립 신규성으로 주장하지 않는다.


## 독립 Node CI 후속 확인

[GitHub Actions run 46116589445](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445), 검증 대상 commit `76a2671719df9833f8ea902bf168528b72932b9d`, job `140891693244`: completed/success. 기존 8개 및 신규 Group estimands and uncertainty bounds, Exact dyadic aggregation and numerical replay를 포함한 전체 10개 검증 step이 success임을 job metadata로 확인했다. [CI 기록](../research/results/math-uncertainty-numerical-v0.2-ci.json). 최초 V8 결과 JSON은 보존한다. 학습·실제 calibration/효용·전체 수치 정합성·M3 완료의 증거는 아니다.


## 후속 실제 neural replay 연결

[실제 E/R 정확 재생 보충](mathematical-neural-replay-v0.2.md) T19에서 독립 coefficient 재생이 아닌 실제 forward의 rounded terms를 exact accumulation에 전달한다. 기존 training AD는 보존하며 inference-only oracle의 정확성을 검증한다. whole-network precision/production cache/비용의 보장으로 확대하지 않는다.
