# RTM v0.2 역미분 및 수치 최적화 계약

2026-11-28. [수학 명세 v0.2](mathematical-design-v0.2.md) §7·9 및 [수학 검증](mathematical-verification-v0.2.md) T3·T4·T6·T7의 보충 명세. [M3 종료 관문](m3-exit-gate.md)의 G04(학습 경로/최적화)와 G03(수치 경계)에 집중한다. 아키텍처·개념 v0.3을 변경하지 않는다. 실제 모델의 학습·효용 실험이나 M4 진입이 아니다.

## 1. 전체 목적 함수의 미분 대상

고정된 유한 query 집합, 그 시점까지 적격한 support, discrete group/missing mask와 feature category를 고정한다. 이산 admission/로그/평가 label은 gradient 대상이 아니다. φ는 12 parameter blocks, V_j=4 fixture의 경우 19,002개 좌표. 모든 파라미터가 항상 nonzero data gradient를 갖는다고 주장하지 않는다. 빈 메모리, 관측되지 않은 embedding row, 포화 및 우연한 상쇄는 정확히 0 또는 매우 작은 gradient를 만들 수 있다.

$$
D=\sum_{j:y_j\ne\bot}v_j,\quad
\nabla_\phi\mathcal L=\frac1D\sum_{j:y_j\ne\bot}v_j\nabla_\phi[-\log p_{\phi,y_j}]
+\frac{\lambda_2}{d_\phi}\phi,\quad D>0.
$$

$v_j$는 결측을 포함한 원래 query group 크기로 계산하며 φ와 독립이다. regularizer gradient를 빼고 데이터의 gradient가 실제 각 block까지 도달하는지 별도로 확인한다. D=0은 최적화 불가다.

## 2. 역전파 수식 및 분모 처리

$\bar z$를 스칼라 loss의 z에 대한 adjoint라 하자. Affine $y=Wx+b$의 VJP는 $\bar W=\bar y x^\top,\bar b=\bar y,\bar x=W^\top\bar y$. 동일 파라미터/변수가 여러 경로에서 사용되면 adjoint는 합산한다. embedding lookup의 역방향은 해당 row로 scatter-add하며 다른 row에 gradient를 분배하지 않는다.

### 2.1 E/R read의 공통 weighted mean

$$
m=\frac{\sum_i a_i u_i}{d},\qquad d=\epsilon+\sum_i a_i,\quad\epsilon>0,
$$

$$
\bar u_i=\frac{a_i}{d}\bar m,\qquad
\bar a_i=\frac{\bar m^\top(u_i-m)}{d}.
$$

유도: $dm=dS/d-S\,dd/d^2$, $dS=\sum_i(u_i\,da_i+a_i\,du_i), dd=\sum_i da_i$. R의 slot read에는 $a_r=n_r\exp(k_q^\top k_r^R/\sqrt{32})$를 사용하므로 $\bar n_r$에는 score와 value readout 양쪽 경로를 합한다. $z_r=[S_r/(n_r+\epsilon);\log(1+n_r)]$의 마지막 coordinate에서 추가로 $\bar z_{r,last}/(1+n_r)$가 전달된다.

### 2.2 Relation kernel

$$
d_{ri}=\|t_i-t_q\|^2/24,\qquad
a_{ri}=\frac{b_{ri}}P e^{-\gamma_r d_{ri}},\quad
\gamma_r=1+\sigma(\eta_r).
$$

$$
\bar\gamma_r\mathrel{+}=-a_{ri}d_{ri}\bar a_{ri},\quad
\bar d_{ri}=-a_{ri}\gamma_r\bar a_{ri},\quad
\bar t_i\mathrel{+}=\frac{2}{24}(t_i-t_q)\bar d_{ri},\quad
\bar t_q\mathrel{+}=-\frac{2}{24}(t_i-t_q)\bar d_{ri}.
$$

$\bar\eta_r=\bar\gamma_r\sigma'(\eta_r)$. $b_{ri}=0$이면 해당 edge contribution과 derivative 모두 0이다. group 내 $w_i=1/k_g$는 해당 고정 query의 support에서 상수; 학습 중의 φ 변경으로 group membership이나 분모가 변하지 않는다. 서로 다른 query/정정에는 새 support 및 group 분모가 필요하다. $t=[e_j;e_k;e_j\odot e_k]$의 마지막 구간에서 두 embedding에 각각 상대 embedding과의 Hadamard product로 gradient가 돌아간다.

### 2.3 Fusion 및 확률 head

$M=[m_E;m_R]$, $u=W_oM$, $\tilde h=h+gu$. 주어진 $\bar{\tilde h}$에서

$$
\bar W_o=g\,\bar{\tilde h}M^\top,\quad
\bar g=\bar{\tilde h}^{\top}u,\quad
\bar M\mathrel{+}=gW_o^\top\bar{\tilde h},\quad
\bar h\mathrel{+}=\bar{\tilde h}.
$$

$g=\delta\sigma(w_g^\top[h;M]+b_g)$의 preactivation adjoint는 $\bar g\,\delta\sigma'$이다. $\delta=0$이면 memory-exclusive data gradient는 0이다(regularization은 별도). $h$ 및 embedding의 shared path는 그대로 학습 가능하다.

일반 softmax VJP는 $s\odot(\bar s-\langle \bar s,s\rangle)$이고 $p=(1-\kappa)s+\kappa p_0$에서 $\bar s=(1-\kappa)\bar p$. frozen prior는 미분하지 않는다. 따라서 T6의 class-specific mixed NLL gradient와 일치한다. 안정화 max-shift는 softmax의 상수이동 불변성 때문에 adjoint에서 별도 max 미분이 필요 없다.

## 3. 전체 좌표 검증과 독립성

두 실행 경로를 별도로 구축했다.

1. [vector VJP](../research/reference/math-backward-v0.2.mjs): 위 수식에서 vector-level affine, slice, concat, dot, weighted scale, division, activation, softmax VJP와 전체 E/R forward graph를 별도로 구현했다.
2. [scalar reverse tape](../research/reference/math-scalar-reverse-v0.2.mjs): 이전 커밋의 full-shape forward graph를 유지하고 scalar primitive/layout/AD만 reverse tape로 교체했다. 한 labeled query의 reverse 후 group weighting 및 regularization을 합산한다.
3. 역사적 [forward dual witness](../research/reference/math-full-shape-v0.2.mjs)의 방향 미분과 central finite differences를 추가 비교한다. 역사적 파일을 수정하지 않았다.

서로 다른 미분 구현을 대조하지만 수학적 아키텍처와 고정 fixture를 공유한다. 두 구현의 공통 명세 오류, 모든 가능한 입력, 실제 데이터 생성/누수의 완전성을 검증하는 형식 증명 도구는 아니다.

| 실제 검사 | 결과 |
| --- | ---: |
| full parameter count | 19,002 |
| regular/grouped+missing, empty/OOV, box-boundary의 3 fixture 전체 좌표 대조 | 57,006 |
| reverse-mode gradient 최대 절대 차이 | 5.551115123125783e-17 |
| objective 최대 절대 차이 (scalar/vector/dual) | 0 (해당 계산) |
| finite-difference 선택 좌표 | 24, 12 blocks 각각 2개 |
| finite-difference 최대 절대 차이 | 2.3221921525955208e-11 |
| 독립 forward-dual/finite-difference 방향 검사 | 13 |
| 방향 비교 최대 절대 차이 | 3.796345529605283e-11 |
| data gradient nonzero인 blocks | 12/12 (nondegenerate fixture, L2 제거) |
| test groups | 14/14 통과 (V8 실행) |

[data gradient](../research/results/math-backward-v0.2.json)의 scale block 최대 절대 data derivative는 약 9.07e-9이다. 이는 초기 조건에서 관계 scale 신호가 작을 수 있음을 보여주는 fixture 관측이며 학습 실패나 성공의 결론은 아니다. 빈 메모리에서 8 memory-exclusive blocks의 data derivative 0을 검사했다. 전체 parameter coordinate를 각각 finite-difference로 검사한 것은 아니다.

## 4. 포화 구간의 실제 수치 결함과 보완

기존 scalar dual에서 sigmoid를 exp/division 조합으로 미분하면 $z=-645$의 경우 분모 $(1+\exp(645))^2$가 float64 overflow에 이른다. 수학적으로 양의 derivative가 잘못 0 또는 NaN으로 손실될 수 있다. 양의 큰 z에서 $\sigma(z)(1-\sigma(z))$도 forward 값이 1로 반올림되면 derivative가 조기에 0이 된다. tanh의 $1-\tanh^2 z$ 역시 같은 문제다.

v0.2의 실수 연산 정의는 바꾸지 않고 새 수치 witness는 다음 실수 도함수의 안정적인 표현을 사용한다.

$$
e_\sigma=\exp(-|z|),\qquad
\sigma'(z)=\frac{e_\sigma}{(1+e_\sigma)^2},
\qquad
\tanh'(z)=\frac{\exp(\log4-2|z|)}{(1+\exp(-2|z|))^2}.
$$

이는 실수 도함수를 float64로 근사하는 규칙이지 반올림된 이산 float 연산의 도함수를 뜻하지 않는다. sigmoid는 $z=\pm645$에서도 약 $7.5868093788\times10^{-281}$의 양의 derivative를 복원했다. tanh는 $z=\pm350$에서 약 $3.9438706175\times10^{-304}$를 복원한다. $z=\pm400$에서의 tanh derivative는 float64 표현 범위 아래이므로 0으로 underflow한다. 작은 gradient를 모두 보존하거나 chain 전체 underflow가 없다는 보장은 없다.

**상계:** standalone에서 $|h_j|,|M_j|\le1$이고 $|w_g|,|b_g|\le5$이므로 gate preactivation의 절댓값은 $5(128+1)=645$ 이하. query-key attention score는 $\sqrt{32}$ 이하, pair 거리 $d_{ri}\in[0,4]$, $\gamma_r\in(1,2)$이므로 유효 kernel exp 입력은 [-8,0]. $|\tilde h_j|\le1+5\cdot64=321$, logit 절댓값은 $5\cdot64\cdot321+5+|\log .01|$ 이하이다. softmax max-shift는 positive exponent overflow를 피하고 prior mixture는 probability floor를 준다. 이것은 각 real-valued intermediate의 명시 상계이며 모든 forward/reverse round-off의 tight error bound가 아니다.

유한 256-row cap에서, 정확하게 주어진 항의 순차 합산만 고려하고 표준 float rounding model/overflow 및 underflow 없음 가정 시 $\gamma_{N-1}=(N-1)u/(1-(N-1)u)$의 절대 오차 상계 $\gamma_{N-1}\sum_i|a_i|$를 적용할 수 있다. 가중치·exp·tanh 자체의 근사 오차, group division, cancellation, 여러 갱신의 누적 오차까지 보장하는 것은 아니다. 이전 full-replay oracle과 tolerance 계약을 유지한다. 생산 cache, mixed precision, FP16/quantization의 최악 경계는 미해결이다.

## 5. Projected gradient/backtracking 계약 및 종료 상태

$C_\phi=[-5,5]^{d_\phi}$, $x^+(\eta)=\Pi_{C_\phi}(x-\eta\nabla L(x))$. projected gradient mapping은

$$
G_\eta(x)=\frac{x-x^+(\eta)}{\eta}.
$$

$G_\eta(x)=0$ iff $-\nabla L(x)\in N_C(x)$ (first-order stationarity). box의 내부 coordinate gradient=0, lower-bound coordinate gradient≥0, upper-bound coordinate gradient≤0과 같다. 전역 최소나 좋은 모델이라는 의미는 아니다.

T7의 smoothness/Lipschitz 조건에서

$$
L(x^+)\le L(x)-\frac{\eta}{2}\|G_\eta(x)\|_2^2\quad
(0<\eta\le1/L_{\nabla}).
$$

1부터 1/2씩 내리는 **exact arithmetic** 무한 backtracking에서 stationarity가 아니면 충분히 작은 수락 step이 존재한다. finite positive $L_\nabla$에 대해 $\eta_k\ge\eta_{\min}=\min(1,1/(2L_\nabla))$인 수락 step을 갖는다는 이론적 조건과 $L_*=\min_C L$에서 K개의 수락 step에 대해 telescoping하면

$$
\min_{0\le k<K}\|G_{\eta_k}(x_k)\|_2^2
\le\frac{2(L(x_0)-L_*)}{K\eta_{\min}}.
$$

이는 exact arithmetic·동일 deterministic objective·충분한 backtracking·positive step lower bound에서의 **조건부 first-order bound**이다. 실수 계산에서는 좋은 stationary point나 global optimum을 보장하지 않는다. 실제 finite cap/round-off 때문에 수락 가능한 step이 사라질 수도 있다. 해당 bound를 stochastic learning, 데이터 변경, Adam 또는 본 테스트의 1-step 결과에 소급 적용하지 않는다.

### 5.1 현재 수치 reference 정책

기존 명세의 빈 optimizer 설정을 이번 검증 후보에 대해 고정한다. 실험 결과로 튜닝한 값은 아니며 사용자 최종 동결 승인도 아니다.

| 항목 | 값 |
| --- | --- |
| box | [-5,5] |
| 시작 step | 1 |
| 축소율 | 1/2 |
| 최대 halving | 40 (0..40, 41 candidate evaluations) |
| 수치 정체 검출 | unit-step mapping infinity norm ≤ 1e-7 |
| 최대 수락 iteration budget | 128 |
| data evaluator | 고정 finite support/query objective, 재호출 시 같은 함수. support cache 재인코딩 |

finite reference는 Armijo 식과 별도로 computed decrease가 $8u_{\mathrm{eps}}\max(1,|L(x)|,|L(x^+)|)$를 초과하는지 검사한다($u_{\mathrm{eps}}=2^{-52}$, machine epsilon). 이 margin은 수치 정체의 방어적 휴리스틱이지 interval arithmetic으로 true real loss 감소를 증명하는 certificate가 아니다.

상태를 명시적으로 구분한다.

- accepted: 해당 부동소수점 objective와 sufficient-decrease 비교를 만족한 새 feasible 상태.
- stationary_tolerance: unit-step residual이 지정 tolerance 이하; 정확한 KKT나 convergence의 증명 아님.
- no_certified_step: cap, 0으로 반올림된 step, 충분한 감소 확인 불가; 기존 상태 유지, 수렴 주장 금지.
- invalid_objective: 비유한 current loss/gradient; 기존 상태 유지. 잘못된 입력 shape/domain은 별도 오류로 거부한다.
- budget_exhausted: 최대 iteration 종료; 수렴 여부와 무관. 0 iteration도 domain 검증을 생략하지 않는다.

이 계약은 순수 evaluator를 전제로 한다. replay/source state를 mutate하는 callback, 비결정적 objective, 다른 학습 데이터로 재호출하는 구현은 계약 위반이다.

### 5.2 실제 optimizer fixture

1차원 quadratic에서 backtracking이 필요함을 확인했고 box 경계 optimum과 clipping, 실패 및 zero budget를 검증했다. 전체 19,002 parameter fixture에 **단 한 번** projected step을 수행한 값은 다음과 같다.

| 항목 | 실제 계산 |
| --- | ---: |
| 이전 objective | 1.7862852796458955 |
| 수락 step size | 0.5 |
| 새 objective | 1.4907480315850987 |
| observed decrease | 0.29553724806079673 |
| required decrease | 0.2254895832332484 |

이 값은 수식 및 optimizer 수락 계약의 검증이다. 모델 학습 run, 성능 benchmark, 학습 안정성/일반화의 실증이 아니다. seed 기반 initialization 및 전체 학습 프로토콜은 M3의 matched budget/data 계약을 동결할 때 다시 감사한다.

## 6. 남은 수학 종료 관문

G04의 역전파·projection·backtracking 구현 및 제한적 검증은 확보했다. 독립 Node CI를 확인하고도 M3 전체를 닫지 않는다. G01의 broadened admission/feature provenance와 authoritative replay 연동, G03의 전체 유한정밀도/정정 및 캐시 경계, G05의 강한 generic comparator 및 matched active parameter/compute budget, G06의 uncertainty estimand, G07의 장기 요구 범위, G08의 선행연구 및 의존 계약, G09의 최종 수학 감사와 동결이 남아 있다. [M3 종료 관문](m3-exit-gate.md)을 따른다.

결과 파일: [math-backward-v0.2.json](../research/results/math-backward-v0.2.json). V8 직접 실행 기록을 보존한다. 독립 [Node 22 CI run 46115277882](https://github.com/JDeun/relational-tool-memory/actions/runs/46115277882), commit `f17a8e38c0edf068016453fea4be5896905ce5be`, job `140887591470`에서 기존 6개 검증 step과 신규 Full-coordinate reverse AD and projected optimization step이 모두 success임을 job metadata로 확인했다. [CI 확인 기록](../research/results/math-backward-v0.2-ci.json). 이는 동일 witness의 별도 실행 성공이며 수학적 완결·학습·효용 증거가 아니다.
