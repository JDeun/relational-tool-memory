# RTM 수학적 검증 v0.2 — 정리·가정·반례·실행 증거

2026-11-28. [수학 명세 v0.2](mathematical-design-v0.2.md)에 대한 독립된 수학적 논증 및 검사. 아래 증명은 명시한 가정에서만 성립한다. 유한 계산 검사가 정리의 모든 경우를 증명하거나 학습 효과를 보장한다고 주장하지 않는다. 선행 연구의 정리를 그대로 신규성으로 주장하지 않는다.

## T1. 가중 group mass 및 bounded relation state

**가정.** 고정 admissible $A$, group weight $1/k_g$, bounded $u_i\in[-1,1]^d$, $0\le a_{ri}\le1/P$.

**정리.** $n_r\ge0$, $\|S_r\|_\infty\le n_r$, $\sum_r n_r\le G$ ($G$는 nonempty group 수).

**증명.** $n_r$는 비음수 가중치의 합. 각 coordinate에서 삼각부등식으로 $|\sum_i w_i a_{ri}u_{ij}|\le\sum_i w_i a_{ri}=n_r$. 또한

$$
\sum_r n_r=\sum_g\frac1{k_g}\sum_{i\in G_g}\sum_r a_{ri}
\le\sum_{g:k_g>0}1=G.
$$

기존 동일 group의 모든 관측을 동일 횟수 복제하면 분자와 분모가 동일 비율로 증가해 각 contribution은 그대로다. group 내 값/할당이 전부 같다면 임의 동질적 retry 추가도 불변이다. 혼합 group에 한 유형의 retry만 추가하면 일반적으로 평균이 바뀐다. 예: {0,1}의 평균 1/2, {0,1,1}의 평균 2/3. 모든 복제에 불변이라는 주장은 거짓이다. group 구분 자체가 독립성의 통계적 증명은 아니다.

## T2. 제외·정정·추가와 정확한 group delta

**가정.** fixed query, encoder/assignment, group rule 및 동일 scope policy; 실제로 변경된 contribution을 모두 식별한다. 정렬/원본 revision은 immutable.

**정리.** $T(A')=T(A)+\sum_{g\in\mathcal D}(F_g(A')-F_g(A))$는 exact real/rational arithmetic에서 full recompute와 일치한다.

**증명.** $T(A')-T(A)=\sum_g(F_g(A')-F_g(A))$. unchanged group은 항이 0이므로 $\mathcal D$ 밖은 상쇄된다. E read의 (numerator, denominator without epsilon)도 같은 group 분해를 가지므로 동일 항등식이 성립한다. 모든 derived state가 새 $A'$에서 계산되면 같은 deterministic readout/probability도 일치한다.

**반례.** group {0,1}의 $S=1/2,n=1$. 값 0의 기존 가중치 $1/2$만 철회하면 $(1/2,1/2)$이지만 실제 {1}의 상태는 $(1,1)$. group 분모가 바뀌므로 observation-only subtraction은 틀리다. query/parameter/rules 변경에 따라 모든 기여가 바뀔 수 있다. stale state가 있거나 group 변경을 놓치면 정리의 가정이 깨진다.

full replay 동등성은 정정으로 prediction이 개선된다는 정리가 아니다. 새로운 참된 관측도 우연/분포 변화 때문에 현재 sample의 score를 악화시킬 수 있다. 실제 적응 효용과 부수 손상은 별도 반증 대상이다.

## T3. 분모 특이점 및 안정성

v0.1의 $S/n$ (n>0)과 n=0의 0 vector는 연속이 아니다. $S=n$, $n\downarrow0$이면 1; $S=-n$이면 -1; n=0에서는 0.

v0.2는 $\epsilon>0$에 대해 $\bar S=S/(n+\epsilon)$을 사용한다. $\|S\|_\infty\le Bn$, $\|S'\|_\infty\le Bn'$이면

$$
\left\|\frac S{n+\epsilon}-\frac{S'}{n'+\epsilon}\right\|_\infty
\le\frac{\|S-S'\|_\infty+B|n-n'|}{\epsilon}.
$$

**증명.** 첫 항을 $(S-S')/(n+\epsilon)$와 $S'(n'-n)/((n+\epsilon)(n'+\epsilon))$로 나누어 삼각부등식과 $Bn'/(n'+\epsilon)\le B$를 적용한다. 또한 $\log(1+n)$은 $n\ge0$에서 1-Lipschitz. $\bar S$는 n=0에서 정확히 0이고 미분의 분모는 $\epsilon$보다 작지 않다.

E와 R의 final read는 같은 positive denominator 형태를 가지므로 convex weighted sum + zero mass로 해석되어 $\|m_E\|_\infty,\|m_R\|_\infty\le1$. R에서 $n_r=0$이면 $\alpha_r=0$이므로 slot bias가 누출되지 않는다. $n_r$는 단순 mass이므로 epsilon 선택은 smoothing bias를 도입한다. 이 선택이 실제 예측을 개선한다는 주장은 검증 전이다.

## T4. Fusion의 조건부 항등성과 perturbation 상한

$g=\delta\sigma(\cdot)$, $\delta=0$이면 $\tilde h=h$ exactly in the stated algebra. $\delta=1$인 경우도 $0<g<1$ 및 $|m_{E,j}|,|m_{R,j}|\le1$로

$$
\|\tilde h-h\|_2
\le\|W_o\|_{2\to2}\|[m_E;m_R]\|_2
\le 8\|W_o\|_{2\to2}.
$$

이는 해당 레이어의 perturbation bound이며 downstream frozen LLM의 logits/능력 보장 아님. 후속 함수가 $L$-Lipschitz라는 별도 증명/가정이 있을 때만 해당 출력 차이를 $8L\|W_o\|$로 제한할 수 있다. 실제 transformer의 전체 Lipschitz/retention을 이번에 증명하지 않았다.

모든 memory가 꺼진 경로에서 exact identity는 확인했다. 학습이 gate를 적절히 제어한다는 보장은 없다. $W_o=0$이면 초기에 gate/encoder 경로의 loss gradient가 0일 수 있고, gate 자체를 hard-zero하면 그 경로 학습이 막힐 수 있다. 후보는 small nonzero initialization을 사용하되 local stationarity/optimization 실패 가능성을 숨기지 않는다.

## T5. 통계 대조군의 확률 정규화, prior 갱신 및 영향 경계

$p=(\lambda p_0+c)/(\lambda+m)$, $m=\sum_y c_y$, $\lambda>0$, $p_0$ strictly positive simplex, $c\ge0$.

**정리.** $\sum_y p_y=1$, $p_y>0$. 독립 group contribution $d\ge0$을 추가하고 $w=\sum d$라 하면 ($w>0$)

$$
p'=\frac{\lambda+m}{\lambda+m+w}p+
\frac w{\lambda+m+w}\frac dw,\qquad
TV(p,p')\le\frac w{\lambda+m+w}.
$$

**증명.** 정규화와 positivity는 분모/분자 합이 같다. 추가식은 convex mixture의 대수적 재배열이고 simplex 간 TV≤1이다. 삭제는 전후 역할을 바꿔 같은 bound를 얻는다. 동적 group 보정은 $d\ge0$인 독립 추가로 볼 수 없으므로 변경된 그룹 전체의 difference를 사용해야 한다.

일반적인 nonnegative count $c,c'$에 대해

$$
p'-p=\frac{(c'-c)-p(m'-m)}{\lambda+m'},\quad
TV(p,p')\le
\min\!\left(1,\frac{\|c'-c\|_1}{\lambda+\min(m,m')}\right).
$$

$|m'-m|\le\|c'-c\|_1$, $\|p\|_1=1$ 및 삼각부등식으로 성립한다. bound는 count sensitivity이지 진실성/일반화 보장 아니다.

## T6. Neural simplex, log score 및 미분

$f_y=\ell_y$, $s=\operatorname{softmax}(f)$, $p=(1-\kappa)s+\kappa p_0$.

$p_0$ simplex이고 $\kappa=0.01$, $p_{0,y}\ge0.01$이므로 $p$ simplex이며 $p_y\ge10^{-4}$. 따라서 $0\le-\log p_y\le B=\log 10^4$.

일반 softmax Jacobian:

$$
\frac{\partial s_y}{\partial f_j}
=s_y(\mathbf1[y=j]-s_j).
$$

혼합 outcome loss $\ell=-\log p_y$의 gradient는

$$
\frac{\partial\ell}{\partial f_j}
=\frac{(1-\kappa)s_y}{p_y}(s_j-\mathbf1[j=y]).
$$

chain rule로 성립한다. 이 scale factor는 [0,1]에 속하며 기존 un-mixed cross-entropy의 $s-e_y$와 구분한다. softmax NLL(혼합 전)의 Hessian $\operatorname{diag}(s)-ss^\top$은 categorical variance라 PSD이다. 혼합 후 및 전체 nonlinear memory objective의 global convexity는 여기에서 따라오지 않는다.

true observed-label conditional distribution $\eta$에 대해

$$
\mathbb E_{Y\sim\eta}[-\log p(Y)]
=H(\eta)+D_{KL}(\eta\|p).
$$

KL≥0이므로 unrestricted simplex에서 log score는 $\eta$를 목표로 한다. probability floor와 parameter family에서 $\eta$가 representable하지 않으면 constrained optimum이며 exact recovery 보장 없음. regularization 또한 최적점에 영향을 준다. group/missing weights로 정의된 sampling law에 대한 conditional 분포이며 전체 raw-call marginal과 동일할 필요가 없다.

## T7. 학습 문제의 존재와 제한된 descent 보장

고정 유한 dataset, label mass D>0, data-dependent mask와 $A_q$는 parameter와 독립; finite parameter box, epsilon>0, positive probability floor 가정. 각 연산은 tanh, exp, affine, division by positive denominator, log positive, softmax의 합성이다. 따라서 objective는 box에서 연속이고 주변에서 smooth; compactness에 의해 전역 최솟값은 존재한다. 이것은 찾을 수 있다는 보장이 아니다.

finite dimensions에서 compact box 위 Hessian이 연속이면 bounded, 따라서 어떤 유한 $L$에 대해 gradient Lipschitz. $u=\Pi_C(x-\eta\nabla f(x))$, $C$ convex box. projection optimality에 $z=x$를 대입하면

$$
\nabla f(x)^\top(u-x)\le-\|u-x\|^2/\eta.
$$

descent lemma로

$$
f(u)\le f(x)-(1/\eta-L/2)\|u-x\|^2.
$$

$0<\eta\le1/L$이면 명세의 backtracking 수락 조건을 만족한다. 그러므로 exact deterministic arithmetic 및 위 가정에서 충분히 작은 step은 존재한다. 유한 iteration의 성능, stationary point의 quality, global minimum 도달, stochastic optimizer 수렴을 보장하지 않는다. 실제 finite precision line-search/iteration cap은 numerical implementation audit에 남긴다.

## T8. 표현력의 반례와 관계 구조의 가설

**XOR.** scalar additive score $f(a,b)=c+u(a)+v(b)$는 $f_{00}+f_{11}=f_{01}+f_{10}$. XOR에서 00,11 score<0, 01,10 score>0을 요구하면 양변 부호가 반대여서 모순. pair product를 허용하면 $a+b-2ab-1/2$로 완벽 분리 가능.

이는 pair interaction을 허용하는 것이 일부 additive **linear score**의 한계를 극복할 수 있음을 보이는 증거다. pair signature의 product는 상호작용 feature를 포함하지만 전체 RTM readout이 자동으로 XOR/새 조합을 일반화한다는 증명은 아니다. 단순 교차 빈도 및 일반 nonlinear head도 XOR를 해결할 수 있어 반드시 대조군이다.

**압축 반례.** 같은 mass에서 latent values {-1,1}과 {0,0}은 평균 0이지만 분산이 다르다. 이 coordinate의 (S,n)만으로 두 상태의 분산을 식별할 수 없다. 세 binary variable의 even-parity와 odd-parity 균일 분포는 모든 1·2차 marginal이 동일하지만 전체 joint가 다르다. pairwise marginals만 보존하는 통계는 이를 구분하지 못한다. RTM의 E path와 전 feature latent value가 추가 정보를 보유할 수 있으므로 이 반례를 전체 nonlinear RTM의 표현 불가능 정리로 과장하지 않는다.

따라서 실제 모델의 relation inductive bias가 generic pooling/interaction count보다 sample-efficient한지는 열린 연구 가설이다. fixed slots와 parameter revision은 새 구조 발견이 아니다.

## T9. 기능 전이 및 식별 가능성: 가능한 조건과 불가능한 경우

source와 target의 공개 query/history가 동일한데 두 세계의 target class가 각각 y1,y2이고 prior worlds가 1/2이면 deterministic argmax의 평균 정확도≤1/2. distribution p의 NLL은

$$
-\tfrac12\log p_{y_1}-\tfrac12\log p_{y_2}
=-\tfrac12\log(p_{y_1}p_{y_2})\ge\log2,
$$

왜냐하면 $p_{y_1}+p_{y_2}\le1$이고 AM-GM에서 곱≤1/4. 동일 observed data를 생성하는 서로 다른 causal mechanism을 모든 모델이 일관되게 식별하는 것은 불가능하다. 공개 descriptor가 같다는 사실만으로 target mechanism이 같다고 가정할 수 없다.

**조건부 통계 일반화 bound.** 고정 query의 admissible source group이 서로 독립이고 group별 class frequency $Z_{gy}\in[0,1]$의 평균이 공통 $\mu_y$이며 full labels라는 가정. group 수 G>0, $\bar Z_y=G^{-1}\sum_g Z_{gy}$. Hoeffding 부등식과 C-class union bound에 의해 확률 $1-\alpha$ 이상으로 모든 y에 대해

$$
|\bar Z_y-\mu_y|\le \sqrt{\frac{\log(2C/\alpha)}{2G}}.
$$

smoothing estimator는 $p_y^{stat}=(\lambda p_{0,y}+G\bar Z_y)/(\lambda+G)$이다. target conditional distribution $\nu$에 대해 $TV(\mu,\nu)\le\Delta$라는 별도 transfer assumption이 있으면 같은 확률에서

$$
|p_y^{stat}-\nu_y|\le
\frac G{\lambda+G}\sqrt{\frac{\log(2C/\alpha)}{2G}}
+\frac{\lambda}{\lambda+G}|p_{0,y}-\mu_y|+\Delta.
$$

증명: convex decomposition, 삼각부등식 및 좌표 차이≤TV. 독립 그룹, full labels, 사전 고정 scope와 transfer discrepancy 가정 중 하나라도 깨지면 이 보장은 자동 적용되지 않는다. retry 개수나 neural slot mass를 G의 독립 표본 수로 쓰지 않는다. $\Delta$가 얼마인지는 관측 없이 알 수 없다. 이는 **통계 대조군의 조건부 bound**이지 RTM neural generalization bound 또는 실제 데이터의 신뢰구간이 아니다.

**bounded loss의 분포 이동.** fixed predictor p와 loss $0\le L\le B$, source와 target의 (observable query/history, outcome) joint distribution $P_S,P_T$에 대해

$$
|R_T(p)-R_S(p)|\le B\,TV(P_T,P_S).
$$

이는 bounded function expectation의 TV bound. target shift가 작다는 가정/검증이 없으면 유용한 수치 보장은 없다. 동일한 family/template의 rename이 independent generalization 증거가 아닌 이유다. 실제 neural sample complexity/learning advantage는 본 증명에 포함되지 않는다.

**MNAR 반례.** 두 세계 모두 observed success 1/2, missing 1/2이고 observed failure 0. 첫 세계의 missing은 전부 success, 두 번째 세계의 missing은 전부 failure라면 관측된 분포는 같지만 full success 확률은 각각 1과 1/2. 관측 label의 NLL만으로 전체 outcome 분포를 식별할 수 없다. missingness를 측정하고 필요한 경우 기권한다.

## T10. 기권·validation 및 목적 독립성

fixed threshold/gates에서 labeled validation groups가 i.i.d.이고 한 group당 query 하나, 모든 accepted outcome이 labeled라고 가정한다. accepted count n>0에 조건화하면 accepted errors는 해당 selector의 conditional risk r에 대한 독립 Bernoulli 표본이다. 고정 selector에 대해 Hoeffding:

$$
P(r>\widehat r+\sqrt{\log(1/\alpha)/(2n)}\mid n)\le\alpha.
$$

미리 정한 M개의 threshold 후보를 같은 validation에서 탐색한다면 각 후보에 $\alpha/M$을 할당해 union bound로 모든 feasible 후보의 one-sided bound를 얻을 수 있다. 그때

$$
U=\min(1,\widehat r+\sqrt{\log(M/\alpha)/(2n)}).
$$

$n=0$은 risk undefined이며 수락할 증거가 없다. U가 사전 지정 risk target 이내인 후보 중 coverage를 최대화할 수 있다. 이 bound는 selector/후보 grid가 validation 이전에 고정되고 같은 sampling law와 full accepted labels 조건에서만 적용한다. dependent group, adaptive feature/threshold 생성, missing label, target shift에는 별도 보정이 필요하다. 지금의 statistical reference는 empirical gate만 제공한다. 새로운 bound를 검증된 production calibration으로 쓰지 않는다.

goal은 p의 함수 입력에 없고 utility 계산에서만 등장한다. 동일 q와 memory/parameters를 고정한 goal 변경은 p에 영향을 주지 않으며 기대효용 순위만 바뀔 수 있다. goal이 실제 환경/행동을 바꾸면 q가 바뀌므로 이 불변성 조건이 성립하지 않는다. P20~P22의 one-step 분리 계약이며 multi-step policy transfer의 수렴 정리 아님.

## T11. 가설의 posterior replay와 구조의 한계

finite bank 및 정규화된 likelihood, fixed prior, conditional group independence가 참이면 posterior의 normalization은 유한 합으로 정의된다. correction/deletion은 해당 group likelihood factor를 교체/제거하고 전체 normalization을 다시 수행한다. 모든 likelihood 0은 undefined posterior이다. prior/bank를 바꾸면 전체 data에서 새로 계산하며 old posterior에 같은 evidence를 다시 곱하면 double-count가 된다.

data-dependent proposal 또는 새로운 causal variable을 발견하는 능력, candidate 생성/개입 및 식별은 별도 이론 문제다. 관측 등가 가설의 likelihood는 같을 수 있으므로 posterior odds가 prior odds에 머문다. P15/P16 전체를 fixed-pair V0로 충족했다는 주장을 명시적으로 거부한다.

## 12. 실제 계산 검증

두 [reference source](../research/reference/math-contract-v0.2.mjs), [full-shape source](../research/reference/math-full-shape-v0.2.mjs)를 직접 실행했다. 초기 실행은 V8; Node CI는 이 커밋 이후 별도 확인한다.

| 검사 | 결과 | 검증 범위 |
| --- | ---: | --- |
| exact rational states | 81 | 네 관측 각각 absent/-1/+1, 두 group, 두 fractional slot |
| exact rational old/new pairs | 6,561 | 모든 81×81 상태 조합, group delta vs full recompute |
| exact probability cases | 1,215 | 두 클래스 count와 fractional group addition, simplex/TV bound |
| scalar surrogate finite differences | 136 | 34 parameter × 4 deterministic configurations |
| scalar max gradient absolute error | 1.7606521736423034e-11 | forward dual-number derivative vs central difference |
| full-shape parameter count | 19,002 | V_j=4; 9 fields ×8, 36 pairs, h64, memory32, 5 classes |
| full-shape directional derivatives | 13 | 12 parameter blocks + whole-model direction, group-weighted query NLL와 L2 포함 |
| full-shape max directional absolute error | 1.8826408547283032e-11 | forward directional dual-number derivative vs central difference |
| test suites | 13/13 및 7/7 | all pass in V8; no optimizer training |

[exact/reduced 결과](../research/results/math-contract-v0.2.json), [full-shape 결과](../research/results/math-full-shape-v0.2.json). 독립적인 full-shape tensor path 검증은 소수 constructed support와 full declared parameter dimensions를 사용했다. 19,002개 좌표의 gradient를 전수 검사한 것이 아니라 13개 방향을 검사했다. LLM 후속 hidden/retention KL, 실제 data loader, arbitrary parameter range, 장기 drift 및 floating point의 최악 오차는 미검증이다. T7의 optimizer 수렴성과 T9/T10의 확률 부등식은 조건부 수학 논증이며 학습/통계 결과를 측정한 것이 아니다.

수학 명세의 검증 범위를 정확히 유지한다. 정리·반례·실행 검증의 오류가 발견되면 동일 version을 몰래 변경하지 말고 erratum 또는 다음 version으로 갱신한다. [M3 종료 관문](m3-exit-gate.md)을 닫기 전 M4 성능 실험으로 이동하지 않는다.


## 독립 Node CI 확인

[GitHub Actions run 46114719611](https://github.com/JDeun/relational-tool-memory/actions/runs/46114719611), commit `b7963378973f1f789e26074d1ad5cbfcba46ca03`, job `140885838584`: completed/success. Node 22 setup 및 기존 4개 참조/통합 검증 step, Exact arithmetic and mathematical witnesses, Full-dimensional mathematical and gradient checks가 모두 completed/success임을 실제 job metadata로 확인했다. 최초 V8 JSON은 역사적 실행 기록으로 보존한다. 동일 코드의 독립 실행 확인이며 full-coordinate gradient, optimizer/수치 안정성 감사, 외부 수학 리뷰 또는 학습 성능 증거가 아니다. M3는 여전히 미종료다.
