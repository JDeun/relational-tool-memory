# RTM 수학적 설계 v0.2 — V0 후보의 완결된 정의와 검증 관문

2026-11-28. 상태: **M3 수학 명세 검토 후보, 아직 최종 동결하지 않음. M4 본 실험 진입 금지.**

기준: [원문 개념 v0.3](concept-freeze-v0.3.md), [수학 v0.1](mathematical-design-v0.1.md), [evidence v0.2](evidence-contract-v0.2.md), [relation revision v0.2](relation-revision-v0.2.md), [functional transfer](functional-transfer-v0.1.md), [통합 reference](integrated-memory-v0.1.md). 수학 v0.1의 빈칸을 구체화한 **새 V0 후보**이며 과거 사용자의 개별 수식 합의로 소급하지 않는다. 기존 통계 reference를 신경망 구현으로 잘못 부르지 않는다.

수학적 완결성은 정의역·가정·연산·학습·갱신·측정·반례·검증 한계를 모두 명시하는 것이다. 실제 일반화 우위, 원인 발견, 글로벌 최적화 및 모델 지능을 사전 증명했다는 뜻이 아니다. [증명 및 검증](mathematical-verification-v0.2.md), [M3 종료 관문](m3-exit-gate.md)을 함께 읽는다.

## 1. 형식적 문제, 정보 가용성 및 지위

도구 관측 결과의 클래스 공간은 $\mathcal Y=\{0,1,2,3,4\}$ (success, input_rejected, auth_rejected, transport_error, other_error)이다. 관측 불능은 $\bot$이고 실패와 다르다. 실제 성공, 사용자 목표 달성 및 근본 원인을 동일한 라벨로 취급하지 않는다.

각 불변 관측 revision은

$$
e_i=(id_i,\xi_i,g_i,t_i^{obs},t_i^{commit},s_i,
       [t_i^-,t_i^+),x_i,a_i,y_i),
\qquad y_i\in\mathcal Y\cup\{\bot\}.
$$

$\xi_i$는 namespaced source, $g_i$는 attempt group, $s_i$는 공개 scope 및 버전이다. 원본, 평가, 가설, 예측, utility는 별개 객체다. $\mathcal F_c$를 기록된 log prefix $c$ 및 그 시점까지 승인된 공개 명세·policy·prior의 정보로 둔다. query $q=(x_q,a_q,s_q,t,c)$는 현재 outcome을 알기 전에 고정한다. 지원 집합은

$$
E_c=\operatorname{Active}(L_{1:c}),\qquad
A_q=\{i\in E_c:\operatorname{eligible}(q,e_i;\mathcal F_c)=1\}.
$$

$A_q$는 해당 query 실행 결과, evaluator의 family/label/hidden cause, 미래 정정, 미래 policy 또는 test 결과에 의존할 수 없다. 예측은 기록된 prefix와 버전을 참조한다. 이전 예측 기록은 수정하지 않는다. 동일 관측의 재전송과 실제 별도 retry를 구분한다. 사건 정합성 자체는 기존 authoritative Ledger 계약을 사용한다.

### 1.1 공통 적격성 정책과 통계적 매칭을 분리

기존 reference의 descriptor/context 전체 일치 정책은 **정확 조건 매칭 baseline**으로 유지한다. 이를 모든 연구군의 공통 admissibility로 고정하면 새로운 feature 조합을 본 적 없는 query에서 관계 학습의 효과를 시험할 수 없다.

신경망 후보의 공통 admission 정책은 다음처럼 사전에 고정한다.

1. active revision이고 관측/commit 및 validity 조건을 만족하며 동일 query의 outcome이 아니다.
2. canonical tool과 version/environment/operation/protocol/schemaClass의 필수 공개 scope를 알 수 있어야 한다. 같은 tool의 다른 version은 명시적 별도 version-shift 연구가 아닌 한 제외한다.
3. 다른 tool은 동일한 environment 및 protocol/schemaClass이고 사전에 등록된 공개 operation 호환 목록에서 양쪽 operation이 허용된 경우만 증거 후보로 삼는다. 단위·조건·행동 모양·그 밖의 feature는 서로 다를 수 있다. 목록은 evaluator의 숨은 실제 동작으로 만들지 않는다. 이는 **증거 열람 범위**이지 tool 실행 권한이나 실제 동일 기능의 보장이 아니다.
4. 각 모델은 같은 넓은 $A_q$를 받는다. 통계적 정확 매칭은 그 안에서 tuple 일치만 사용하며 관계/일반 pooling은 자기 readout으로 관련성을 판단한다. 모든 비교군의 source와 호출 예산은 동일하다.
5. V0에서 query의 9개 필드 중 missing/OOV가 있으면 memory path를 끄고 강제 기권한다. 지원 관측의 scope 필수 필드 외 missing/OOV는 별도 mask로 표현하고 관련 pair에서 제외한다. 정보 부족과 관측된 정상 상태를 구별한다.

[정보 가용성 보충 명세](mathematical-admission-v0.2.md)의 별도 MathLedger witness에서 이 확대 정책을 기존 authoritative replay와 실제 standalone tensor forward에 연결했다. 기존 integrated reference의 exact baseline은 유지하며 pre-action capture/manifest/vocab/label cutoff 및 실제 source·전체 split budget의 한계를 별도로 명시한다.

## 2. 고정 후보 차원 및 용량

9개의 categorical field: operation, inputUnit, outputUnit, protocol, schemaClass, auth, network, inputBand, actionShape. feature extraction은 공개 합성 어휘를 사용한다. vocabulary는 train-only에서 만들고 MISSING=0, OOV=1을 분리한다. $V_j$는 이 둘을 포함한 field $j$의 vocabulary 크기. 실제 값의 의미 추출·open vocabulary LM은 후속 모델 문제다.

| 기호 | 고정 후보 값 / 정의 |
| --- | --- |
| $J$ | 9 fields |
| $d_e$ | field embedding 8 |
| $d_x$ | $J(d_e+1)=81$ |
| $d_m=d_r$ | memory value/key 32 |
| $C$ | 5 outcome classes, plus 1 missing indicator |
| $d_u$ | learned latent 26, 6 outcome/missing channels와 합쳐 32 |
| $P$ | $\binom92=36$ unordered pair slots |
| $d_t$ | pair signature $3d_e=24$ |
| $d_h$ | standalone hidden 64; LLM에서는 선택한 backbone의 $H$ |
| $N_{\max}$ | standalone memory view 최대 256 active observations (archive 용량과 별개) |
| $\epsilon_E,\epsilon_R,\epsilon_z$ | 각각 1/4, positive denominator smoothing |
| $\kappa$ | 0.01 outcome probability floor mixture |
| $p_0$ | frozen positive prior, $\min_y p_0(y)\ge0.01$, 기본 uniform |
| $\lambda_2$ | $10^{-4}$, parameter count로 정규화된 L2 후보 |
| $\phi$ 범위 | 학습 파라미터 각 좌표 $[-5,5]$, V0 compact parameter domain |
| 산술 | 참조 검증 float64, 재계산/순서 규칙은 §9 및 검증 문서 |

$N_{\max}$ 초과 입력은 이 V0 reference에서 거부한다. 초과 history를 임의 삭제하지 않는다. 미래 연구에서 view truncation을 정의할 경우 사전 정보만 사용하는 결정론적 규칙, archive 원본 보존, group denominator 변경 및 비교군의 동일 view를 명시한다. 전체 archive가 상수 크기라는 주장 금지.

위 수치는 실험으로 최적화된 값이 아닌 수학/shape 검증을 위한 단일 후보다. 변경하면 명세와 parameter-count 검증을 버전 올려 다시 확인한다.

## 3. Feature와 학습 가능한 value/key

field $j$의 embedding table $B_j\in\mathbb R^{V_j\times8}$에서

$$
e_j(v)=\tanh B_j[v,:],\quad
m_j(v)=\mathbf1[v\ge2],\quad
x=[e_1;\ldots;e_9;m_1;\ldots;m_9]\in\mathbb R^{81}.
$$

여기서 index $v$는 공개 feature category이지 tool identity나 query label이 아니다. standalone의 decision representation은

$$
h=\tanh(W_h x_q+b_h)\in\mathbb R^{64}.
$$

key와 query는

$$
k_i=\tanh(W_kx_i+b_k),\qquad
k_q=\tanh(W_kx_q+b_k+W_qh)\in\mathbb R^{32}.
$$

outcome vector $o_i\in\{0,1\}^6$는 관측 클래스의 one-hot, 또는 $\bot$이면 마지막 missing indicator의 one-hot이다. value는

$$
u_i=[o_i;\tanh(W_u[x_i;o_i]+b_u)]\in[-1,1]^{32}.
$$

query에는 $o_q$가 없다. $u_i$는 해당 revision의 실제 관측이 이미 이용 가능할 때만 계산한다. 학습 중 $\phi$가 바뀌면 이전 parameter로 계산한 support cache를 그대로 사용하지 않는다.

## 4. 개별 경험 E와 관계 패턴 R

$G_g=A_q\cap\{i:g_i=g\}$, $k_g=|G_g|$, $w_i=1/k_{g_i}$를 정의한다. 알려지지 않은 group을 임의로 독립 singleton으로 보지 않는다. 현재 $\rho_g=1$ 선택은 실험 가설이며 독립성/신뢰도 추정치가 아니다.

### 4.1 개별 경험 read

고정된 query/parameter에서 모든 admissible observation을 soft addressing한다. TopK의 이산 gradient 단절을 피하기 위해 이 bounded V0에서는 전체 $A_q$를 사용한다.

$$
\beta_i=w_i\exp(k_q^\top k_i/\sqrt{32}),\quad
m_E=\frac{\sum_{i\in A_q}\beta_i u_i}
{\epsilon_E+\sum_{i\in A_q}\beta_i}.
$$

분모의 $\epsilon_E$는 빈 메모리에서 정확히 0 vector를 반환하고, 작은 mass에서 안정성을 준다. $\|m_E\|_\infty\le1$. E path는 각 관측의 value와 key를 그대로 유지한다.

### 4.2 관계 slot, query-conditioned kernel 및 집계

pair $r=(j,k)$, $j<k$에 대해

$$
t_r(x)=[e_j;e_k;e_j\odot e_k]\in[-1,1]^{24},
\quad \gamma_r=1+\sigma(\eta_r)\in(1,2).
$$

$$
b_{ri}=m_j(x_q)m_k(x_q)m_j(x_i)m_k(x_i),
\qquad
a_{ri}(q)=\frac{b_{ri}}P
\exp\!\left[-\gamma_r\frac{\|t_r(x_i)-t_r(x_q)\|_2^2}{24}\right].
$$

$0\le a_{ri}\le1/P$ 및 $\sum_r a_{ri}\le1$. 이 식은 공개 field 쌍의 상호작용을 표현하는 학습 가능한 kernel이며, 자율 인과 graph 발견은 아니다. $\eta_r,B_j$는 학습한다. 실제 assignment의 정보는 pre-context/action에서만 유래하며 outcome과 전체 기억 상태를 직접 입력하지 않는다.

$$
F_{rg}(A_q)=
\begin{cases}
\dfrac1{k_g}\sum_{i\in G_g}a_{ri}(q)(u_i,1),& k_g>0,\\
0,&k_g=0,
\end{cases}
\qquad
(S_r,n_r)=\sum_g F_{rg}.
$$

$$
z_r=[S_r/(n_r+\epsilon_z);\log(1+n_r)]\in\mathbb R^{33}.
$$

v0.1의 $S/n$ 및 별도 zero branch를 이 후보에서 positive smoothing으로 대체했다. $\|S_r\|_\infty\le n_r$ 및 $0\le\sum_r n_r\le|\{g:G_g\ne\emptyset\}|$. $n_r$는 가중 mass이며 Bayesian precision이나 독립 표본 수가 아니다.

### 4.3 관계 read

각 slot identity의 학습 가능한 embedding $c_r=\tanh C_r\in[-1,1]^8$,

$$
k_r^R=\tanh(W_c c_r+b_c),\qquad
v_r^R=\tanh(W_R[c_r;z_r]+b_R),
$$

$$
\alpha_r=n_r\exp(k_q^\top k_r^R/\sqrt{32}),\qquad
m_R=\frac{\sum_{r=1}^{P}\alpha_r v_r^R}
{\epsilon_R+\sum_{r=1}^{P}\alpha_r}.
$$

$n_r=0$인 slot은 readout bias가 있더라도 기여가 정확히 0이다. hard learned threshold를 사용하지 않으므로 fixed input/mask에서 미분 가능하다. $\|m_R\|_\infty\le1$. 단순 weighted average가 모든 분포를 보존하거나 관계의 충분통계라는 주장을 하지 않는다.

## 5. Fusion, 예측 및 목표의 분리

$$
\delta_q=\mathbf1[\text{query ready}\land |A_q|>0],\quad
g_q=\delta_q\sigma(w_g^\top[h;m_E;m_R]+b_g),
$$

$$
\tilde h=h+g_qW_o[m_E;m_R],\quad
W_o\in\mathbb R^{H\times64}.
$$

standalone $H=64$이며 $\tilde h$가 outcome head의 입력이다. LLM 확장에서는 동결 $\theta$의 한 레이어의 decision token 위치(도구 결과를 알기 전)에 한 번 residual을 결합하고 이후 동결 레이어의 해당 decision representation $h^{final}$을 사용한다. 이때 $h$는 해당 예측의 RTM 결합 이전 기본 hidden state이고, 이전 대화의 변경된 prefix 자체는 다른 query로 취급한다. LLM backbone/층 위치/토크나이저와 retention 실험은 별도 명세가 필요하다. V0의 standalone 수학 검증이 그 구현을 검증하지 않는다.

standalone의 logits, probability는

$$
\ell_y=\log p_0(y)+[W_y\tilde h+b_y]_y,\quad
s=\operatorname{softmax}(\ell),\quad
p=(1-\kappa)s+\kappa p_0.
$$

$\min_y p_y\ge10^{-4}$이고 $p$는 probability simplex에 속한다. log는 stable log-softmax를 사용한다. p0은 frozen uniform을 기본으로, 사전에 정의한 잘못된 prior stress도 가능하다. neural head가 prior/evidence를 올바르게 사용한다는 보장은 없으며 head-only, random-memory, prior-only 비교가 필요하다. 기존 group-smoothed count baseline과 이 neural probability 모델은 별개다.

메모리가 없거나 query가 not-ready이면 $\tilde h=h$이고 memory read는 0이다. standalone에서는 base outcome head가 여전히 예측할 수 있으나 정책은 not-ready query에서 기권한다. LLM identity의 보장 범위는 동일 frozen 모델, 동일 prefix, 동일 execution mode, memory가 꺼진 경로뿐이다. 관련 또는 무관 memory가 활성인 경우 언어 능력 유지 여부는 측정 대상이다.

결과 예측 $p$는 goal/utility를 입력으로 쓰지 않는다. 단일 행동 효용은 $V_g(a)=\sum_y p(y\mid q,a)U_g(y,a)$, 고정 query/행동의 결과 분포와 goal을 분리한다. 다단계 RL/인과 추론을 정의한 것으로 해석하지 않는다.

## 6. 모든 trainable tensor와 parameter budget

| 파라미터 | shape | standalone count |
| --- | --- | ---: |
| $B_j$ | $V_j\times8$ | $8\sum V_j$ |
| $W_h,b_h$ | $64\times81,64$ | 5,248 |
| $W_k,b_k$ | $32\times81,32$ | 2,624 |
| $W_q$ | $32\times64$ (no bias) | 2,048 |
| $W_u,b_u$ | $26\times87,26$ | 2,288 |
| $C,\eta$ | $36\times8,36$ | 324 |
| $W_c,b_c$ | $32\times8,32$ | 288 |
| $W_R,b_R$ | $32\times41,32$ | 1,344 |
| $w_g,b_g$ | $64+64,1$ | 129 |
| $W_o$ | $64\times64$ (no bias) | 4,096 |
| $W_y,b_y$ | $5\times64,5$ | 325 |
| 합 | | $18,714+8\sum V_j$ |

$V_j=4$인 수학 witness(두 known categories와 missing/OOV)에서는 총 19,002개 파라미터. 이는 vocabulary가 다른 데이터의 고정 상수로 일반화되지 않는다. LLM에서는 $W_h,b_h$ 대신 frozen hidden을 쓰므로 trainable count는 동일 표에서 $H$에 의존하는 행을 바꾸어 계산한다. gate/readout/outcome head의 trainable budget과 frozen backbone 규모는 별도로 기록한다.

## 7. 학습의 대상, 목적 함수 및 최적화 계약

훈련 query $j$의 group을 $b(j)$라 한다. predeclared 훈련 query group 전체에서 (label missing도 포함한) 크기 $k_{b(j)}$를 세고 $v_j=1/k_{b(j)}$. query별 support는 **그 query 실행 전의** admissible log prefix다. training, validation, test 및 family/template/episode 분할은 별도 데이터 계약으로 검증한다. 모든 labeled query가 자기 결과를 먼저 support에 넣지 않는 한 다음 conditional outcome objective를 정의할 수 있다.

$$
D=\sum_{j:y_j\ne\bot}v_j,\quad
\mathcal L_{\mathrm{pred}}(\phi)=
-\frac1D\sum_{j:y_j\ne\bot}v_j\log p_\phi(y_j\mid q_j,A_{q_j}),
$$

$$
\mathcal L(\phi)=
\mathcal L_{\mathrm{pred}}(\phi)+
\frac{\lambda_2}{2\,d_\phi}\|\phi\|_2^2,\qquad
d_\phi=\#\phi.
$$

$D=0$이면 fitting을 거부한다. 결측 label에 fake class를 부여하지 않는다. group-weighted sampling의 관측 label 분포에 대한 log score이며, MNAR 상황에서 전체 환경의 결과 확률을 식별한다고 가정하지 않는다. 모든 labeled query(기권한 query 포함)를 NLL 평가에 포함한다.

초기 mathematical optimizer는 bounded projected gradient with backtracking으로 정의한다.

$$
\phi^+=\Pi_{[-5,5]^{d_\phi}}(\phi-\eta\nabla\mathcal L(\phi)).
$$

초기값은 고정 seed의 작은 nonzero uniform $[-0.05,0.05]$; backbone $\theta$는 고정한다. gate와 output projection을 동시에 강제로 0으로 초기화해 전체 기억 경로의 gradient를 차단하지 않는다. full-batch objective에 대해 후보 $\eta$를 1에서 시작해 1/2씩 줄이며

$$
\mathcal L(\phi^+)\le \mathcal L(\phi)
-\frac1{2\eta}\|\phi^+-\phi\|_2^2
$$

를 만족할 때만 수락한다. projected gradient가 0이면 정지한다. 유한 iteration budget 및 수렴 tolerance의 초기 검증 후보(128 accepted iteration budget, 40 halvings, unit-step projected-gradient mapping tolerance 1e-7)와 안정 도함수 및 수치 정체 정책을 [역미분·수치 최적화 보충 명세](mathematical-optimization-v0.2.md)에 기록한다. 이는 검증 계약이며 실제 학습 budget 및 최종 동결은 별도 감사한다. 큰 실제 학습에 Adam/mini-batch를 채택하면 별도 optimizer version이며 여기의 deterministic descent 보장을 자동으로 부여하지 않는다.

고정된 dataset, mask, eligible set에서는 모든 parameter path가 differentiable이다. support의 encoding과 query kernel을 각 학습 step에서 현재 $\phi$로 다시 계산한다. 이산 event replay, scope admission, known/missing mask, class label, query/group IDs는 gradient 대상이 아니다. 학습된 상태 의존 hard retrieval/topK/slot birth는 이 후보에서 제거했다.

LLM 확장의 retention은 별도 fixed-context 언어 모델 KL:

$$
\mathcal L_{\rm keep}=
\mathbb E_{x\in D_{\rm retain}}
D_{KL}(p_\theta^{LM}(\cdot\mid x)\|
p_{\theta,\phi}^{LM}(\cdot\mid x,M_{\rm irrelevant})).
$$

이후 $\lambda_{\rm keep}\mathcal L_{\rm keep}$를 추가할 수 있다. standalone에는 적용하지 않는다. 실제 memory가 없는 경우의 자명한 KL=0만으로 성능 보존을 판단하지 않는다. retention 데이터와 weighting은 LLM 수학/구현 검토가 남아 있다.

## 8. 업데이트·철회·가설 및 불확실성

### 8.1 고정 model의 정확한 group-delta

fixed query/parameter, group rule 및 scope에서 $A\to A'$이면 changed group 집합 $\mathcal D$의 전후 contribution 차분을 적용한다.

$$
T_r(A')=T_r(A)+\sum_{g\in\mathcal D}
[F_{rg}(A')-F_{rg}(A)].
$$

E의 numerator/denominator도 그룹별 $\sum_i w_i\exp(\text{score}_i)(u_i,1)$로 분해할 수 있어 같은 항등식이 성립한다. group 분모가 변하면 기존 그룹 전체를 다시 계산한다. $\phi$, query, scope, policy, valid-time 또는 feature가 바뀌면 영향받는 **모든** contribution을 갱신하고 이를 정확히 추적하지 못하면 full replay를 한다. 정정 후 query representation, episode read, R read, cache, 예측을 새로 산출한다. 이전 학습에 이미 반영된 데이터의 gradient 영향까지 제거한다는 뜻은 아니다.

두 예측의 TV 차이는 해당 고정 model에서의 memory intervention effect이며 진실/현실 인과관계/semantic improvement의 증거가 아니다.

### 8.2 근거와 사전 지식

통계 대조군은 $c_y=\sum_g k_g^{-1}\sum_{i\in G_g}\mathbf1[y_i=y]$, $m=\sum_y c_y$에 대해

$$
p^{stat}_y=(\lambda p_{0,y}+c_y)/(\lambda+m),\quad\lambda>0.
$$

$\lambda$는 group-scale prior strength, 기본 후보 1이다. missing count를 제거하더라도 group 분모를 다시 줄이지 않는다. [검증 문서](mathematical-verification-v0.2.md)에서 mass, simplex, TV 및 조건부 일반화 경계를 증명한다. 이 식은 neural 모델의 likelihood 혹은 calibrated posterior라는 주장이 아니다.

### 8.3 가설과 구조 수정: 개념의 장기 요구를 지우지 않음

P15/P16의 경쟁 인과 가설 및 새로운 구조 발견은 fixed pair V0의 범위 밖이다. 그 수학적 지위를 명시한다. 이미 제안된 finite hypothesis bank $\mathcal H$의 각 $H$가 공개 조건과 그룹 관측에 대한 정규화된 likelihood $L_g(H)$를 제공하고 조건부 독립 그룹을 가정할 때,

$$
\pi(H\mid A)=
\frac{\pi_0(H)\prod_{g}L_g(H)}
{\sum_{H'\in\mathcal H}\pi_0(H')\prod_gL_g(H')}.
$$

그룹 철회/정정은 해당 likelihood factor를 전체 replay로 바꾸어 계산한다. 모든 likelihood가 0인 경우 posterior를 만들지 않고 bank의 모형 부적합을 기록한다. log-domain normalization을 사용한다. Fractional/reweighted likelihood를 쓰면 별도 generalized score이며 독립 표본에 대한 통상 posterior 보장을 자동으로 갖지 않는다.

새로운 설명 후보는 버전이 있는 finite grammar/assumption set에서 제안하고, 기존 관측을 지우지 않은 채 새 bank에서 동일 admissible data로 재평가한다. data-dependent bank 또는 prior 변경 시 이를 원래 고정 bank의 Bayesian posterior와 동일하게 부르지 않는다. 새 후보 생성과 likelihood의 정당성, 식별 조건, 개입/비용 정책은 아직 정의되지 않았다. 관측이 구분하지 못하는 causal models에 대하여 원인을 확정할 수 없다. 새로운 feature/slot 구조 발견의 완결된 알고리즘을 이 식으로 대체하지 않는다. **V0 수학 완결과 장기 구조 발견의 완료를 구분하는 것이 범위 계약의 일부다.**

### 8.4 기권 및 risk

V0는 query 필수 정보, known outcome group mass, missing fraction, $\max_y p(y)$를 함께 반환한다. query missing/OOV, $m<m_{\min}$, missing fraction이 상한 초과 또는 $\max p<\tau$일 때 기권한다. outcome class와 causal cause의 불확실성을 구별하며 V0는 원인에 대해 not_inferred이다.

threshold는 사전 고정 grid와 validation group으로 결정한다. 이전 reference의 empirical risk는 모집단 상한이 아니다. [검증 문서](mathematical-verification-v0.2.md)의 조건부 Hoeffding bound를 사용할 수 있는 경우만 통계적 상한으로 해석한다. 실제 risk target, 최소 accepted group 수, threshold grid는 held-out 결과를 보기 전 잠근다. 적합한 후보가 없으면 reject-all, accepted labeled=0이면 risk undefined. OOD/missing-not-at-random에 대한 일반 point-identification 및 calibration 보장은 하지 않는다. [결측·위험 보충 명세](mathematical-uncertainty-v0.2.md)의 group-uniform estimand, sharp partial-identification interval 및 fixed-grid IID-group ratio risk bound를 별도 후보로 검증했다. 현재 기존 empirical selector는 그대로 유지하며 gate/validation artifact의 통합과 최종 동결이 필요하다.

## 9. 산술, 복잡도, 반증과 종료 조건

실수 연산과 float64를 구별한다. exp의 입력은 bounded attention/kernel; softmax는 max-shift, probability는 floor, 모든 mean에는 positive epsilon. finite box와 bounded inputs가 float64에서 임의의 장기 delta 누적 정확성을 보장하지는 않는다.

초기 correctness reference는 **결정론적 정렬의 full replay를 oracle**로 유지한다. delta는 매 검증 시 full replay와 absolute/relative tolerance $10^{-10}(1+|T_{\rm ref}|)$를 비교하고 비유한값/허용오차 위반/음수 mass는 거부하고 full recompute로 재생성한다. round-off 누적을 무한히 허용하는 생산 cache는 이 명세의 일부가 아니다. [수치 집계 보충 명세](mathematical-numerical-v0.2.md)에 binary64 rounded contribution의 exact dyadic accumulation 및 group replacement를 correctness oracle 후보로 추가했다. 이는 long-delta cancellation loss를 방지하며 aggregate rounding bound를 제공한다. 기존 vector-forward 및 역전파의 연산 경로는 아직 변경하지 않았으며 전체 신경망 수치오차·대규모·저정밀 및 실제 성능 최적화는 별도 검증이 필요하다.

support encoding 비용을 $C_{\rm enc}(N)$이라 할 때, 고정 dimension의 pair kernel과 aggregation은 $O(NP(d_t+d_m))$, E attention은 $O(Nd_m)$, R readout/attention은 $O(P(d_m(d_e+d_m+1)+d_m))$이며 dense encoding 비용은 별도다. group delta 자체는 바뀐 group의 전후 관측수에 비례하나 old/new admissible set 판별 및 인코딩 비용을 제외할 수 없다. archive 저장량은 관측수에 따라 증가한다. parameter/forward memory/로그/입력 토큰/실제 업데이트 비용은 모두 보고한다.

반드시 비교할 군: no-memory/head-only, prior-only, grouped exact retrieval, grouped marginal/additive 및 interaction count, 동일 support의 generic set-pooling, E-only/R-only/E+R, random/shuffled memory, 동일 입력의 goal-separated policy. [표현력 및 대조군 예산 보충](mathematical-expressivity-v0.2.md)에서 T12/T13 및 generic/width control의 구체 수식과 active parameter count를 정의했다. [유한 대조군·compute/optimizer 계약](mathematical-comparators-v0.2.md)의 실제 9개 layout 및 역미분 검증을 추가했다. 실제 frozen artifact, cost profile/학습 budget 및 데이터 split의 최종 감사는 M3/M2에서 수행하며 수학 gate가 닫히기 전에 M4 실험을 실행하지 않는다. XOR 등 단순 통계로도 풀 수 있는 문제에서 neural memory의 필요성을 주장하지 않는다.

[유리수·미분 witness](../research/reference/math-contract-v0.2.mjs)와 [전체 standalone tensor witness](../research/reference/math-full-shape-v0.2.mjs)는 수학식의 정합성을 검증한다. 모델을 학습하거나 held-out 평가를 수행하지 않았다. [M3 종료 관문](m3-exit-gate.md)이 충족되기 전 새 phase를 시작하지 않는다.


[실제 neural replay T19](mathematical-neural-replay-v0.2.md)는 optional inference-only audit로 실제 rounded E/R term의 exact group-delta와 full replay를 연결한다. 기존 학습 AD는 변경하지 않으며 별도 correctness oracle을 실제 생산 cache/학습 알고리즘으로 과장하지 않는다.
