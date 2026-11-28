# RTM 수학적 설계 v0.1: 검증 가능한 최소 후보

작성: 2026-11-28. **이번 작업에서 제안한 후보식이며, 최종 알고리즘·신규 정리·실증 결과가 아니다.** 관계 표현의 필요성과 어댑터의 효과를 검증하기 위해 복잡도를 제한한다.

## 1. 기호와 학습 경계

| 기호 | 의미 |
| --- | --- |
| θ | 동결한 기본 LLM 가중치 |
| φ | 사전 학습할 경험 인코더·관계 readout·어댑터·예측 head의 전체 파라미터 |
| e_i=(id_i,x_i,a_i,y_i,s_i) | 관측 전 조건, 행동, 사후 관측 결과, 출처/범위를 담은 경험 |
| E_t | 사건 시점 t에서 활성인 경험 집합 |
| R_t | E_t와 φ로부터 얻는 관계 패턴 상태 |
| x_*,a_* | 아직 실행하지 않은 질의 조건과 후보 행동 |
| h_*^(ℓ) ∈ R^(d_h) | 어댑터를 넣을 한 레이어의 입력 또는 잔차 결합 지점 상태 |

`x_i`에는 도구 명세·입력 단위·가용 실행 조건·미관측 마스크가 포함된다. `y_i`는 성공/실패 유형 등 사후 결과다. 잠재 정답·새 도구의 숨겨진 실제 함수·사후 지연을 x에 넣지 않는다. 출처 s의 정정 전후를 사건 prefix로 구분한다.

주 전이 실험에서는 원시 tool_id/도구 이름을 학습 특징에서 제외하고 리니지 메타데이터로만 보존한다. 기능 설명·입출력 특징은 공개된 명세에서 구성한다. 이름을 사용하는 변형은 별도 비교군으로 둔다.

훈련은 φ를 바꾸지만 θ는 바꾸지 않는다. 배포에서는 둘 다 고정한다.

$$
\theta_{t+1}=\theta_t,\qquad\phi_{t+1}=\phi_t,\qquad
(E_{t+1},R_{t+1})=U_\phi(E_t,R_t,\text{event}_{t+1}).
$$

이는 상태 갱신이며 RL과 배타적이라는 증명이 아니다.

## 2. 사건에서 활성 근거 만들기

불변 원본 저장소와 사건 로그를 둔다. `Active(log≤t)`는 ADD/RETRACT/CORRECT를 정해진 순서로 적용해 활성 관측 ID를 산출한다. CORRECT는 기존 판정 비활성화와 새 판정 활성화를 하나의 사건으로 처리한다.

$$
E_t=\operatorname{Active}(\text{log}_{\le t}),\qquad
R_t=C_\phi(E_t).
$$

동일 ID의 ADD는 멱등이며, 과거 원본은 삭제하지 않는다. 사건 적용 순서가 달라도 항상 같아야 한다고 가정하지 않는다. 다만 **같은 최종 활성 집합과 같은 φ**이면 아래 가산 집계는 같은 상태를 만든다.

## 3. 에피소드 인코딩과 조회

$$
k_i=f_\phi(x_i,a_i)\in\mathbb R^{d_m},\qquad
v_i=g_\phi(x_i,a_i,y_i,s_i)\in\mathbb R^{d_m}.
$$

조회 키는 사후 결과를 보지 않는다. 값은 이미 관측한 결과를 포함할 수 있다. 적용 가능한 source 집합을 고정된 범위 규칙으로 먼저 선택한다.

$$
q_*=f_\phi(x_*,a_*),\qquad
I_* = \operatorname{TopK}_{i\in E_t:\,\operatorname{eligible}(s_i,x_*,a_*)}
\operatorname{sim}(q_*,k_i).
$$

정렬 동점은 ID로 해결한다. `eligible`은 평가 라벨이 아니라 관측 전 정보로 계산한다. 새로운 도구 전이에서는 tool_id 일치만 강제하지 않으며, 선언된 기능 특징과 범위 규칙을 사용한다. 실제 성능을 알고 고른 oracle 필터는 별도 상한선 실험으로만 허용한다.

## 4. 관계 패턴의 최소 표현

초기에는 사전에 정의한 P개 슬롯을 둔다. 예: `(입력 단위, 기능 유형)`, `(관측 가능한 네트워크 상태, 호출 유형)`, `(필드 존재, 인자 형식)`의 조합. **값 하나의 평균**과 **둘 이상의 요소의 조합**을 구분해 비관계 대조군을 만들 수 있어야 한다. 원인 관계라고 해석하지 않는다.

슬롯 r의 특징 표현 c_r, 범위 mask b_ri∈{0,1}, 고정 출처 가중치 w_i∈[0,1]를 둔다. w는 데이터 프로토콜의 입력이며 결과가 마음에 들지 않는다는 이유로 바꾸지 않는다. 기본값은 1이다. 학습된 soft 할당은 관측 전 특징에만 의존한다.

$$
\pi_{ri}=\operatorname{softmax}_r A_\phi(c_r,x_i,a_i),\qquad
\alpha_{ri}=b_{ri}w_i\pi_{ri},\qquad
u_i=G_\phi(x_i,a_i,y_i,s_i)\in\mathbb R^{d_r}.
$$

`A`는 현재 관계 상태나 다른 경험의 결과를 입력받지 않는다. 이 제한이 기여분별 재계산을 가능하게 한다. 하드 predicate 할당을 쓰는 변형은 동일한 증분/제외식을 쓴다.

$$
S_r=\sum_{i\in E_t}\alpha_{ri}u_i,\qquad
n_r=\sum_{i\in E_t}\alpha_{ri},\qquad
z_r=\begin{cases}[S_r/n_r;\log(1+n_r)]&n_r>0\\0&n_r=0.\end{cases}
$$

$$
k_r^R=K_\phi(c_r),\qquad v_r^R=V_\phi(c_r,z_r).
$$

n_r는 가중 mass이며 독립 표본 수나 Bayesian posterior precision이 아니다. neural value 평균이 충분통계량이라는 보장도 없다. 기본 후보의 한계는 같은 평균을 만드는 서로 다른 분포를 구별하지 못한다는 것이다. 예외는 에피소드 경로에 남기며, variance/mixture 확장은 이 한계가 실제로 드러났을 때 검토한다.

슬롯이 고정돼 있으므로 새 조건 조합의 readout은 가능해도 **새 인과 변수·새 슬롯의 자율 발견**은 구현하지 않는다.

## 5. 읽기와 단일 레이어 결합

행렬은 메모리 행을 쌓아 만든다. `K_E,V_E ∈ R^(K×d_m)`이고 `K_R,V_R ∈ R^(P_*×d_m)`다. 관계 readout은 차원 d_m으로 투영한다. P_*는 범위에 맞고 n_r>0인 슬롯 수다.

$$
q_h=W_q h_*^{(\ell)}\in\mathbb R^{d_m},\qquad
\operatorname{Attn}(q,K,V)=\operatorname{softmax}(qK^\top/\sqrt{d_m})V.
$$

$$
m_E=\operatorname{Attn}(q_h,K_E,V_E),\qquad
m_R=\operatorname{Attn}(q_h,K_R,V_R).
$$

각 메모리가 비어 있으면 해당 m은 영벡터로 정의해 빈 softmax를 호출하지 않는다. 외부 범위/관련성 mask δ_*∈{0,1}는 유효 기억이 없을 때 반드시 0이다.

$$
g_* =\delta_*\,\sigma\big(w_g^\top[h_*^{(\ell)};m_E;m_R]+b_g\big),
$$

$$
\widetilde h_*^{(\ell)}=h_*^{(\ell)}+
g_* W_o[m_E;m_R],\qquad W_o\in\mathbb R^{d_h\times 2d_m}.
$$

후속 LLM 레이어는 θ로 실행한다. δ=0이면 잔차가 정확히 0이다. 이 항등성은 해당 경우에만 보장된다. 관련 기억을 넣었을 때 기존 능력이 유지되는지는 평가해야 한다. gate/attention은 교정된 신뢰도나 인과 기여도가 아니다.

결과 예측은 후속 상태 h_final과 후보 행동 표현으로 한다.

$$
p_\phi(y\mid x_*,a_*,E_t)=\operatorname{softmax}
\big(W_y[h_{\mathrm{final}};q_*]+b_y\big).
$$

y의 클래스는 프로토콜에서 정의한 `success / input_error / auth_error / transport_error / other` 같은 **관측 가능한 결과 종류**다. 이들은 예시이며 데이터 라벨 계약을 먼저 정해야 한다. auth_error라는 메시지를 실제 근본 원인이 인증임을 입증한 라벨로 사용하지 않는다.

## 6. 학습 목적과 누수 방지

환경별 support S와 관측 전 query Q를 나눈 episode로 학습한다. query 경험은 자기 예측 시 support에 포함하지 않는다.

$$
\mathcal L_{\mathrm{pred}}=
-\mathbb E_{(S,Q)}\frac1{|Q|}\sum_{j\in Q}
\log p_\phi(y_j\mid x_j,a_j,S_{<j}).
$$

실제 시간 흐름 모드에서는 질의 직전까지 허용된 support만 쓴다. batch의 모든 query 결과를 먼저 집계하면 안 된다. support에 들어가는 관측의 인코딩까지 gradient가 흐를 수 있지만 θ에는 gradient를 저장하지 않는다.

선택적으로 공통 행동 시범이 있을 때만 행동 token의 지도 손실을 추가한다.

$$
\mathcal L=\mathcal L_{\mathrm{pred}}
+\lambda_{\mathrm{act}}\mathcal L_{\mathrm{BC}}
+\lambda_{\mathrm{keep}}\mathbb E_{x\sim D_{\mathrm{retain}}}
\operatorname{KL}\big(p_\theta(\cdot\mid x)\,\|\,
p_{\theta,\phi}(\cdot\mid x,M_{\mathrm{irrelevant}})\big).
$$

첫 실험의 λ_act=0이다. 시범 행동이 최적 정책이라는 가정도 하지 않는다. λ_keep와 메모리 범위는 검증 데이터에서 결정한다. 메모리 없음에서는 결합식이 항등이므로 그 상태에만 retention 손실을 걸면 자명한 0이 된다. 무관한 비어 있지 않은 기억의 비간섭을 별도로 평가한다.

예측은 outcome 지도학습으로 시작하며 return 최대화 손실은 없다. 이후 RL을 도입하면 별도 버전으로 목표 함수를 명시한다. ‘보상 수치를 입력으로 썼다’와 ‘정책 수익을 최적화했다’는 다르다.

## 7. 정정·제외 재구성과 보장 범위

고정 φ·슬롯·가중치·활성 집합에서 경험 j를 제외하면:

$$
S_r^{-j}=S_r-\alpha_{rj}u_j,\qquad
n_r^{-j}=n_r-\alpha_{rj}.
$$

다른 경험의 기여분이 변하지 않으므로 실수 연산에서는 정확히 `Cφ(E\{e_j})`와 같다. 부동소수점에서는 오차가 있으므로 허용오차로 replay와 비교하고 n≈0이면 전체 재계산으로 확인한다. 정정은 기존 기여분 제거+새 기여분 추가다. 범위·φ·슬롯 정의가 바뀌면 재인코딩/전체 재구성이 필요하다.

읽기와 예측은 관계·에피소드·인덱스 모두 제외 후 다시 수행한다. 예측 차이를 다음과 같이 정의할 수 있다.

$$
\Delta_j(x_*,a_*)=\operatorname{TV}\left(
p_\phi(\cdot\mid x_*,a_*,E),
p_\phi(\cdot\mid x_*,a_*,E\setminus\{e_j\})\right).
$$

이는 **지정한 기억 개입의 모델 출력 차이**다. 현실의 인과 효과나 훈련 데이터의 영향 제거가 아니다. Δ가 0이어도 중복 근거 때문에 그럴 수 있다. 큰 Δ가 그 경험이 참이라는 뜻도 아니다.

같은 활성 근거로 처음부터 만든 상태와 일치하는지는 연산적 정합성, 정정된 뒤 예측 정확도가 좋아지는지는 경험적 유용성이다. 전자는 위 가산 구조가 보장하려는 계약이며, 후자는 별도 실험 대상이다. 자명한 replay 동일성을 새로운 학습 능력의 성공 지표로 내세우지 않는다.

재현 비교는 고정 tokenizer/인코더 버전, evaluation mode, dropout 비활성, 고정 정렬·범위 규칙으로 수행한다. 비결정적 연산을 사용하면 동일성 대신 명시한 수치 허용오차를 적용한다.

## 8. 계산량과 용량

N개 경험, P개 관계 슬롯, d_r차원에서 dense 집계는 O(NPd_r), 단일 증분은 O(Pd_r)다. sparse 할당을 별도 정의하면 비제로 할당 수 기준으로 줄일 수 있다. 관계 상태는 O(Pd_r), 원본과 역인덱스는 최소 O(N)이며 메모리 전체가 상수 크기인 것은 아니다.

에피소드 TopK의 인덱스 생성·검색과 인코딩 비용을 따로 측정한다. 배포 가중치가 고정이라는 이유로 상태 갱신이 공짜가 되지는 않는다. 매 query마다 전체 집계를 다시 만들지 않아도 되지만 정정/범위 변경 비용은 보고해야 한다.

## 9. 예상 반례와 단순화 기준

가산 집계는 고차 관계·순서 의존성·다봉 분포를 놓칠 수 있다. support가 적거나 입력 특징이 잘못되면 기능 전이도 실패한다. 예측 head가 메모리 없이 결과를 외우는 우회 경로도 가능하다. 따라서 head-only·일반 pooling·무작위 기억·이름 교란·관계 슬롯 제거를 평가한다.

일반 pooling이나 통계 모델과 같다면 이 후보가 관계 기억으로 추가 가치를 준다는 가설을 기각한다. 더 복잡한 그래프를 넣어 설계상의 약점을 숨기지 않는다.
