# RTM 병렬 수학 탐색 011 — 관측 수정의 영향 범위와 실제 신경 예측 경계

2026-11-28. 기준 commit 1fc9bedf7cf669544ca7d5e6c06b4dea7d39a13f. [동적 슬롯 및 projected replay](parallel-mathematical-pilot-v0.8.md), [실제 신경 출력의 구조 압축 비교](parallel-mathematical-pilot-v0.9.md), [국소 수정과 누락 label 하한](parallel-mathematical-pilot-v0.10.md)의 후속이다. **M3의 수학 후보와 고정 fixture이며, 최종 설계 동결이나 학습 성능 실험이 아니다.** 기존 A, B-static, B-dynamic 후보와 실패 기록을 보존한다.

이번 단계는 수동으로 넣은 확률 벡터만 비교하던 pilot 010의 조건을 실제 A/B neural forward에 연결한다. 관측 수정에 따른 가능한 계산 의존성, 사전에 정한 보존 의무, 실제로 관찰한 출력 차이를 구분한다. 특히 disjoint slot ownership만으로 예측 변화가 국소적이라고 할 수 없음을 명시한다. 새로운 의미 변수나 인과 관계의 발견, 방법의 독창성, population retention, M3 완료를 주장하지 않는다.

## 1. 비교 대상과 고정 조건

파라미터 $\theta$, query의 categorical input $x_q$, prior $\pi_q$, evidence policy, vocabulary, source descriptor를 하나의 trial 안에서 고정한다. probe는 사전 manifest의 validation capture로 한정하며, 최대 256개 probe의 역할과 weight $0<w_q\le1$을 후보 출력 및 label을 확인하기 전에 등록한다.

- **target**은 formation/revision의 예측 개선을 평가할 probe다. pilot 010의 affected 입력에 대응하지만, 실제로 원인이 규명되었다는 의미는 아니다.
- **protected**는 optional structure proposal이 보존해야 하는 probe다.
- **dependency risk**는 변경된 evidence에서 해당 probe 출력까지 계산 경로가 존재할 가능성이다. 역할과 별도로 계산한다.

protected와 dependency risk는 겹칠 수 있다. 영향 가능성이 있다는 이유로 보존 의무에서 제외하지 않는다. 압축 mode에서는 모든 등록 probe를 보존 대상으로 삼는다. 이 구분을 하지 않고 protected를 dependency risk의 여집합으로 정하면, dense reader에서는 보존 대상이 사라져 검사가 무의미해질 수 있다.

A와 B-static에는 동일 관측 수정 전후의 실제 forward 및 출력 경계를 적용한다. B-dynamic에는 같은 검사를 적용하고, 추가로 corrected evidence 위의 baseline partition과 optional candidate partition을 비교한다. A/B 간 성능 우열이나 비용 일치를 이 fixture로 평가하지 않는다.

## 2. T40 — cluster 재정규화와 dense read의 의존성

### 2.1 변경 row만 추적하면 불충분하다

pilot 007의 row weight는 다음과 같다.

$$
w_i=\frac{\rho_i I_i}{N_{c(i)}},
\qquad
N_c=\#\{i:\operatorname{cluster}(i)=c\}.
$$

여기서 $I_i$는 사전 policy로 정해진 importance이며, $N_c$는 해당 admitted cluster의 **모든 row 수**다. $\rho_i=0$인 row나 dynamic relation geometry에 들어가지 못하는 unknown-feature row도 분모에 포함된다.

따라서 삭제·추가·수정된 capture/revision만 positive-mass filter로 거른 뒤 추적하면 의존성을 놓칠 수 있다. 보수적인 closure는 다음 순서로 계산한다.

1. 이전 및 현재 admitted row를 stable capture와 revision으로 대조하여 변경 집합을 찾는다.
2. 변경 row의 이전·현재 cluster ID를 모두 수집한다.
3. 해당 cluster들의 이전·현재 sibling row를 모두 포함하고 weight를 다시 계산한다.
4. 그 결과를 encoder, relation writer, episodic reader, relation reader 및 head로 전파한다.

이 closure는 실제 output 변화가 반드시 발생한다는 명제가 아니다. 변경 내용이 동일하게 인코딩되거나, 여러 경로가 상쇄되거나, head의 nullspace에 들어가면 출력은 같을 수 있다. 반대로 관측된 output drift가 작다는 이유로 graph상의 의존성이 없어졌다고 결론 내리지 않는다.

**T40의 cluster 부분 증명.** $w_i$는 자신의 $\rho_i,I_i$와 동일 cluster의 row 수만 사용한다. 정책 및 cluster 선언이 고정되어 있다면, 변경 cluster 밖의 unchanged row weight는 유지된다. 변경 cluster의 row는 직접 내용이 같아도 $N_c$가 달라질 수 있으므로 재계산 대상이다. 예를 들어 같은 cluster에 $\rho=0$인 row를 하나 더 넣으면 그 row의 weight는 0이지만, 기존 positive row의 분모는 1에서 2로 바뀐다. 따라서 zero-mass row를 closure 계산 전에 지우는 규칙은 일반적으로 성립하지 않는다.

이번 trial 구현은 original capture의 subset에 대한 revision/retraction만 허용한다. 위의 zero-mass 추가 예시는 더 일반적인 의존성 명제의 반례 fixture이며, 해당 trial이 새 source capture를 허용한다는 뜻은 아니다.

### 2.2 writer별 전파 범위

| 후보 | relation writer의 보수적 의존성 |
| --- | --- |
| A | row/query 양쪽의 필요한 두 feature가 known인 모든 pair slot. Gaussian kernel에는 정확한 거리 cutoff가 없다. |
| B-static | positive row는 모든 고정 prototype에 양의 Gaussian weight를 쓴다. unknown category도 현재 encoder의 입력이다. |
| B-dynamic, membership/geometry 고정 | status/value correction은 소유 slot의 $S_r$를 바꿀 수 있다. cluster weight 변경은 다른 slot의 sibling까지 포함한다. |
| B-dynamic, geometry 또는 lifecycle 변경 | centroid, member weight, split/merge/assignment 및 projected replay의 후속 결정이 달라질 수 있다. 별도의 좁은 의존성 증명이 없으면 전체 구조를 재검사한다. |

동적 writer의 member partition은 contribution의 중복 소유를 막는다. 그러나 relation reader는 positive-mass slot 전체를 읽는다. 또한 relation path와 별개로 episodic memory $m_E$가 admitted positive row를 직접 읽는다.

ready query에 대한 relation read를 다음과 같이 쓰자.

$$
a_r=n_r\exp(k_q^\top k_r/\sqrt M),\qquad
m_R=\frac{\sum_r a_rv_r}{\epsilon+\sum_r a_r}.
$$

slot 집합 $S$만 변경된다면, 같은 query에서 다음 항등식이 성립한다.

$$
m_R'-m_R=
\frac{
\sum_{r\in S}\left[
a_r'(v_r'-v_r)+(a_r'-a_r)(v_r-m_R)
\right]}
{\epsilon+\sum_r a_r'}.
$$

이는 변경 전 numerator/denominator를 각각 $U,D$라 쓰고
$U'/D'-U/D=[(U'-U)-m_R(D'-D)]/D'$로 전개하면 얻는다. 특히 weight와 key가 고정되어 $a_r'=a_r$이면,

$$
\Delta m_R=\frac{\sum_{r\in S}a_r\Delta v_r}
{\epsilon+\sum_r a_r}.
$$

$n_r>0$인 slot의 $a_r$는 모든 ready compatible query에서 양수다. 따라서 소유 slot 하나만 바뀌어도 다른 query 출력에 영향을 줄 계산 경로가 있다. 실제 영향의 크기 또는 0 여부는 다음 T41로 검사한다. query가 not-ready이면 기존 구현은 $m_E=m_R=0$으로 두므로, 동일 input/head를 유지한 evidence-only 변화는 그 query의 출력을 바꾸지 않는다.

**T40의 read 부분 결론.** admission, weight normalization, writer 및 dense reader의 합성으로 얻는 dependency risk는 구조적으로 가능한 영향의 상한이다. semantic affectedness, causal relevance 또는 실제 nonzero drift의 증명이 아니다. [실행 witness의 dependencyClosure](../research/reference/math-parallel-pilot-v0.11.mjs)는 동일 admission 계약을 이미 만족한 rows를 전제로 하며 source 진실성을 인증하지 않는다. 구현은 real-arithmetic 항의 변경 외에 정렬된 capture 순서의 변경을 arithmeticOrderChanged로 추적하여 보수적인 numerical risk에도 포함한다. revision 이름만 바뀌어도 정렬 순서와 binary64 합산 결과가 달라질 수 있기 때문이다. 현재 trial의 고정 complete cohort 밖으로 이 명제를 확장하지 않는다.

## 3. T41 — 실제 memory에서 output까지의 유한 probe 경계

[memory sensitivity helper](../research/reference/math-memory-sensitivity-v0.11.mjs)는 기존 head의 파라미터를 그대로 읽는다. $m=[m_E;m_R]\in[-1,1]^{64}$, $h\in\mathbb R^{64}$를 두고,

$$
z=W_om,\quad
g(m)=\sigma(a_h^\top h+a_m^\top m+b_g),\quad
h^+=h+g(m)z,
$$

$$
\ell=W_yh^++b_y+\log\pi,\qquad
p=(1-\kappa)\operatorname{softmax}(\ell)+\kappa\pi,
\qquad \kappa=0.01.
$$

$W_o$는 bias 없는 실제 projection, $W_y$는 outcome affine block의 matrix 부분이다. 두 endpoint는 같은 $\theta,x_q,\pi$를 사용해야 한다. query outcome은 forward에 넣지 않고 null로 유지한다.

### 3.1 memory에서 logit range까지

endpoint $i\in\{0,1\}$의 memory, projection, gate를 $m_i,z_i,g_i$라 하자.

$$
d=m_1-m_0,\qquad \Delta z=W_od,\qquad
\Gamma=\min\left(1,\frac{|a_m^\top d|}{4}\right).
$$

sigmoid의 derivative가 $1/4$ 이하이고 값이 $[0,1]$에 있으므로 $|g_1-g_0|\le\Gamma$다. output row 두 개의 차이를 $c_{jk}=W_{y,j}-W_{y,k}$라 하면,

$$
\Delta(\ell_j-\ell_k)
=g_1c_{jk}^\top\Delta z+(g_1-g_0)c_{jk}^\top z_0
$$

이고, 같은 항을 endpoint 1 기준으로도 전개할 수 있다. 따라서

$$
L_{jk}=\min\left\{
g_1|c_{jk}^\top\Delta z|+\Gamma|c_{jk}^\top z_0|,\;
g_0|c_{jk}^\top\Delta z|+\Gamma|c_{jk}^\top z_1|
\right\}
$$

에 대해 $|\Delta(\ell_j-\ell_k)|\le L_{jk}$다. 다음 두 값을 정의한다.

$$
R_{\rm endpoint}=
\max_j(\ell_{1,j}-\ell_{0,j})-
\min_j(\ell_{1,j}-\ell_{0,j}),\qquad
R_{\rm memory}=\max_{j<k}L_{jk}.
$$

그러면 $R_{\rm endpoint}\le R_{\rm memory}$다. pair마다 두 유효 상한의 작은 값을 취한 뒤 전체 pair의 최대를 취하므로 이 순서도 유효하다. 상수만큼 동일하게 이동한 모든 logits는 softmax를 바꾸지 않으므로, 단순한 logit 최대 절댓값보다 range를 사용한다.

기존 finish는 not-ready 또는 positive source가 없는 경우 gate를 0으로 강제한다. 이때 결과 memory가 0이므로 $W_om=0$이다. helper에서 sigmoid를 $m=0$까지 연속적으로 연장해도 $g(0)W_o0=0$이며 실제 prediction은 동일하다. 따라서 gate on/off 조건을 잘못 미분할 필요가 없다.

### 3.2 logit range에서 total variation까지

$s(t)=\operatorname{softmax}(\ell_0+t\delta)$, $\delta=\ell_1-\ell_0$로 두면,

$$
\frac12\sum_j|s_j'(t)|
=\frac12\mathbb E_{s(t)}
|\delta-\mathbb E_{s(t)}\delta|
\le\frac{\max_j\delta_j-\min_j\delta_j}{4}.
$$

마지막 부등식은 bounded scalar $X\in[a,b]$의 mean absolute deviation이 $(b-a)/2$ 이하라는 사실에서 나온다. $\mu=\mathbb E X$일 때 convex chord bound로
$\mathbb E|X-\mu|\le2(b-\mu)(\mu-a)/(b-a)\le(b-a)/2$다. $t\in[0,1]$에서 적분하고 TV가 1 이하임을 사용하면,

$$
\operatorname{TV}(p_1,p_0)
\le (1-\kappa)\min\left(1,\frac{R_{\rm endpoint}}4\right)
\le (1-\kappa)\min\left(1,\frac{R_{\rm memory}}4\right).
$$

공통 prior mixture는 차이를 정확히 $1-\kappa$배로 줄인다. 구현의 **endpointTVBound**와 **memoryTVBound**는 각각 이 두 식이다. 별도로 실제 두 probability vector의 TV도 기록한다.

T41은 **같은 고정 query의 두 실제 neural endpoint**에 대한 조건부 부등식이다. slot partition이 달라져도 memory endpoint 두 개에 적용할 수 있으며, split/merge 선택 과정의 derivative를 가정하지 않는다. 모든 query에 대한 일괄 보장, label 성능 보장 또는 confidence interval은 아니다.

### 3.3 구현 검증의 범위

helper는 주어진 parameter/query로 $h$, $h^+$ 및 $p$를 재구성하여 forward가 반환한 값과 비교한다. 현재 reconstruction 및 부등식 진단 tolerance는 $2\times10^{-12}$다. 이것은 real-arithmetic 정리의 binary64 실행 점검이다. directed rounding을 사용한 interval enclosure가 아니며, tolerance를 추가한 값을 엄밀한 상한으로 선언하지 않는다. parameter domain 전체에서 모든 부동소수점 오차를 보증하는 분석도 아니다.

head 재구성만으로 source provenance나 membership의 진위를 인증할 수는 없다. caller가 임의로 만든 memory도 같은 head를 통과할 수 있기 때문이다. trial은 실제 fixed rows/structures로 forward를 직접 호출한 결과만 이 helper에 전달한다. helper 자체의 공개 API는 이러한 provenance 조건이 별도로 충족되어야 한다.

## 4. T42 — 필수 evidence correction과 선택적 구조 변경의 분리

다음 세 계산을 구분한다.

$$
p_{\rm old}(q)=f_\theta(q,E_{\rm old},K_{\rm old}),
$$

$$
p_{\rm repaired}(q)=
f_\theta(q,E_{\rm corrected},K_{\rm replayed}),
$$

$$
p_{\rm candidate}(q)=
f_\theta(q,E_{\rm corrected},K_{\rm candidate}).
$$

$E_{\rm corrected}$에는 correction/retraction을 반영하여 현재 유효한 observation revision만 남긴다. $K_{\rm replayed}$는 그 evidence에 대한 projected replay 결과다. optional candidate 역시 같은 corrected rows의 유효 partition이어야 한다.

- old → repaired 차이는 **필수 evidence 수정의 진단**이다. drift가 크거나 이후 candidate가 거절되어도 invalid evidence를 복구하지 않는다.
- repaired → candidate 차이는 **선택적 구조 변경의 평가**다. retained prediction 및 gain을 이 비교에 적용한다.

T42의 요지는 새로운 수렴 정리가 아니라 비교 대상을 혼동하지 않는 불변식이다. optional decision의 반환 구조는 항상 corrected cohort의 valid structure 중 하나이며, rejection이면 corrected baseline을 반환한다. 따라서 잘못된 관측을 유지하여 retention을 맞추는 경로가 없다. 역사적 query capture의 view나 과거 publication을 수정하는 경로도 없다.

같은 $q$에 대해서는 TV triangle inequality로

$$
\operatorname{TV}(p_{\rm candidate},p_{\rm old})
\le
\operatorname{TV}(p_{\rm repaired},p_{\rm old})
+
\operatorname{TV}(p_{\rm candidate},p_{\rm repaired})
$$

이다. optional structure drift가 작다는 사실은 correction을 포함한 전체 변화가 작다는 뜻이 아니다.

## 5. 제한된 in-process chronological trial

[NeuralRevisionTrial](../research/reference/math-revision-trial-v0.11.mjs)은 임의 supplied distribution/count 대신 실제 ledger, policy, cohort, parameter, probe, structure를 연결하는 한정된 실행 witness다. 다음 순서를 강제한다.

| 단계 | 허용 작업과 고정되는 정보 |
| --- | --- |
| initial | 아직 observation이 없는 validation probes의 ref, role, weight, mode/config를 등록한다. 각 probe의 historical view가 동일 initial complete source cohort와 일치해야 한다. 고정 params, prior/query input, policy/vocabulary/source descriptor와 initial publication을 저장한다. |
| repaired | ledger sequence가 진행된 뒤 repair를 한 번 실행한다. probe label은 여전히 없어야 한다. 현재 cohort는 original source capture들의 subset이며 x, g, cluster, rho, importance는 바뀌지 않아야 한다. revision/status 변경 및 retraction을 반영하여 자체 DynamicBank의 두 번째 publication을 만든다. |
| proposed | repaired cutoff에서 한 번만 candidate를 제안한다. baseline/candidate 모두 동일 corrected evidence와 fixed query/head로 실행한다. member coverage와 유효 slot identity를 검사하고 slot count를 실제 structure에서 계산한다. |
| evaluated | proposal 이후 처음 완성된 probe observation 집합의 명시적 cutoff를 사용한다. 기록된 null도 하나의 missing observation이다. 그 cutoff에서 첫 observation revision들이 active이고 source cohort가 repaired cohort와 같아야 한다. score와 protected bound로 decision을 한 번 만들고 고정한다. |

위의 두 publication은 trial이 소유하는 고정 schedule이다. 이 diagnostic을 일반적인 pre-query bank read라고 부르지 않는다. repaired/candidate 계산은 **이미 고정된 query inputs를 corrected cohort 위에서 다시 평가하는 counterfactual 진단**이다. 과거 query의 historical support view를 현재 evidence로 덮어쓰는 작업이 아니다.

평가는 아직 기록되지 않은 label과 명시적 null label을 구별한다. 전체 등록 probe에 최초 observation이 갖추어지지 않았으면 평가를 완료할 수 없다. 그 중 null은 pilot 010의 missing-label bound에 포함된다. 나중에 더 유리한 label revision이나 추가 source evidence를 고르며 cutoff를 옮기지 않는다. decision은 복사 가능한 snapshot으로 보존하고 이후 ledger 변경으로 재선택하지 않는다.

structure validator는 현재 eligible revision들의 정확한 partition, local slot ID의 양의 정수/중복 여부 및 next 범위를 검사한다. candidate partition이 기존 lifecycle의 특정 연산으로 도달 가능한지, publication 간 slot ID가 동일한 의미나 계보를 보존하는지는 인증하지 않는다. 따라서 optional 후보의 비교를 일반적인 lifecycle transition 인증으로 해석하지 않는다.

이 계약은 단일 객체의 local phase ordering을 강제한다. 전 세계에서 최초로 등록된 proposal인지, 별도 객체/프로세스에서 이미 여러 후보를 시험했는지, 외부에서 label을 이미 보았는지, 선언된 dependence cluster가 실제로 독립인지는 인증하지 못한다. binding identity는 local audit용 content identifier이며 외부 서명·권한 인증·통계적 사전 등록의 대체물이 아니다.

## 6. Optional decision의 목적과 보호 조건

pilot 010과 동일하게 label별 개선량을

$$
d_{q,y}=\log
\frac{p_{\rm candidate}(y\mid q)}
{p_{\rm repaired}(y\mid q)}
$$

로 둔다. known label은 해당 $d_{q,y_q}$를 사용하고, missing label은 $\min_y d_{q,y}$를 사용하여 weighted predictive gain의 하한 $\underline G$를 계산한다. missing label이 probe마다 자유롭게 달라질 수 있고 확률/weight가 고정되어 있을 때 이 coordinatewise completion 하한은 sharp하다. label 간 제약이나 dependence에 대한 확률모형을 추가한 결과가 아니다.

mode/config는 trial 생성 시 고정한다. 양의 최소 gain $\eta>0$를 요구하고,

$$
\underline G+\lambda
\bigl(|K_{\rm replayed}|-|K_{\rm candidate}|\bigr)\ge\eta
$$

를 검사한다. formation/revision에서는 complexity 절약만으로 통과하지 않도록 $\underline G\ge\eta$도 요구한다. compression에서는 모든 probe를 보호하고 실제 slot count의 감소를 요구한다. formation/revision의 gain은 target probes에서, compression의 gain은 전체 probes에서 계산한다. gain 계산에 포함되는 probe의 양의 known-label mass와 nonempty protection obligation이 필요하다.

보호 대상의 measured TV 검사에 더해,

$$
\max_{q\in Q_P}
\operatorname{endpointTVBound}(q)
\le\varepsilon_{\rm retain}
$$

를 요구한다. compression일 때 $Q_P$는 등록 probe 전체다. dependency-risk 여부를 이용해 이 의무를 지우지 않는다. boundary 판단은 현재 binary64 arithmetic에서 수행되는 조건부 수학 witness이며, exact real arithmetic의 machine-verified certificate로 승격하지 않는다.

수락 여부와 무관하게 mandatory repaired baseline의 publication은 유지된다. 현재 optional acceptance는 decision에 selectedStructure를 기록하는 단계까지이며, candidate를 persistent DynamicBank의 새 operational publication으로 commit하지 않는다. 따라서 평가·선택 witness를 production lifecycle 통합 완료로 부르지 않는다. gain threshold, retention tolerance 및 complexity coefficient는 이 고정 fixture의 설계 값이며, 학습/held-out 결과에 맞춰 결정한 배포 규칙이 아니다.

## 7. 검증 결과와 보존할 실패

현재 local Node 실행은 **20/20 통과**다. 이 수에는 sensitivity helper의 6개 검사가 포함되어 있으므로 별도 6개로 중복 합산하지 않는다. [전체 실행 코드](../research/reference/math-parallel-pilot-v0.11.mjs), [초기 11/16 실패 기록](../research/results/math-parallel-pilot-v0.11-initial.json), [최종 결과](../research/results/math-parallel-pilot-v0.11.json)를 보존한다. CI 결과와 정확한 commit/run 연결은 아래 별도 확인 기록으로 관리한다.

### 7.1 실제 neural head와 dense 영향

같은 두 source rows의 status correction에서, source에 가까운 고정 query의 결과는 다음과 같다. 값은 보기 위해 반올림했으며 JSON에 원래 binary64 출력이 있다.

| 후보 | measured TV | endpoint TV bound | memory TV bound |
| --- | ---: | ---: | ---: |
| A | 0.0004493046693 | 0.0006886670983 | 0.0006924089466 |
| B-static | 0.0004506431295 | 0.0006904030124 | 0.0006941723881 |
| B-dynamic | 0.0004499344597 | 0.0006900710989 | 0.0006938509724 |

동일 correction은 별도의 far/protected query에서도 A 약 $9.4099\times10^{-7}$, B-static 약 $6.5467\times10^{-7}$, B-dynamic 약 $4.4965\times10^{-7}$의 nonzero TV를 만들었다. 이 fixture에서 세 candidate 모두 보호 의무와 dependency risk가 겹쳤다. not-ready query의 TV는 0이었다. 별도 zero-output-head fixture에서는 dependency risk가 있어도 TV가 0이어서, risk를 실제 변화와 동일시하는 주장도 거절한다.

같은 cluster의 reliability 0 row를 제거하면 positive sibling weight는 0.5에서 1로 증가했고, A의 measured TV는 0.0003435489863이었다. unknown-feature row가 episodic path에 남으며 eligible relation sibling의 분모에도 영향을 줄 수 있음을 별도 검사했다.

head reconstruction의 해당 A/B 최대 discrepancy는 약 $2.7756\times10^{-17}$이었다. softmax range 상수의 near-sharp fixture에서 measured TV / endpoint bound는 0.9997915700이었다. 허용 parameter 경계의 큰 logit 변화 fixture는 measured TV 약 0.9899999999512를 보였고, 두 경계는 공통 prior mixture의 최대 변화량 0.99로 제한되었다. 이는 선택한 입력의 계산 점검이며 모든 binary64 입력의 수치 보증이 아니다.

### 7.2 correction과 optional proposal의 별도 결과

ledger 기반 trial의 cutoff는 initial 25, repaired 26, first-complete labels 29였다. old evidence에서 corrected baseline으로의 measured TV는 0.0001509887213, endpoint bound는 0.0002364686725였다. 이 값은 필수 correction의 진단이며 구조 거절 조건으로 사용하지 않았다.

같은 corrected evidence에서 동적 slot 2개를 1개로 합친 revision proposal은 거절되었다. 보호 probe의 measured TV는 0.0001584869912, endpoint bound는 0.0002191812765로, 사전에 정한 retain=0을 넘었다. target의 missing-label predictive gain 구간은

$$
[-0.0001322685916,\;0.0001855019510]
$$

이었다. 따라서 complexity 절약을 더한 gain이 양수라는 이유만으로 revision을 수락하지 않는다. actual neural probability에 대한 모든 missing-label completion을 열거하여 이 하한/상한과 일치함도 검사했다.

거절 이후에는 corrected baseline을 선택했고, stale revision 제거, historical view 불변, 이후 probe label correction이 이미 고정된 decision을 바꾸지 않는 조건이 유지되었다.

별도로 사전 설정한 compression trial은 모든 probe의 label이 known이고 $\lambda=0.01$, retain=0.01이었다. 같은 2→1 slot 압축에서 predictive gain은 0.0002423385341, complexity를 더한 gain은 0.0102423385341, 최대 보호 endpoint bound는 0.0002191812765여서 수락되었다. 이는 조건에 따라 acceptance가 실제로 분기함을 보이는 별도 고정 fixture다. 수락된 candidate는 selectedStructure에 기록되며 persistent bank에 operational commit되지 않는다.

### 7.3 실패와 방어 조건

초기 harness는 16개 중 11개를 통과했다. 새 ledger fixture의 capture ID로 사용한 unknown 문자열이 기존 MathLedger의 reserved-ID 계약을 위반하여 5개 integration fixture가 실패했다. ID를 partial-row로 바꿨고 기존 계약을 완화하지 않았다. 이후 first-complete label cutoff, no-protected obligation, parameter boundary 및 합산 순서 risk 검사를 추가한 최종 harness가 20/20를 통과했다. 독립 검토에서 revision 이름 변경만으로 binary64 합산 순서가 달라지는 반례를 찾았고, arithmeticOrderChanged를 의존성에 포함했다. 이 반례의 A memory 차이는 약 2.22e-16, output TV는 약 2.78e-17이었다. 실제 drift가 나타나는지는 runtime에 따라 달라질 수 있어 회귀 검사는 보수적인 risk 포함 여부를 요구한다.

다음 거절 경로도 포함한다: 이미 관측된 probe, proposal 이전 label, 미완성 observation 집합, first-complete cutoff 이전 label 교체, proposal 뒤 source cohort 변경, group 변경, 오래된 probe support, malformed structure/member coverage, 중복/test probe, 무제한 weight, 비양수 minimum gain, all-missing target, 개선량 0인 identity proposal, 빈 protection obligation. 이들은 단일 trial의 계약 검사이며 외부 adaptive search나 source의 진실성을 인증하지 않는다.

### 7.4 독립 CI

**CI 확인 대기:** 최종 source commit의 Actions run 및 검증 step 결과를 확인한 뒤 연결한다. local 20/20만으로 independent CI 완료를 선언하지 않는다.

## 8. 남은 설계 문제

이번 단계에서도 dense read는 정확한 semantic locality를 제공하지 않는다. 더 좁은 보호 보장을 원한다면 read routing의 구조적 제약이나 별도의 admissible scope decomposition이 필요하지만, 그 제약의 학습 가능성·전이·정보 손실·비용까지 함께 정의해야 한다. 이번 pilot은 그러한 reader를 채택하거나 기존 후보를 폐기하지 않는다.

임의 operation/scope 및 새로운 source capture를 허용하는 일반 registry, trusted chronological registration, 여러 proposal의 adaptive selection, label/cluster dependence를 반영한 simultaneous uncertainty, parameter 변경 뒤 전체 재인증, unseen query coverage, 실제 비용·정보·state capacity matching이 남아 있다. fixed-probe 통과와 observed calibration 또는 causal correction을 혼동하지 않는다.

P01–P23 전체 감사, 근접 선행연구 비교와 M1–M3 exit gate 및 최종 설계 동결을 마치기 전 M4 dataset generation, fitting, held-out efficacy, pretrained LLM 실행으로 넘어가지 않는다.
