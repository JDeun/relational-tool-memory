# RTM 병렬 수학 탐색 006 — 모델 내부 지속 관계 텐서와 백본 경계

2026-11-28. 기준 commit 4315abe5259ee0609bcfed0b17f3c1ee050d833d. [원래 개념 v0.3](concept-freeze-v0.3.md), [병렬 연구](parallel-research-tracks-v0.1.md), [탐색 005](parallel-mathematical-pilot-v0.5.md)의 후속. 사용자 재확인: 최종 목표는 외부 DB/코드 기반 추론 시스템이 아니라 **기존 LLM backbone 내부의 학습 가능한 추가 관계 메모리 계층을 가진 모델**이다. 지금은 M3 수학설계 및 고정 fixture 검증이며, pretrained checkpoint 실행, 실제 fitting, M4~M6 진입 또는 모델 확정이 아니다.

## 1. 설계 대상과 백본 선택의 정정

핵심 model object는 $(\theta,\phi,M_c)$로 구분한다. $\theta$는 pretrained backbone의 초기 동결 파라미터, $\phi$는 새 학습 가능한 memory write/read/fusion/head 파라미터, $M_c$는 경험에 따라 달라지는 모델의 runtime memory state다. 한 후보의 상태 갱신은

$$
M_{c+1}=\mathcal U_\phi(M_c,e_{c+1}),\qquad
\tilde h_\ell=h_\ell+\mathcal R_\phi(h_\ell,M_c)
$$

로 나타낸다. $\tilde h_\ell$은 실제 backbone 후속 계층의 입력이어야 한다. 외장 retrieval/DB/rule engine이 만든 텍스트를 prompt에 넣는 것만으로 RTM의 모델 구조를 구현했다고 하지 않는다. B의 초기 explicit postings, finite rule/structure/replay는 논리적 참고 및 대조군이지 최종 neural B 아키텍처가 아니다. 이 작업의 Ledger와 JS Map도 provenance 및 correctness witness를 위한 참조 harness이지 production 추론 지능을 외주화한다는 결정이 아니다.

모델 내부 state와 trainable weight를 혼동하지 않는다. state는 tensor/buffer로 표현할 수 있으나 정확한 정정·철회를 위해 contributor identity, metadata 또는 sufficient contribution, 원본 관측의 replay 가능한 보존이 필요할 수 있다. 이를 checkpoint/tensor serialization 및 검증용 event stream으로 관리할 수 있다. 모든 저장을 금지한다거나 도구 실행 자체까지 LLM 내부로 옮긴다는 뜻은 아니다. 외장 RAG/DB는 필수 inference dependency가 아닌 비교군 또는 지원 인프라로 구분한다.

### 1.1 최신 공개 모델 확인 (2026-11-28)

이전 소형 Qwen3 후보를 최종 채택하지 않았다. [Qwen 공식 페이지](https://qwen.ai/home)는 2026-11-16 Qwen4-Max 공개를 확인하며, [Qwen Cloud 출시 기록](https://docs.qwencloud.com/changelog/models) 역시 해당 날짜의 서비스 출시를 확인한다. 이번 [공식 공개 가중치 목록](https://huggingface.co/Qwen/models) 및 Qwen4 Base 검색에서는 소형 Qwen4-Base checkpoint를 확인하지 못했다. 부재를 전체 미래 출시/접근 가능성의 증명으로 해석하지 않는다. hosted API만으로 내부 레이어 주입과 학습 검증을 할 수는 없다.

| 후보 | 현재 검토 상태 |
| --- | --- |
| Qwen4-Max | 최신 세대, 공개된 수정 가능한 소형 base checkpoint와 학습 접근성이 확인되면 우선 검토 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 공개 post-trained checkpoint. 27B language model, H=5120, 64 layers. 확장 비교 후보, base-pretrained-only라고 하지 않음 |
| [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | 공개 pretrained-only로 설명된 checkpoint, Apache-2.0, H=1024/24 layers, gated DeltaNet과 attention의 hybrid architecture. 소형 후보에 추가 |
| Qwen3-0.6B-Base / SmolLM2 | 단순 구조 및 cross-family smoke/control, 최신성 때문에 주력으로 고정하지 않음 |

실제 M6 시작 전 공개 가중치/라이선스, 수정 가능한 forward/backward code, 모델 revision/tokenizer, hardware/precision, baseline retention/도구 성능, cost를 다시 확인해 A/B가 공유하는 backbone을 선택한다. hybrid backbone은 attention KV뿐 아니라 recurrent state의 revision dependency도 따로 감사해야 한다. 기존 [탐색 005](parallel-mathematical-pilot-v0.5.md) 수식의 shape count 및 결과는 역사적 기록으로 보존한다.

## 2. B-010 / T31 — 지속적 학습 가능 latent relation tensor

A의 pair-specific query-conditioned assignment를 변경하지 않는다. B의 새 neural 후보에서는 기존 36 pair 슬롯 대신 동일 수의 **exchangeable learned latent prototypes**를 사용한다. 고정 36 슬롯은 첫 수학 후보의 capacity이며, 새로운 구조 발견 및 slot birth/split/merge/retire의 학습 규칙을 확정하지 않는다.

A와 동일 9개 categorical features, embedding width 8, feature/mask width 81, standalone hidden 64, memory width 32, 26 latent value coordinates, 5 observed outcome classes 및 missing channel을 사용한다. 기존 A의 parameter layout을 그대로 재사용하며 V_j=4에서 **19,002 trainable parameters**다. backbone을 로드하지 않았다. 고정 source row의 encoded x_i와 value u_i, key k_i를 기존 A와 같은 방식으로 계산한다.

$$
k_i=\tanh(W_k x_i+b_k),\quad
u_i=[o_i;\tanh(W_u[x_i;o_i]+b_u)],
$$

$$
c_r=\tanh C_r,\quad k_r=\tanh(W_c c_r+b_c),\quad
\gamma_r=1+\sigma(\eta_r).
$$

**B write**: 미래 query와 무관하게 source key와 learned slot key의 거리를 사용한다.

$$
b_{ri}=\frac1P\exp[-\gamma_r\|k_i-k_r\|_2^2/d_m],
$$

$$
F_{rg}=\frac1{k_g}\sum_{i\in G_g}b_{ri}(u_i,1),\qquad
(S_r,n_r)=\sum_g F_{rg}.
$$

여기서 $P=36$, $d_m=32$, $k_g$는 이번 **고정 admitted cohort**의 group size다. known/missing/OOV mask는 source feature에 포함된다. A의 각 pair hard mask와 달리 B의 latent prototype에는 pair의 고정 의미를 부여하지 않는다. missing source feature를 포함한 assignment를 허용하지만 알려진 변수/원인으로 해석하지 않는다. outcome은 value에 들어가고 assignment의 입력 key에는 들어가지 않는다. $0<b_{ri}\le1/P$ (유한 real input), $\|S_r\|_\infty\le n_r\le G/P$, $\sum_r n_r\le G$. 이유는 각 $u_i$ coordinate의 절대값이 1 이하이고 각 group의 가중치 합은 1이기 때문이다. 따라서 relation state $K_c=(S_r,n_r)_{r=1}^P$는 **36×33=1,188 coordinates**로 구성할 수 있다.

**B read**는 A의 query key, E branch, relation slot value/readout, residual fusion 및 5-class head와 동일한 계산을 사용한다.

$$
z_r=[S_r/(n_r+\epsilon);\log(1+n_r)],
\quad v_r=\tanh(W_R[c_r;z_r]+b_R),
$$

$$
\alpha_r=n_r\exp(k_q^\top k_r/\sqrt{d_m}),
\quad m_R=\frac{\sum_r\alpha_r v_r}{\epsilon+\sum_r\alpha_r}.
$$

E memory는 같은 raw evidence의 encoded $k_i,u_i$를 사용한 기존 query-dependent read다. B의 reader는 relation state가 이미 준비된 경우 source-to-slot assignment를 다시 계산할 필요가 없는 수학적 분해를 제공한다. 현재 reference의 전체 evidence validation 및 group aggregation 비용을 없애지는 않았다. A와 B의 19,002 count 일치는 hardware FLOP equality 또는 B의 expressive superiority를 의미하지 않는다.

## 3. B-011 / T32 — 실제 pre-query tensor publication, replay 및 정보 경계

수식은 고정 $\phi$, fixed cohort에서 query-independent다. 실제 reference는 [MathLedger](mathematical-admission-v0.2.md)의 사전 등록된 descriptor/manifest/vocab 및 active valid train observation을 통해 cutoff c의 source cohort를 결정한다. q를 input으로 받지 않는 publish()가 encoded E rows 및 group tensor contributions와 총 $K_c$를 생성한다. publication은 frozen parameter contents, vocabulary 및 source descriptor와 연결되며 이전 publication을 보존한다.

새 evidence 또는 정정이 생기면 group의 canonical revision/feature/outcome/member fingerprint를 비교하고 changed group의 **전체** $F_{rg}$를 다시 계산한다. unchanged group contribution은 재사용한다. 전체 K는 동일한 group order의 새 deterministic float64 합으로 재구성한다(이전 rounded total에 장기 subtract를 반복하지 않음).

**T32**: $\phi$와 group contents가 같으면 writeGroup의 모든 operation/shape/order가 같고 결과가 동일하다. 새/변경 그룹을 새 contents로 계산하고 제거된 group을 제외하면 fresh full write와 group contribution이 동일하다. 같은 group order로 합하면 relation state도 동일하다. 따라서 fixed implementation/runtime에서 동일 query/read contract라면 prediction도 동일하다. 이는 exact real/transcendental 전체 precision 증명이 아니며 실제 speedup은 측정하지 않았다. reference의 full cohort scan, group fingerprint, group state 및 immutable publication 저장, read eligibility check 비용을 기록해야 한다.

중요한 제한: 일반 A_q는 query에 따라 eligibility 및 group denominator가 달라진다. 하나의 고정 cohort tensor에 부적격 contributor가 포함되어 있을 수 있다. 이번 B reader는 pre-capture publication의 row revision, feature, outcome, group을 실제 query-time active cohort 및 **공통 MathLedger A_q 전체**와 대조한다. 정확히 일치하지 않으면 structural read를 거부하고 prior diagnostic을 반환한다. 부적격 그룹이 일부 포함된 state를 그대로 쓰거나 일부 evidence를 숨겨 A/B를 비교하지 않는다. 미래 상태로 과거 query를 읽지 않는다. cohort가 유효기간 만료 시 바뀌면 재공표한다. not-ready query의 memory-off 처리는 기존 방식과 같다. structurallyAdmissible flag는 완전한 G06 판단 수락이 아니다. broad arbitrary cohort에 대한 분해 가능한 state, per-scope sufficient statistics와 안전한 subset/read는 다음 설계 대상이다.

실제 6개 historical publication에서 fixed φ의 cached/fresh full write를 대조했다. 각 1,188 coordinate, 총 7,128 coordinates가 동일했다. 캐시 read와 recompute neural forward의 예측 최대 discrepancy는 0이었다.

| cutoff | 재사용 groups | 계산 groups | 제거 groups |
| ---: | ---: | ---: | ---: |
| 17 | 0 | 2 | 0 |
| 18 | 2 | 0 | 0 |
| 20 | 1 | 1 | 0 |
| 22 | 2 | 1 | 0 |
| 24 | 1 | 1 | 1 |
| 26 | 1 | 0 | 1 |

서로 다른 query에서도 같은 pre-query relation state가 유지됐고, CORRECT/ADD/group move/RETRACT 후 state와 prediction을 재계산했다. 과거 publication의 prediction은 불변이었다. 동일 두 common rows의 A/B paired inference에서 fixed parameter의 B 정정 전후 max probability change=0.000011734840043103878. 이는 sensitivity만의 검증이다. 학습/정확도/일반화/원인 추론을 검증하지 않는다.

## 4. B-012 / T33 — write/read gradient 및 구조의 비식별성

fitting 시에는 current phi로 write graph를 다시 구성해 read를 연결한다. cached state를 detach한 inference와 training gradient를 혼동하지 않는다. 고정 cohort/mask/group semantics에서 전체 write→read→outcome NLL 경로는 differentiable이다. 기존 VectorTape primitive를 재사용해 새 graph의 모든 gradient를 계산하고, 각 12 parameter blocks의 nonzero coordinate 하나를 central finite difference(h=1e-5)와 대조했다. 4개의 full-vector direction도 대조했다.

| 검증 | 결과 |
| --- | ---: |
| finite difference coordinates | 12 |
| max absolute discrepancy | 2.5143998306511282e-11 |
| directional checks | 4 |
| max absolute discrepancy | 2.2743879696252023e-11 |

이는 선택한 fixture의 미분 경로 검증이지 모든 gradient의 독립 AD 비교, 학습 수렴 또는 semantic relation의 식별 증명이 아니다.

**T33**: B의 모든 slot 관련 parameters $(C_r,\eta_r)$와 state slot index를 동시에 permutation하면 source assignment/state/read values가 같은 순열로 바뀐다. relation read의 slot sum은 permutation invariant이므로 실수에서 최종 p가 같다. 즉 특정 slot 번호가 유일한 의미를 가진다고 식별할 수 없다. 실제 reversal fixture의 p discrepancy=2.7755575615628914e-17, reordered state discrepancy=0. Learned slot은 관계의 후보 표현이며 자동으로 이름/인과/구조를 얻지 않는다. slot collapse, redundancy, structure selection 및 관계별 provenance/readout를 검증해야 한다.

또한 총 compressed state만으로 특정 contributor를 제거할 수 없는 일반 반례를 보존한다. 같은 합 1을 갖는 (r=1,s=0)과 (r=0,s=1)에서 r을 제거하면 각각 0과 1이다. group denominator가 달라지는 경우도 포함된다. 따라서 raw event 또는 contributor/group sufficient state의 보존/재생 없이 arbitrary exact retraction을 보장할 수 없다. 이는 내부 memory state를 갖는 목표와 양립하지만 fixed-size state 하나에 모든 정확한 역사 정보를 담는다는 주장은 금지한다.

## 5. P17 dependence 및 원래 가설의 상태

완전히 동일한 row를 같은 group 안에 반복하면 평균 contribution과 E/R read가 동일했다. 같은 row를 다른 group ID로 분리하면 total latent slot mass가 정확히 2배가 되었다. 이는 B의 neural write가 group replication invariant일 수 있지만, group ID 자체로 진정한 독립성/정보량을 추정하지 못함을 재확인한다. 다음 P17 설계에서는 conditional information, redundancy, source reliability의 가정을 명시하고 두 트랙의 weighting/revision에 연결한다.

Track B의 explicit grammar/structure repair를 폐기하지 않는다. 이는 구조 변경 및 근거의 논리 contract이며 새 neural latent state와 동일한 기능이라고 간주하지 않는다. B neural candidate는 아직 고정 capacity/latent slots로 P15/P16의 autonomous hypothesis/structural discovery를 구현하지 않는다. 이후 explicit structure의 학습 가능한 tensor 표현, neural slot lifecycle 및 hybrid internal module을 비교하고, E/R 상보성·B의 arbitrary admission·parameter/structure dependencies·information weighting·G06 gate·LLM retention·cost를 종합한다. A 역시 기존 R-specific training 효용과 freeze 검토가 남는다.

## 6. 검증 기록

[실행 코드](../research/reference/math-parallel-pilot-v0.6.mjs), [V8 결과](../research/results/math-parallel-pilot-v0.6.json). 최종 8/8 fixed mathematical fixtures; 6 full replay states, 7,128 coordinate comparisons, 12 block finite differences 및 4 directions. 이전 A/B symbolic/bridge 결과와 원래 개념을 유지했다. Node CI 후속 확인. 이번에는 실제 pretrained backbone을 로드하거나 새로운 parameter를 학습하지 않았다. **두 설계 미동결, M3 진행 중; M4/M5/M6 시작 금지.**


## 독립 Node CI 확인

[GitHub Actions run 46125194040](https://github.com/JDeun/relational-tool-memory/actions/runs/46125194040), commit `fed156da5effe54b3e288a5d9db247c8832f4784`, job `140918136458`: completed/success. 기존 17개 및 신규 Parallel model-internal persistent neural memory를 포함한 18개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.6-ci.json). 수학 fixture의 독립 실행 확인이며 실제 LLM 로딩, fitting, 동적 구조 발견, 효용, runtime 비용 우위 또는 M3 완료의 증거는 아니다.
