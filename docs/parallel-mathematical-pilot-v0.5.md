# RTM 병렬 수학 탐색 005 — 동결 백본, 학습 가능한 관계 메모리 결합 및 정보량

2026-11-28. 기준 commit ab89e8455a8ae37bcb66971ec8581af450235be2. [개념 v0.3](concept-freeze-v0.3.md) P01/P13/P14/P17/P23, [수학 v0.2](mathematical-design-v0.2.md) §5–7, [병렬 연구](parallel-research-tracks-v0.1.md)의 후속. 사용자 질문에 따라 이번에는 기존 예정된 정보량/의존성 연구와 함께 공통 백본 결합의 수학 계약을 우선 감사한다. M3의 수학 fixture이며 M4~M6 진입, LLM 다운로드·실행·학습, 최종 모델 선정 또는 동결이 아니다.

## 1. 연구 경계와 학습 대상

원래 개념은 기존 언어/일반 지식을 활용하고 E/R의 경험 및 지식 갱신 구조를 결합한다. 사전학습 LLM 동결과 한 레이어의 trainable adapter는 초기 후보이지 원문에서 확정한 모든 세부 구현이 아니다. 전체 LLM pretraining은 초기 연구 범위 밖이다. 모델을 새로 학습한다는 말은 (i) 작은 standalone memory encoder/readout의 fitting, (ii) 사전학습 모델의 frozen backbone 위에 새 memory branch의 fitting, (iii) 전체 LM pretraining을 구분한다. 현재는 (i)도 실제 학습하지 않은 M3 mathematical witness 단계다.

LoRA는 frozen pretrained matrix W에 BA 형태의 trainable low-rank update를 적용하는 parameter adaptation 기법이다([Hu et al., 2021](https://arxiv.org/abs/2106.09685), 공식 초록 확인). RTM의 핵심은 추가 layer라는 사실이나 gate가 아니다. 학습 parameter φ와 배포 중 가변 evidence/knowledge state E_c,K_c를 구분하고, observation 수정/철회와 예측·계보 계약을 유지하는 연구 가설이다. 고정 learned weight에 대한 LoRA만으로 이 계약을 자동 충족하지 않는다. LoRA 또는 ordinary residual adapter는 matched control이며, 필요할 때 RTM과 병용하는 별도 비교군도 가능하다. 그 경우 parameter adaptation과 runtime memory 변화의 효과를 독립적으로 측정한다.

Engram의 n-gram conditional lookup은 연구 착안 및 비교 후보이지 필수 backbone architecture가 아니다([Cheng et al., 2026](https://arxiv.org/abs/2601.07372), 공식 초록; 이전 [정적 방법/코드 감사](prior-art-audit-v0.1.md)). 도구 ID/token n-gram equality와 기능 조건의 equivalence는 다르다. n-gram은 공개 이름/설명에 대한 lexical/addressing baseline으로 별도 비교할 수 있지만 원래 P09 기능 전이의 필요조건으로 가정하지 않는다. 이 감사에서 Engram 전체 모델을 재현한 것은 아니다.

## 2. M6의 provisional backbone shortlist (지금 다운로드하지 않음)

공식 Hugging Face model card/config의 공개 checkpoint, Apache-2.0 표기, dense causal LM 및 hidden width를 확인했다(2026-11-28). 비교 대상이 최신이라는 주장, benchmark 순위 또는 실제 가용 메모리/학습 속도 측정이 아니다.

| checkpoint | hidden H | layers | 역할 | 공식 출처 |
| --- | ---: | ---: | --- | --- |
| Qwen/Qwen3-0.6B-Base | 1024 | 28 | 첫 결합 smoke/identity/gradient 검증 후보 | [card](https://huggingface.co/Qwen/Qwen3-0.6B-Base), [config](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json) |
| Qwen/Qwen3-1.7B-Base | 2048 | 28 | 같은 계열의 규모 검증 후보 | [card](https://huggingface.co/Qwen/Qwen3-1.7B-Base), [config](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/main/config.json) |
| HuggingFaceTB/SmolLM2-360M | 960 | 32 | Llama architecture의 cross-family control, 영어 중심 | [card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), [config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/main/config.json) |

Base checkpoint를 초기 representation 검증의 후보로 두며 instruction/tool-calling 성능을 자동 보장하지 않는다. M6에서 같은 family의 instruct checkpoint 및 tool-call formatting control도 별도로 비교한다. 모델 선정 전 actual checkpoint commit/hash, tokenizer, software version, dtype, hardware, prompt/decision-token policy, baseline 성능 floor 및 resource budget을 고정해야 한다. 현재 table은 후보 선택이지 artifact freeze가 아니다. 동일 A/B 비교 안에서는 동일 backbone 및 tokenizer를 사용한다. LLM inference API만으로 hidden-layer injection이나 gradient 검증을 대신하지 않는다.

순서: M1–M3 동결 → M4 LLM 없는 memory-only 반증 → M5 작은 neural memory fitting → M6 frozen-backbone 통합 → M7 독립 holdout. LoRA/Engram/텍스트 메모리/일반 pooling은 같은 정보 및 matched resource 조건에서 대조한다. 초기 backbone은 N-gram 없이 dense Transformer로 충분하다. M4 반증 결과를 대형 LLM으로 덮지 않는다.

## 3. AB-003 / T28 — 공통 residual interface와 trainable parameter 수

동일 fixed token prefix x와 layer l의 pre-injection decision-token hidden h∈R^H, bounded memory read m∈[-1,1]^64인 초기 bridge를 생각한다. A는 기존 E/R 32+32 read. B는 persistent state K의 decoder가 같은 interface를 제공할 가능성을 검토한다. 이번 B fixture는 A의 E read를 공유하고 실제 B finite-rule mixture 5 probability와 27 zero padding을 사용한 diagnostic mapping일 뿐이다. B의 최종 latent/hybrid encoder, parameter budget 또는 A/B 공정 성능 비교로 해석하지 않는다.

$$
\tilde h=
\begin{cases}
h,&\delta=0,\\
h+\sigma(w_g^\top[h;m]+b_g)W_om,&\delta=1.
\end{cases}
$$

δ는 메모리 사용 허가/정보 적격성 gate이다. confidence에 의한 최종 행동 기권과 구분한다. δ=0이면 memory callback 자체를 호출하지 않고 h를 그대로 반환한다. 0×invalid/NaN으로 우회를 구현하지 않는다. 원래 동결 suffix F_θ와 같은 prefix, token 위치, masking, dtype, execution mode, cache state를 사용한다면 disabled 경로는 같은 hidden/output을 준다. 실제 Transformer의 bytewise identity는 향후 M6 구현에서 재검증해야 한다.

A의 standalone 수학 v0.2 parameter table에서 W_h,b_h를 제거하고 H 의존 W_q, gate, W_o, W_y를 대체하면

$$
d_\phi(H,V)=6938+102H+8\sum_{j=1}^9V_j.
$$

| checkpoint width | 현재 A 수식의 예상 trainable count (V_j=4) |
| ---: | ---: |
| 960 | 105,146 |
| 1024 | 111,674 |
| 2048 | 216,122 |

이는 기존 A의 모든 해당 encoder/readout 및 5-way outcome head 포함, frozen backbone 제외, 하나의 bridge라는 조건에서 산출한 shape count이다. B encoder, LoRA, 추가 bridge, 새로운 text encoder, LM-head adaptation, vocabulary 증가 또는 다른 구조의 parameter를 포함하지 않는다. runtime episode archive/관계 저장량, optimizer activation memory, frozen suffix backward FLOPs와도 다르다. 작은 trainable count가 작은 GPU memory 또는 빠른 학습을 보장하지 않는다. 기존 standalone 19,002 parameter에서 H=64의 W_h,b_h 5,248개를 빼는 검사 및 nonuniform vocabulary formula 검증을 포함했다.

## 4. AB-004 / T29 — retention 조건과 frozen suffix의 gradient

$\Delta h=gW_om$이면

$$
\|\Delta h\|_2\le g\|W_o\|_2\|m\|_2\le8\|W_o\|_F.
$$

동결 downstream의 logits를 z, z'=z+d라고 하자. $p=\operatorname{softmax}(z)$, $q=\operatorname{softmax}(z+d)$이면

$$
D_{\rm KL}(p\|q)=\log\mathbb E_{Y\sim p}[\exp(d_Y)]-\mathbb E_{Y\sim p}[d_Y]
\le\frac{(\max d-\min d)^2}{8}.
$$

마지막 부등식은 bounded variable의 Hoeffding lemma를 적용한 것이다. 실제 suffix가 hidden perturbation에 대해 L-Lipschitz라는 별도 가정 하에서는 logit range를 추가 제한할 수 있으나 이 작업은 전체 Transformer L을 증명하지 않는다. 원래 P01의 보존 조건은 **disabled exact identity와 active irrelevant-memory retention**을 분리한다. active branch는 frozen parameter를 그대로 두더라도 기존 LM 출력을 바꿀 수 있다. toy frozen suffix에 큰 residual을 주면 KL 및 확률이 달라지는 반례를 확인했다.

frozen은 θ에 gradient/update를 저장하지 않는다는 뜻이지 suffix를 detach하거나 no_grad로 실행한다는 뜻이 아니다. loss의 upstream trainable φ에 대한 derivative는 chain rule로

$$
\nabla_\phi L=J_{\tilde h,\phi}^{\top}J_{F_\theta,\tilde h}^{\top}\nabla_z L
$$

이다. 뒤쪽 frozen suffix를 detach하면 이 path가 차단된다. toy tanh + fixed linear suffix에서 실제 A/B fixture read에 대한 W_o 선택 좌표 80개의 analytic derivative를 central finite differences와 대조했다. 최대 절대차 1.814065564431644e-11. 40 active residual/KL 사례를 확인했고 max observed KL/bound ratio=0.7238983112164356. 0이 아닌 gradient 및 suffix parameter 불변을 확인했다. pretrained Transformer의 전체 backward나 학습 수렴을 증명한 것은 아니다.

M6 후보 loss는 기존 outcome objective와 무관/empty memory에 대한 retention KL을 별도 항으로 정의한다. empty memory identity는 trivial control이므로 active irrelevant/conflicting memory, normal language evaluation, tool selection accuracy, token cost, latency 및 selective risk도 검증해야 한다. λ_keep 및 layer index는 validation 전에 동결할 후보이며 지금 선택하지 않았다. 초기 비교에서는 단일 middle-layer decision-token injection을 검토하되 early/late layer도 별도 사전등록 비교군으로 둔다.

## 5. AB-005 / T30 — memory revision과 autoregressive cache

동일 prefix라도 과거 token의 hidden에 주입한 memory/version이 바뀌면 그 token 이후 layer/cache 값은 일반적으로 달라진다. 예전 KV cache를 그대로 이어 사용하는 것이 새 memory로 전체 prefix를 재생한 결과와 같다고 가정할 수 없다. 둘 중 하나를 명시해야 한다.

- 단일 generation 동안 immutable memory epoch를 고정한다. 새 관측/정정은 다음 명시적 query/decision에서만 사용.
- 새 epoch가 과거 injected token의 의미를 바꾸면 영향받은 layer/token부터 재계산하거나 안전하게 전체 prefix를 재생.

cache identity는 model/checkpoint/config/tokenizer, prefix/position/mask, dtype, injection location/policy, parameter version 및 memory snapshot의 **실제 내용**을 구분해야 한다. 이름뿐인 memory epoch를 신뢰하지 않는다. 과거 prediction publication은 원래 snapshot/epoch로 유지한다. 운영 cache layout 및 fine-grained invalidation 범위는 미정.

toy causal recurrence h_t=tanh(.7h_{t-1}+x_t+d_t)에서 injection을 바꾸어 확인: unaffected initial state는 같으나 subsequent state가 바뀐다. stale continuation=0.7741434225483341, full rebuild=0.5435318545392261, absolute difference=0.23061156800910798. memory epoch가 같아도 injection content가 다르면 cache identity 불일치로 거부했다. rebuilt continuation은 full recurrence와 일치했다. **이는 Transformer KV cache 구현이나 성능 시험이 아니라 causal dependency의 구성적 반례**이다.

## 6. 공통 P17: 정보량의 첫 반례

경험의 중요성을 단순 surprisal로 정의하면 모든 경쟁 가설에서 동일하게 드문 결과도 가설 구분에 유용하다고 과대평가한다. 사전에 선언된 predictive hypothesis mixture에서 조건부 기대 정보량은

$$
I(H;Y\mid q,K)=\sum_h\omega_h D_{\mathrm{KL}}(p_h(\cdot\mid q)\|\sum_k\omega_kp_k(\cdot\mid q)).
$$

이는 탐색 003의 disagreement를 정보이론적 관점에서 해석한 것이다. 두 equally weighted binary predictive hypotheses가 rare event에 동일 .01을 주면 surprisal=4.605170185988091 nats이지만 I=0. .9와 .1로 다르게 예측하면 I=0.3680642071684971 nats. 즉 드문 사건의 횟수/놀라움과 competing hypotheses를 구분하는 기대 정보량은 다르다. 이 식은 선언한 predictive joint law에 대한 expectation이며 특정 관측의 실현된 정보량, causal validity, group independence 또는 신뢰도를 자동 보장하지 않는다. model misspecification 시 0 disagreement가 틀릴 수 있음은 탐색 003의 반례대로다. A의 관계 memory importance와 B의 competing hypothesis weighting에 적용하는 구체 규칙, redundancy/conditional dependence 및 correction contract는 다음 설계 대상으로 유지한다.

## 7. 기록 및 결론

[코드](../research/reference/math-parallel-pilot-v0.5.mjs), [결과](../research/results/math-parallel-pilot-v0.5.json). 기존 모듈의 함수 본체 변경 없이 actual A/B read를 재사용하고 bounded connector, toy frozen suffix 및 toy recurrence를 실행했다. 첫 8/8 후 cache actual injection content 및 nonuniform vocabulary 경계를 강화해 최종 9/9 V8. Node CI 별도 확인. 실제 pretrained checkpoint 파일/hidden/LLM training을 실행하지 않았다. 두 후보 미동결, M4~M6 차단 유지. B의 독립 representation, 전체 P17 dependence, P15/P16, source and structure lineage, A의 relation learning, common integration/freeze, prior-art audit가 남는다.


## 독립 Node CI 확인

[GitHub Actions run 46124472845](https://github.com/JDeun/relational-tool-memory/actions/runs/46124472845), commit `dfabfae90d9be4f31d7ae4e50686fb42cbcda520`, job `140915903216`: completed/success. 기존 16개 및 신규 Parallel frozen-backbone bridge and information witnesses를 포함한 17개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.5-ci.json). 수학 fixture의 독립 실행 확인이며 실제 checkpoint 로딩, LLM 학습, 성능 우위, 전체 P17 해결 또는 M3 완료의 증거는 아니다.
