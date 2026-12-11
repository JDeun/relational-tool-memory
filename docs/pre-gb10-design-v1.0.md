# Relational Tool Memory v1.0 · GB10 전 최종 설계

2026-12-09. 이 문서는 첫 재현 실험에 적용할 개념·논리·물리·수학 명세다. [원래 개념 v0.3](concept-freeze-v0.3.md)의 장기 연구 질문과 이전 A/B 증거를 보존한다. 판정 및 출처는 [설계 검증 장부](pre-gb10-verification-v1.0.md)에 있다.

이 문서의 구조도는 초기 동결 기준선을 그린다. 이후 채택한 Qwen3.5 어댑터의 11번 층 결합과 원인 가설 검증 경로는 후속 설계에서 확인할 수 있다. [현행 내부 어댑터](observed-relation-design.md#데이터와-모델-경로) · [현행 자율 관계 기억 구조도](autonomous-relation-memory.md#구조)

## 아키텍처 설계도

![RTM v1.0 구조도. 서명된 도구 기록에서 읽은 경험 32차원과 관계 기억 32차원이 독립 예측기와 Qwen의 13번 레이어 뒤 어댑터로 들어간다.](figures/rtm-v1-architecture.svg)

왼쪽은 Track B의 기억과 5개 결과를 예측하는 독립 경로다. 오른쪽의 어댑터는 같은 64차원 기억을 받아 동결 LLM의 마지막 prefix 토큰에 가산한다. 레이어 번호는 0부터 센다. [SVG 원본](figures/rtm-v1-architecture.svg) · [그림 형식 참고](https://sebastianraschka.com/llm-architecture-gallery/)

## 1. 설계 선택과 연구 질문

**주 설계는 Track B의 지속 관계 기억 어댑터다.** 공통 입력에서 경험 저장 E와 질의 독립 관계 상태 K를 분리한다. 원본 관측을 정정하면 동결된 가중치와 당시의 공개 입력 아래에서 영향받는 상태를 다시 계산한다. **Track A의 질의 조건부 pair 기억은 필수 대조군**이다. 동일 정보에서 K의 지속 상태와 버전 저장이 변화 복구, 전이 및 비용에 주는 효과를 판별할 수 있다.

같은 원본과 예산을 사용하는 통계, 텍스트 및 일반 신경망 비교군에 대해 예측 증분과 정정 후 회복을 분리해 평가한다. 신규성·성능·최종 배포 가능 여부는 이 설계 동결에서 주장하지 않는다.

## 2. 논리와 정보 경계

| 객체 | 고정 계약 |
| --- | --- |
| 명세·캡처 | 도구/버전/환경/기능, 공개 descriptor, 행동 전 컨텍스트, 정책·어휘·prior 참조와 기록 순번을 고정한다. 이름·원본 ID·시간·정답은 모델의 category 입력에서 제외한다. |
| 관측 | `OK`, `INPUT_REJECTED`, `AUTH_REJECTED`, `TRANSPORT_ERROR`, `OTHER_ERROR`의 순서를 고정한다. 미관측은 null이다. LLM judge, assessment, 보상 및 가설은 이 필드에 쓸 수 없다. |
| 출처 | 신뢰 레지스트리가 수집기 ID, Ed25519 공개키, 허용 namespace와 연산을 할당한다. 수집 시 릴리스에 묶인 canonical body의 서명을 검증한다. `recordedAt`과 순번은 단일 기록자가 부여한다. 오프라인 복구에서는 정규 명령을 재생해 receipt와 신뢰된 head digest를 검증한다. 키는 기록의 출처를 증명한다. 관측 자체의 진위는 실험 환경이 제공한다. |
| 정정·철회 | `ADD`는 새 경험, `CORRECT`는 동일 원본의 새 revision, `RETRACT`는 현재 활성 revision의 종료다. 기존 원시 본문과 과거 질의는 보존한다. 같은 receipt의 동일 재시도는 새 사건을 만들지 않는다. |
| 격리 | query의 prefix와 기록 당시의 유효 구간에서 공통 eligible view를 만든다. 교차 버전·환경·금지된 전이·자기 label·같은 의존 그룹은 제외한다. 사전 동결한 훈련 지원 이외의 타 holdout 그룹 label은 사용할 수 없다. |
| 정책 | 분포 예측은 목표와 무관하다. 행동 선택은 동일 분포에 사전 고정 utility를 별도로 적용한다. 정보 불충분 또는 저신뢰이면 기권한다. |

서명, 최초 분할 패밀리, 독립 reset, 원본 digest와 모형별 공통 입력은 [freeze-input](../research/reference/freeze-input-v1.mjs)이 검사한다. [원래 입장·시간·어휘 검사](mathematical-admission-v0.2.md) 및 [일회성 기록과 복구](parallel-mathematical-pilot-v0.15.md)를 유지한다.

## 3. 모형과 연산

9개 공개 필드의 category는 각각 missing 0, OOV 1, 훈련 사전으로 정한 두 값 2·3이다. 임베딩은 필드별 8차원, feature는 마스크를 합쳐 81차원, query hidden 64차원, key/value 각 32차원, 결과 5개다. 결과 one-hot 6개와 26개 제한된 latent 좌표가 value를 구성한다. 지원 cap 256, 관계 슬롯 cap 36, 학습 파라미터 box `[-5,5]`, prior 각 성분 최소 `0.01`, smoothing `ε=0.25`, head 혼합 `κ=0.01`이다.

의존 그룹은 환경 상태를 공유하는 retry를 함께 묶는다. 동결 V1에서는 각 행의 질량을 같은 활성 그룹 내 개수의 역수로 둔다. 그룹의 최대 질량은 1이다. 정보량과 선언 신뢰도를 다르게 가중하는 보충안은 별도 비교 후보로 둔다.

- **E 읽기.** eligible row의 key와 value를 저장하고 query key와 내적으로 찾는다. 각 value 가중치는 `wᵢ exp(kq·ki/√32)`다. numerator를 가중치 합에 ε를 더한 값으로 정규화한다.
- **B 쓰기.** 현재 eligible revision을 이전 순번에서부터 시간순으로 replay한다. 완전한 공개 입력을 가진 양의 질량 행만 관계 멤버가 되고, 각각 하나의 slot에 배정한다. 기존 active slot이 공집합이면 퇴역한다. 가입 .02, split .08, merge .005, 최소 분리 질량 .1, 참조 tie margin 1e-12를 적용한다. cap에 도달하면 새 슬롯 대신 가장 가까운 기존 ID에 배정하고 거부 건수를 남긴다. 한 전이에 split·merge 각 최대 한 번과 단조 ID를 사용한다. [구조·수치·반례](parallel-mathematical-pilot-v0.8.md).
- **B 관계 상태.** 슬롯별 centroid는 멤버 임베딩의 질량 가중 평균이다. 공유 파라미터에서 `c=tanh(centroid+tanh(slot₀))`, `k_slot=tanh(Wc·c+b_c)`, `γ=1+sigmoid(scale₀)`를 얻는다. 멤버별 `aᵢ=wᵢ exp(−γ‖kᵢ−k_slot‖²/32)`로 `S=Σaᵢuᵢ`, `n=Σaᵢ`를 저장한다. inactive slot의 질량은 0이다. 슬롯 value는 `[c, S/(n+ε), ln(1+n)]`에서 계산한다. read의 슬롯 가중치는 `n exp(kq·k_slot/√32)`다. 동일한 ε를 사용해 R 읽기를 정규화한다. E와 R을 연결한 64차원 결과를 gated residual에 넣는다.
- **A 읽기.** 9개 필드 조합의 36개 고정 pair kernel로 같은 support에서 query별 관계 집계를 한다. B와 동일한 분할·결과·공통 가중치·헤드 및 목적을 사용한다. [A 수식](mathematical-design-v0.2.md#4-개별-경험-e와-관계-패턴-r).
- **형태와 배포 경계.** A·B 모두 19,002개 binary64 좌표를 할당한다. B의 315개 미사용 slot/scale 좌표는 0으로 고정하므로 구조상 활성 좌표는 18,687개다. 논리 슬롯 ID와 학습 파라미터 주소는 구별된다.
- **학습.** 동일 동결 train-support와 query를 사용해 그룹 균등 NLL과 `10⁻⁴‖θ‖²/(2·19002)`를 최소화한다. 누락된 target은 전체 그룹 크기에 들어가고 NLL 분자에서 빠지며, 알려진 target 질량으로 나눈다. B의 discrete membership은 각 seed의 초기 anchor에서 생성해 optimizer 실행 전체에서 고정한다. 미분은 고정 membership 내부의 순전파에 적용한다. 배포 중 구조 갱신은 고정된 encoder의 결과이며 가중치 학습이나 unlearning으로 처리하지 않는다. [역미분](mathematical-optimization-v0.2.md) · [B 목적·예산](../research/reference/freeze-budget-v1.mjs).

## 4. 물리 저장·수치·복구

- 한 evaluation group은 동결 support 스냅샷을 공유하고 자신의 관측 타임라인만 전진시킨다. 각 타임라인은 단일 writer, 사건 2,048개, 서명 body 64KiB, 협의된 그룹 호출 32회 및 구조 게시 256회를 상한으로 둔다. 활성 요구에 맞는 state만 재사용하고 메모리가 다 차면 추가 학습 또는 숨은 수집으로 채우지 않는다. raw log, 모델 artifact, 파생 tensor, 게시, holdout receipt에 각각 버전과 digest를 부여한다.
- POSIX 같은 볼륨에서 파일과 디렉터리를 동기화하고 배타적 설치에 성공한 후 조회에 노출한다. 정규 명령을 저장하고 원래 API로 재생해 receipt와 인증된 head를 되살린다. 파생 state의 재사용 키에 원본 prefix의 내용, cutoff, 적격 scope와 정책, 가중치, 어휘, 수치 실행 환경을 포함한다. 프로토콜은 하드웨어 장애 후 응답 모호성을 최종 파일·신뢰 head 대조로 처리한다.
- B baseline은 projected ordered replay로 완전한 현재 cohort를 만든다. 별도의 점수 판정을 거친 병합은 trial 한 건당 하나만 게시한다. 수락된 후보의 complete-prefix 조회가 어긋나면 게시 예측을 무효화한다. 유효한 baseline publication이 없거나 범위가 달라지면 prior와 기권으로 돌아간다. 과거 접수 질의는 원래 cutoff에서 계속 조회한다. 다중 writer 및 반복 게시를 한 epoch 안에서 합성하는 기능은 향후 설계로 둔다.
- 밀집 B 파생 배열의 최대 payload는 슬롯 center 8, key 32, gamma 1, S 32, n 1의 36개와 E의 key 32, value 32, weight 1의 256개를 binary64로 저장할 때 154,432바이트다. 가중치는 152,016바이트다. ID·정책·출처·원본 로그·인덱스·allocator·역전파는 별도 계수한다. 체크포인트가 커지면 파생 상태는 폐기 가능한 캐시로 취급해 인증된 원본에서 재생한다.
- A exact-dyadic coherent replay와 B의 **고정 정렬·수치 환경에서의 재생**을 구분한다. 각 B 슬롯의 n은 전체 row 질량 이하, S의 각 절댓값은 n 이하다. E/R의 분모는 ε 이상이고 각 정규 value 성분은 절댓값 1 이하다. bounded feature와 파라미터 box에서 stand-alone residual hidden의 절댓값은 321 이하, logits의 절댓값은 102,730 미만이다. softmax의 최대값 제거로 지수는 1 이하이고 합계는 1 이상이다. 따라서 혼합 확률은 이론상 최소 1e-4다. 유효하지 않은 입력·nonfinite gradient·비용 불일치이면 마지막 검증 상태를 유지한다. [exact 집계](mathematical-numerical-v0.2.md) · [회복](parallel-mathematical-pilot-v0.13.md).
- 구조의 분기와 저장된 게시 판정은 같은 CPU 참조 수치 환경에서 재생한다. 장비 간 비교는 고정된 slot·입력의 확률 최대 오차 1e-5와 상태 최대 오차 1e-8을 사전 검증한다. GPU 재현이 허용 오차를 넘거나 활성/기권이 달라지면 그 candidate의 실험 판정을 중단한다. 장비 종류에 관계없이 최종 점수는 고정된 입력 확률을 정수 simplex로 투영한 뒤 계산한다.

## 5. 최종 판정과 비용 원장

첫 합성 실험에서는 아래 정수 판정을 평가자 전용 완전 라벨에 적용한다. 결측 라벨을 최악값으로 세는 일반 판정과 그 적용 경계는 [M4 평가 v1.1](m4-evaluation-v1.1.md)에 기록했다.

분모 Q=65,536의 정수 simplex로 binary64 확률 비트열을 정확히 정규화하고 최대 잔여 순서로 배분한다. tie는 낮은 class index가 먼저다. 결과 분포의 Brier 차이는 group 평균 후 group 사이 동일 평균을 사용한다. 결측은 가능한 class 중 가장 작은 gain, 기권할 수 있었으나 수용한 결측은 최악의 오답으로 계산한다. NLL은 학습 및 보고 지표로 유지한다.

지지 그룹을 최소 2개, 그중 완전히 라벨된 그룹 비율을 3/4 이상으로 요구한다. 입력의 scope가 완전하고 최고 예측 확률이 3/5 이상일 때만 수용한다. alpha=.05, 최소 Brier gain=.01, coverage 하한=.25, 오류 위험 상한=.10이다. K≤8개의 사전 고정 후보 모두에서 3K개 단측 사건의 family-wise 경계에 `ceil(log₂(60K))`를 사용한다. gain은 폭 4의 Hoeffding 반경을 제외하고, coverage와 최악 오류는 폭 1의 경계를 사용한다. 양의 비교 gap의 양변을 제곱해 정수로 판정한다. 동률은 인증에 실패한다. [판정 코드](../research/reference/freeze-decision-v1.mjs).

산술 원장은 B의 고정 membership과 A 대조군에 동일 primitive 가격을 적용한다. train seed는 11, 23, 47이고 구조와 label을 포함한 plan digest를 잠근다. forward F와 gradient G에서 공통 cap은 동결 A batch의 `128(F_A+G_A)×{1/4,1/2,1}`이다. 거절된 line-search 시도도 차감한다. gradient 최대 128회, forward 최대 5,248회, 초기 step 1, halving 최대 40회, projected residual 허용 1e-7이다. 네이티브 bytes, 실제 wall clock, CUDA 사용량, 파일 I/O·구조 계획·로그 재생·호출·토큰을 별도 측정한다. 합산 proxy로 하드웨어 비용이나 성능 순위를 간주하지 않는다.

## 6. LLM 내부 어댑터

첫 결합은 Apache-2.0의 `Qwen/Qwen3-0.6B-Base` 리비전 `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`에 고정한다. hidden 1024, decoder layer 28, tokenizer vocabulary 151,936이다. 백본과 tokenizer를 동결한다. 첫 결합은 0부터 센 layer 13을 거친 **unpadded prefix의 마지막 결정 토큰** 한 곳이다. 입력 최대 2,048 토큰과 새 출력 256 토큰을 고정한다. [고정 체크포인트](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) · [고정 구성](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json).

standalone E+R 읽기의 64차원 m을 가중치를 동결한 채 사용한다. 결합은 `h'=h+sigmoid(wᵀ[h;m]+b)Wm`이다. bias 없는 W는 1024×64, gate는 1088+1이므로 새 학습 좌표는 66,625개다. W를 Frobenius norm 1/8 이내로 투영해 이론상 잔차 L2를 1 이하로 제한한다. CPU 참조는 norm 제곱에서 1e-12 여유를 둔다. 비활성 분기는 memory callback 전에 원래 hidden으로 바로 우회한다. 활성 결합의 최초 학습 목적은 동일 언어 목표 NLL과 동일 prefix의 무관 memory 조건에서 frozen LM에 대한 KL을 가중치 1로 합한다. 이미 있던 standalone 결과 head는 별도 유지한다.

한 generation은 동일 memory epoch로 고정한다. memory·정책·가중치·토큰·마스크·정밀도·실행 모드 중 하나가 바뀌면 전체 prefix를 다시 계산한다. GB10의 최초 후보는 BF16 백본과 FP32 bridge다. 동일 dtype·mode에서의 disabled 항등, frozen suffix를 통한 gradient, 활성 무관 memory의 보존, KV 및 peak memory는 실제 체크포인트에서 검증한다. [CPU 어댑터·캐시 참조](../research/reference/freeze-adapter-v1.mjs) · [이전 미분·KL 검증](parallel-mathematical-pilot-v0.5.md).

### 최초 백본을 고른 이유

Qwen3-0.6B-Base는 공개된 소형 텍스트 모델이며 28개 층의 dense attention 디코더를 사용한다. 실험의 첫 목적은 같은 동결 백본에서 어댑터를 끄면 원래 경로와 일치하고, 켜면 기억이 후속 레이어에 전달되며, 정정 후 캐시가 다시 계산되는지 확인하는 것이다. 작은 백본과 단순한 캐시 구조를 선택하면 이 검사를 반복하는 비용과 확인해야 할 상태 수를 줄일 수 있다. [Qwen3 모델 카드](https://huggingface.co/Qwen/Qwen3-0.6B-Base) · [동결 구성](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json)

같은 Qwen 계열의 첫 이식 후보는 `Qwen3.5-0.8B-Base`다. hidden 폭 1,024가 같아 어댑터의 파라미터 형상을 재사용할 수 있다. 텍스트 디코더는 24층이고 Gated DeltaNet과 attention을 섞으므로 삽입 위치를 새로 고정하고, 기억 정정 후 attention KV와 recurrent state를 함께 재검증해야 한다. 동일 모델에서 어댑터 on/off 및 LoRA를 비교하고 연결 가중치는 별도로 학습한다. [Qwen3.5-0.8B-Base 모델 카드](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) · [모델 구성](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/config.json)

2026-12-09에 확인한 `Qwen4-35B-A3B`는 공개 post-trained 체크포인트다. 구조와 규모가 크게 달라 후속 확장 실험의 후보다. [Qwen4 모델 카드](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## 7. 장비 인계 기준

[GB10 실험 계약](pre-gb10-experiment-v1.0.md)에 동결 실험 조건과 실패 시 판정을 기록한다. 최초 GB10 단계는 장치·CUDA·PyTorch와 참조 일치부터 시작한다. 다음 단계에서 학습과 효용을 측정한다. 전원 차단·다중 writer 및 자유로운 인과 발견, 실서비스 rollout은 이 최초 설계 버전의 작동 보장에 포함하지 않는다.
