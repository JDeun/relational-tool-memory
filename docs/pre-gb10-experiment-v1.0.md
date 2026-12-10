# RTM v1.0 · GB10 실험 계약

이 문서는 [최종 설계](pre-gb10-design-v1.0.md)의 실행 순서와 판정 기준을 동결한다. 매 실행은 manifest·구현 commit·출처 키·데이터와 체결한 비용 원장·장치/패키지 버전·결과 및 실패 이유를 GitHub 실험 등록부에 연결한다. 훈련 데이터의 개별 사건과 label, 개인키는 기록을 저장하는 장치에 둔다.

첫 M4 실험의 최종 확인용 채점에는 [평가 v1.1](m4-evaluation-v1.1.md)을 적용한다. 동결 환경에서 v1 결측 판정의 수용률·위험 경계가 동시에 성립할 수 없음을 계산했다. 환경, 모델, 훈련 관측과 실행 계약은 아래 명세를 따른다.

첫 환경은 유한 자료의 예측·전이와 정정 재생을 비교한다. 공개 descriptor만으로 결과 분포가 결정되는 환경에서 관계 기억의 고유 기여를 해석하는 범위와 별도의 진단 과제를 기록했다. [관계 기억의 기여 검증](memory-identification.md)

## 1. 재현성 확인부터 시작

1. GB10에서 로그인, GPU 식별, CUDA와 실제 PyTorch tensor 연산을 확인하고 버전을 기록한다. `nvidia-smi`와 `torch.cuda.is_available()`에 더해 GPU의 float64 행렬곱 결과를 CPU와 대조한다. 실패하면 해당 실행은 장치 설정 실패다.
2. 태그의 Node 참조를 같은 Node 버전에 실행한다. PyTorch port에 동일한 가중치·에피소드·slot을 넣고 p와 상태를 비교한다. 확률 최대 절대 오차 1e-5, standalone float64 상태 최대 절대 오차 1e-8, 정수화한 채택 판정과 기권 일치가 기준이다. 불일치 입력·버전·dtype을 기록하고 실험을 중단한다.
3. immutable 유한 데이터와 단계별 비용 manifest를 등록한다. 데이터 생성은 CPU 참조로 재현한다. B는 참조 CPU에서 생성해 고정한 train partition을 읽는다. 복구된 원본을 재사용할 때 입력 digest가 다르면 별도 실행으로 등록한다.

### 장비 없이 실행하는 참조 일치 검사

PyTorch가 설치된 환경에서 아래 명령으로 검증한다. 기본 Python은 `python3`이며 `PYTHON`으로 실행 환경의 경로를 지정할 수 있다.

```sh
node research/runtime/check-parity.mjs cpu
```

Node 참조가 동결 가중치, 관측의 정규 가중치와 B의 슬롯 멤버십을 만든다. 같은 입력에서 PyTorch가 A/B의 순전파와 역전파를 실행한다. 관측 정정, 결측, 어휘 밖 입력, 빈 근거를 포함해 확률, 기억 상태, 손실, 전체 gradient, 정수 채택·기권 판정을 대조한다. B의 구조 선택과 정확한 최종 평가는 Node 참조를 사용한다. [Mac 검증 결과](../research/results/rtm-pytorch-cpu-v1.json)

동일 지원 뷰를 공유하는 배치에는 `node research/reference/m4-pilot-cohort.mjs | node research/runtime/check-m4-batch.mjs cpu`를 실행한다. 공개 4,088개 질의의 목적함수·역전파와, 별도 정정 뷰의 확률·상태·기울기 참조 대조를 기록한다. [일괄 CPU 검증 090](autoresearch-cycle-v1.md#동일-지원-뷰를-공유하는-pytorch-일괄-계산)

GB10 로그인 뒤 CUDA가 포함된 동일 실험 환경에서 다음 순서로 실행한다. 최초 점검에서 float64 행렬곱을 CPU와 대조하고 FP32·BF16 역전파를 확인한다. 이어서 같은 RTM 검증을 CUDA로 실행한다.

```sh
nvidia-smi --query-gpu=name,driver_version --format=csv
python3 research/runtime/check-cuda.py
node research/runtime/check-parity.mjs cuda
node research/reference/m4-pilot-cohort.mjs | node research/runtime/check-m4-batch.mjs cuda
```

### GB10의 실제 장비 검증

Tailscale 중계 경로에서 SSH 호스트 키를 확인하고 로그인했다. Linux aarch64, NVIDIA GB10 연산 기능 12.1, 드라이버 580.178.04에서 Python 3.12.3과 기존 PyTorch 2.15.0+cu132 환경을 사용했다. 연구 디렉터리에는 공식 ARM64 Node.js v22.23.3 바이너리를 SHA-256 대조 후 배치했다. [Node.js 배포 파일과 체크섬](https://nodejs.org/download/release/v22.23.3/)

- CUDA의 FP64 행렬곱을 CPU와 대조했고, FP32와 BF16 행렬곱의 역전파를 통과했다.
- CUDA의 A/B 순전파 10회와 기울기 좌표 152,016개를 Node 참조와 대조했다. 최대 오차는 3.06e-16 이하였다. 정수화한 분포, 채택 및 기권이 일치했다.
- M4에서 공개 질의 4,088건의 일괄 목적함수와 역전파를 검증했다. 별도 참조 대조에서 정수화 분포 3,072개와 기울기 좌표 228,024개가 일치했다. CPU 보관 결과의 일괄 손실과 최대 기울기 차이는 최대 4.45e-16이었다.

실제 Qwen3.5-0.8B-Base의 고정 가중치에서 BF16 백본과 FP32 어댑터를 함께 실행했다. 기억이 0일 때 백본 로짓과 정확히 일치했고, 고정 기억을 적용한 로짓은 최대 0.2285 달라졌다. 66,625개 어댑터 파라미터를 이루는 세 텐서에 유한한 비영 기울기가 전달됐다. 동일 환경에서 이 검사를 반복해 결과 JSON이 일치했다. [GPU 로그](../research/results/rtm-gb10-preflight-v1.json) · [고정 모델 리비전](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68)

```sh
PYTHONPATH=/path/to/qwen35-runtime HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  /path/to/cuda-python research/runtime/check-gb10-qwen35.py /path/to/qwen35-checkpoint
```

Qwen은 기존 CUDA PyTorch Python에 독립 디렉터리의 Transformers 5.14.0을 연결했다. 최초 실행에서 Triton의 컴파일에 Python 헤더가 없어 Ubuntu의 `libpython3.12-dev`를 작업 디렉터리에 추출해 `CPATH`에 해당 `usr/include/python3.12`와 `usr/include`를 추가했다. Triton 3.9.0이 CUDA 장치 0을 인식하는 것을 확인했다. Qwen3.5 선형 어텐션은 PyTorch 구현을 사용했다. 이 범위는 장비와 모델 연결을 확인하며, BF16 캐시 정정 및 도구 성능 비교는 별도 실행으로 기록한다.

### Track A/B의 실제 기억과 Qwen 연결

원래 설계의 연결을 확인하기 위해, 동일한 Node 참조 관측에서 Track A의 질의 조건부 pair 읽기와 Track B의 지속 슬롯 replay를 거쳤다. 각 방식의 32차원 경험과 32차원 관계 출력을 그대로 동결 Qwen3.5의 11번 층 뒤에 전달했다. seed 11의 초기 Track 가중치와 seed 47의 고정 어댑터 투영을 사용했다. 한 관측을 오류 리비전으로 바꿨다가 정정했을 때 두 경로 모두 경험과 관계 값이 변했고, 정정 후에는 원래 64차원 기억과 로짓이 정확히 복원됐다. 투영에 0 기억을 주었을 때도 백본과 로짓이 일치했다. [연결 점검 결과](../research/results/rtm-track-bridge-v1.json)

```sh
node research/runtime/track-bridge-fixture.mjs | \
  PYTHONDONTWRITEBYTECODE=1 python research/runtime/check-track-bridge.py /path/to/qwen3.5-0.8b-base
```

실험 133~136은 방향별 신뢰도를 통제한 기억 신호로 LLM 판독을 분리해 평가했다. 여기서는 원래 A/B 참조의 전체 64차원 벡터를 연결했다. 초기값의 단일 정정 점검을 마쳤으며, 원래 가설의 채택 판단에는 학습된 Track A/B와 단순 통계의 동일 자료·예산 성능 비교가 필요하다. [최종 설계의 연구 질문](pre-gb10-design-v1.0.md#1-설계-선택과-연구-질문)

### 고정 Qwen 체크포인트의 CPU 연결 검사

`torch==2.15.0`과 `transformers==4.57.6`을 사용해 Mac에서 Qwen3의 실제 28개 디코더 레이어로 구성한 임의 가중치 모델을 실행했다. FP32 순전파 8회와 역전파 1회에서 비활성 logits의 최대 차이는 0이었고 세 어댑터 파라미터에 유한한 기울기가 전달됐다. 정정한 기억으로 다시 만든 캐시의 최대 logit 오차는 3.70e-6, 기존 캐시를 사용한 오차는 1.33e-4였다. [CPU 예비 결과](../research/results/rtm-qwen-cpu-wiring-smoke.json)

```sh
python3 research/runtime/check-qwen-adapter.py --synthetic
```

기본 명령으로 [037의 고정 체크포인트](../research-history/autoresearch-program.md#실행-037--동결-체크포인트의-cpu-결합-검증)에서 같은 조건을 확인했다. 비활성 logits는 정확히 일치했고, 어댑터 파라미터 66,625개에 대한 세 기울기 벡터는 각각 유한하고 0이 아니었다. 순전파 8회와 역전파 1회에서 정정된 캐시의 최대 logit 오차는 2.77e-5, 기존 캐시의 오차는 0.00609였다. 이 진단에서는 상반된 고정 기억을 사용했다. 학습된 기억의 효용 및 GB10의 CUDA/BF16 실행은 별도 검증한다. [고정 가중치 실행 결과](../research/results/rtm-autoresearch-037.json)

```sh
python3 research/runtime/check-qwen-adapter.py
```

### Qwen3.5 하이브리드 캐시 검증

Transformers 5.14.0과 PyTorch 2.15.0 환경에서 공개 고정 리비전의 구성·토크나이저·가중치 파일을 한 디렉터리에 둔다. 스크립트는 파일의 SHA-256을 검증하고 Mac CPU FP32에서 4가지 캐시 조합을 비교한다. [고정 체크포인트](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68)

```sh
PYTHONDONTWRITEBYTECODE=1 python research/runtime/check-qwen35-hybrid.py --checkpoint /path/to/qwen3.5-0.8b-base
python research/runtime/check-qwen35-hybrid.py --verify research/results/rtm-autoresearch-131.json
```

두 번째 명령은 보관된 로짓 오차와 캐시 차이로 판정 기준을 다시 계산한다. CUDA와 BF16에서 같은 캐시 복원을 확인하는 검증은 남아 있다. [실험 131](autoresearch-cycle-v1.md#qwen35-하이브리드-캐시의-관측-정정)

같은 체크포인트에서 압축·CSV 도구의 내부 기억·텍스트 LoRA·직접 통계 비교를 재현할 때는 아래 명령을 사용한다. 재채점 명령은 실제 도구 관측을 다시 만들고, 보관된 판독값으로 Brier·정정·비용 기준을 계산한다. [132 사전 등록](../research-history/autoresearch-program.md#실행-132--qwen35의-실제-디코더-관계-읽기)

```sh
PYTHONDONTWRITEBYTECODE=1 python research/runtime/qwen_physical_lora.py --checkpoint /path/to/qwen3.5-0.8b-base
PYTHONDONTWRITEBYTECODE=1 python research/runtime/qwen_physical_lora.py --verify research/results/rtm-autoresearch-132.json
```

### 경로 선택 후보의 혼합 정밀도 재현

장치 검사와 참조 일치를 확인한 뒤, 115의 동률 기준을 사용하는 경로 선택 후보를 FP32 백본과 BF16 백본에서 비교한다. 같은 CPU 학습 어댑터를 두 경로에 적용하고, 어댑터와 삽입 지점의 잔차 덧셈은 FP32로 실행한다. 체크포인트는 기존 고정 리비전을 지정한다. CUDA 경로는 BF16을 지원하는 장치를 요구한다.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 research/runtime/qwen_route_precision.py --device cuda --wiring-only > rtm-autoresearch-117-gb10-wiring.json
PYTHONDONTWRITEBYTECODE=1 python3 research/runtime/qwen_route_precision.py --device cuda > rtm-autoresearch-117-gb10.json
PYTHONDONTWRITEBYTECODE=1 python3 research/runtime/qwen_route_precision.py --verify rtm-autoresearch-117-gb10.json
```

첫 명령은 단일 요청의 혼합 정밀도 연결과 역전파를 검사한다. 다음 명령은 실제 경로 선택의 두 정밀도를 비교하고 정정 효과를 장치 정보와 함께 기록한다. 마지막 명령은 장비와 무관하게 저장된 모델 출력의 경로 선택·확률 비교를 재계산한다. CUDA 장치 정보와 실제 실행 결과는 GB10 검증에 함께 보존한다. [117 사전 등록](../research-history/autoresearch-program.md#실행-117--bf16-백본과-fp32-어댑터의-경로-선택-정밀도)

## 2. M4의 최초 고정 환경

논리 공개 필드의 사전은 operation convert/translate, input unit m/kg, output unit cm/g, protocol rpc/http, schema scalar/vector, auth valid/invalid, network online/offline, input band small/large, action shape one/two다. 이름 ID는 기능과 무관하게 새로 생성하고 입력 feature에는 제공하지 않는다. 두 값의 index를 각각 0, 1이라 한다.

고정 환경에서는 한 independent reset이 16회의 순서 있는 호출을 낸다. 계약 상한은 32회다. retries와 공통 auth·network 상태는 같은 그룹에 속한다. 호출별 입력과 결과 draw는 별도이며 reset에는 공유 mutable 상태가 없다. 독립 생성한 256비트 seed는 evaluator에 보관하고 manifest에는 그 commitment를 남긴다. 판정의 수학 보장은 RNG와 reset의 독립성을 전제한다. [CPU 환경 참조](../research/reference/freeze-environment-v1.mjs).

다음은 첫 실험의 고정 outcome law다. 동일 논리 입력에서 상태를 달리하는 비교를 재현하려면 각 확률값에 대응하는 독립 16비트 정수를 소비한다. 이전 행에서 조건이 맞지 않거나 추첨이 실패하면 다음 행으로 간다.

| 우선순위 | 공개 조건 | 확률 및 결과 |
| --- | --- | --- |
| 1 | network=offline | 15/16의 확률로 `TRANSPORT_ERROR` |
| 2 | auth=invalid | 15/16의 확률로 `AUTH_REJECTED` |
| 3 | inputUnit bit와 outputUnit bit가 다르거나 vector·large·one이 동시에 성립 | 3/4의 확률로 `INPUT_REJECTED` |
| 4 | operation bit, protocol bit, actionShape bit의 XOR가 1 | 3/16의 확률로 `OTHER_ERROR` |
| 5 | 이전 분기가 모두 통과 | `OK` |

관측 label의 누락률은 평가 전 별도 draw로 성공 1/16, 실패 1/4이다. 비공개 oracle 값은 정상 관측에서만 서명하고 누락은 null로 기록한다. 같은 이력에서 정정 시험에는 매 8번째 적격 결과 하나를 사전 정한 순서에서 다음 상태로 교란하고, 이후 권한 있는 CORRECT로 원래 관측을 회복한다. 동일 활성 근거로 처음부터 재생한 결과, related forecast 회복, 무관 sibling 변화량을 각각 측정한다.

훈련 4,096 reset, 탐색 4,096 reset, 최종 평가 16,384 reset을 사용한다. family ID는 operation, input unit, output unit, protocol 순으로 읽는 네 비트 정수다. train은 {0,1,2,4,7,8,11,15}, search는 {3,5,10,12}, final은 {6,9,13,14}를 순환한다. 시나리오 family와 reset ID는 분할 사이에서 교차할 수 없다. 조합 `(large,two,scalar)`은 train에서 제외하고 final의 세 번째 호출에 넣는다. 지원 양의 곡선은 0/1/2/4/8/16이고 전체 적격 상한은 256이다. 첫 3개 학습 seed 11, 23, 47로 탐색 성능을 동일 oracle과 비교하고 최종 평가 seed와 호출 계획은 따로 밀봉한다.

## 3. 대조군, 선택 및 중단

M4/M5 비교군은 prior-only, group-additive, group-interaction, E-only, 동일 크기 generic pooling, A 고정 pair, B-static, B-dynamic이다. 요청하는 정보, support 후보, label cutoff, 환경 호출 cap 그리고 [동일 산술 예산](pre-gb10-design-v1.0.md#5-최종-판정과-비용-원장)을 그대로 적용한다. 성공-only와 shuffled 조건은 동일 수집 자료에 적용하는 별도 절제다. raw 성능 외에 storage, 측정 시간, 빌드·정정 비용도 보고한다.

탐색의 계산 상한별 Brier·NLL·보존 결과로 최종 후보와 비교할 단순 대조군을 결정한다. 기본 최종 평가는 한 후보이고 필요하면 최대 8개의 고정 비교를 한 번에 등록한다. 최종 label을 열기 전에 비교 ID와 예상 분포, scope 요건을 고정한다. 정수 Brier gain·coverage·risk를 모두 통과해야 예측 증분을 인증한다. 어느 조건이 실패하면 해당 실행은 효과 미확인으로 보존한다. 실제 배포 전에는 동일 조건에 대한 기억 없음과 무관 기억의 훼손을 따로 평가한다.

동결 탐색에는 단위 일치 family가 없다. 탐색 점수와 동률은 단위 일치 규칙을 검증하는 근거로 쓰지 않는다. 이 규칙을 비교할 경우 기존 비교 한도 안에서 관련 후보 및 대조군의 예측을 최종 라벨 공개 전에 함께 고정한다. 별도의 단위 일치 탐색 진단을 수행하면 해당 진단의 데이터와 선택 순서를 따로 등록한다. [공개 상태 전수 검사 087](autoresearch-cycle-v1.md#m4-탐색-분할이-구별할-수-있는-단위-관계)

공개 시드 파일럿에서 학습·탐색 전체 크기로 prior, 가산 모형, 단위 교호항 모형과 전체 쌍 교호항 모형을 실행할 수 있다. 학습 family를 통째로 제외한 보조 진단과 결측 라벨 이득 범위를 함께 출력한다. 명령은 모델 입력에 공개 범주와 관측 라벨만 내보낸다. [파일럿 실행 088](autoresearch-cycle-v1.md#m4-관측-자료에서-학습한-단순-대조군)

같은 공개 파일럿에서 지정한 8개 지원 reset과 32개 훈련 질의를 선택해 A와 활성 슬롯 B를 동일 비용 구간에서 실행할 수 있다. 별도 256개 질의의 예측과 시드별 비용 원장, 지원 정정 후 복원 결과를 함께 확인한다. [Track A/B 파일럿 089](autoresearch-cycle-v1.md#m4-공개-관측으로-비교한-track-ab)

공개 훈련의 나머지 4,088 reset과 탐색 4,096 reset의 전체 호출을 쓰는 실행은 `node research/reference/m4-pilot-cohort.mjs | node research/runtime/m4-full-observed.mjs cpu`다. 텐서에서 같은 범주의 결과 개수를 합쳐 계산하고 Node 원장의 비용은 합치기 전 질의 수로 부과한다. family 15를 제외한 보조 학습·평가도 함께 실행한다. 공개 파일럿의 비용과 구현 검증이며 확인용 라벨 공개는 별도로 체결한다. [전체 관측 실행 091](autoresearch-cycle-v1.md#공개-m4-전체-관측을-사용한-ab-학습)

동일 원본과 weight에서 정정 replay가 불일치하면 성능과 관계없이 해당 구현은 실패다. 단순 대조군과 차이가 없으면 새 관계 구조의 우위를 주장하지 않는다. 학습·관측 수·환경 호출 또는 최종 표본을 결과를 본 뒤 바꾸는 테스트는 새로운 실행과 독립 holdout이 필요하다.

M6에서는 [고정 Qwen 백본 및 어댑터](pre-gb10-design-v1.0.md#6-llm-내부-어댑터)를 사용한다. 동일 토큰·도구·샘플 예산의 plain frozen, LoRA, 무관 기억, E-only, 동일 경험의 텍스트 통찰 대조를 포함한다. 텍스트 요약 및 반성 호출도 비용에 넣는다. M4에서 입증되지 않은 효과를 M6의 큰 모델 결과로 대체하지 않는다.
