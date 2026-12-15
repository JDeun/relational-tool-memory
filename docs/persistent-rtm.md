# 학습 가능한 지속 관계 기억

[개념 기준선 v0.3](concept-freeze-v0.3.md)의 개별 경험·관계 기억, 증거에 따른 수정, 미경험 도구로의 기능 전이를 하나의 PyTorch 모델로 구현했습니다. [D-037](parallel-mathematical-pilot-v0.6.md#1-설계-대상과-백본-선택의-정정)의 내부 상태는 모델이 직접 씁니다. Qwen3.5-0.8B-Base 가중치는 동결하고, 실행을 거친 기록이 들어오면 모델의 경험 상태와 관계 슬롯이 바뀝니다.

```mermaid
flowchart LR
  D[공개 기능과 실행 전 조건] --> P[예측 질의]
  O[실제 성공과 거절] --> E[개별 경험 인코더]
  O --> W[학습된 관계 쓰기]
  E --> S[모델 내부 경험 상태]
  W --> R[모델 내부 관계 슬롯]
  P --> L[학습된 기억 읽기]
  S --> L
  R --> L
  L --> Q[동결 Qwen 11번 층 뒤의 어댑터]
  Q --> F[결과 확률 또는 보류]
  F --> U[목표별 행동 선택]
  L --> H[경쟁 가설과 허용된 개입]
  H --> O
  C[정정 또는 철회] --> W
  C --> E
```

## 쓰기와 판독

관측 한 건에는 고유 실행 ID, 출처 그룹, 7개 이진 특징, 실제 결과와 관측 유형이 들어갑니다. 특징은 네 기능 중 하나, 실행 전 조건 두 개, 입력 구성에서 알 수 있는 이상 여부입니다. 모델은 도구 이름과 목표별 보상을 입력으로 받지 않습니다. 스냅샷은 호출자가 지정한 환경과 가중치 해시를 보존합니다. 운영 환경이나 도구 정책 버전이 달라지면 호출자가 새 범위를 부여합니다.

개별 경험의 키·값을 $k_i,v_i$라 둡니다. 관계 쓰기 네트워크가 서로 다른 출처에서 얻은 같은 기능의 관측 쌍에 대해 주소 $s_{ij}$와 내용 $c_{ij}$를 출력합니다. 두 관측에는 이상 입력이 있고 비교할 실행 조건 하나만 다릅니다. 출처 그룹의 관측 수가 $n_g$이면 한 관측의 기본 무게는 $m_i=1/n_g$입니다. 적격인 쌍의 슬롯별 기여는 $a_{ijs}=m_im_j\operatorname{softmax}(s_{ij})_s$입니다. 관계 슬롯은 아래와 같습니다.

$$
R_s=\frac{\sum_{i<j}a_{ijs}c_{ij}}{0.05+\sum_{i<j}a_{ijs}}.
$$

읽기는 질의 기반 경험 어텐션과 슬롯 어텐션을 함께 사용합니다. 정정·철회 시에는 활성 관측의 ID 순서를 고정해 모든 슬롯을 다시 씁니다. 이 과정은 쌍의 순서를 바꾸어도 쓰기 특징이 같고, 같은 기록 및 실행 설정을 재생하면 같은 상태를 복원합니다. 학습 가중치는 런타임 동안 동결됩니다. 유효한 최대 레코드는 환경당 256건이며 쓰기는 활성 기록 수의 제곱에 비례합니다. 최적화·가중치 배포를 반복하는 학습 경로와 런타임 쓰기를 따로 실행합니다. [실제 PyTorch 모듈](../rtm_model/memory.py)

내부 판독은 기존 주소 지정 Qwen 어댑터를 재사용합니다. 학습된 기억이 읽어낸 결과 확률을 64개 좌표의 내부 표현으로 바꾸고 11번 층 뒤에 주입합니다. 지원이 없는 질의는 `None`을 반환합니다. 일반 언어 호출은 이 주입을 우회합니다. 일반 질의에 RTM을 항상 삽입할 때의 품질에 관한 주장은 이 실험에서 평가하지 않습니다. [Qwen 모델 경로](../rtm_model/qwen.py)

## 관측, 개입과 정정

`ProbeStudy`에 운영자가 승인한 입력과 경쟁 설명의 결과 예상치를 지정합니다. 모델은 실제 개입 기록과 일치하는 설명만 유지하고, 가능한 결과 중 최악의 잔여 후보 수가 가장 작은 개입을 고릅니다. 동률이면 학습한 메모리의 예측 불확실성을 참조합니다. 도구는 호출자가 실행하며, 현재 모델 세션과 리비전에서 계획한 실제 실행 기록을 `record_probe`에 넘깁니다. 스냅샷을 복원하면 새 개입 계획을 요청해야 합니다. 후보가 여럿이거나 하나도 맞지 않으면 결론은 보류됩니다. 결론은 제공한 조건과 가설 범위에 한정됩니다. 독립 출처 그룹과 실제 실행 여부는 증거 수집기가 보장해야 합니다. [개입 계약 구현](../rtm_model/probes.py) · [출처 검증 실험 201–206](autoresearch-cycle-v1.md#실행-출처-검증과-잡음-조건의-개입-비교)

## 모델 사용

저장소 루트에서 [서비스의 CPU 환경과 고정 체크포인트 준비](rtm-service.md#모델과-시작)를 완료한 뒤 실행합니다. 아래 예시는 첫 번째 기능의 기준 조건에서 거절이 한 번 관측됐을 때의 최소 사용법입니다. 보존할 증거는 `snapshot()`의 반환값이며, 다시 로드할 때 동일한 범위와 가중치를 사용합니다. 운영 코드에서는 실제 실행 영수증만 기록하고 호출자가 스냅샷을 지속 스토리지에 저장합니다.

```python
from rtm_model.memory import Observation
from rtm_model.qwen import PersistentRTM

rtm = PersistentRTM.load(
    "./checkpoints/qwen35",
    "research/models/rtm-persistent-functional.safetensors",
    scope="validation-policy-v1",
)
feature = (1, 0, 0, 0, 0, 0, 1)
rtm.observe(Observation("execution-1", "capture-1", feature, rejected=1))
failure_probability = rtm.predict([feature])[0]
snapshot = rtm.snapshot()
rtm.restore(snapshot)
```

지원 기능의 순서는 인용부호 안의 원시 제어 문자, 중복 키 또는 항목, 인코딩 표기의 허용 집합 외 문자, 선택된 문자 인코딩으로 해석할 수 없는 바이트입니다. 두 실행 전 조건의 정의는 같은 환경 범위에 속하는 도구끼리 일치해야 합니다. 각 기록이 서로 독립적인지 판단하는 인증과 저장소 권한은 기존 1.0 서비스의 검증을 참고할 수 있습니다. [현재 HTTP 서비스의 범위](rtm-service.md)

## 자연어로 기능 선택

위의 네 기능을 영어·한국어 설명으로 받는 경우, 로컬 Ollama의 `Gemma 4 12B IT QAT Q4_0`을 기능 분류에 사용할 수 있습니다. 공개 설명의 분류 결과는 도구 실행 전 질의에만 사용합니다. 기억에는 실행해서 얻은 관측을 기록합니다. 검증 환경의 모델 이름과 해시는 실험 기록에 남겼습니다. [기능 분류와 전이 217](../research/results/rtm-autoresearch-217.json)

```python
from rtm_model.function_language import classify_function

description = "같은 객체에서 이미 나온 키가 반복되면 거부합니다."
kind = classify_function(description)
if kind is None:
    failure_probability = None
else:
    query = tuple(int(i == kind) for i in range(4)) + (0, 0, 1)
    failure_probability = rtm.predict([query])[0]
```

분류기는 실행 조건과 입력 측정값을 채워 주지 않습니다. 이 값은 호출자가 실행 전에 확인해야 합니다. 모호한 설명을 모두 식별한다는 보장은 없으며, 미등록 기능이나 자유 형식 도구에서의 동작은 후속 평가가 필요합니다. 209와 216에서 Qwen 단독 방식은 채택 기준에 미달했습니다. [자연어 대조 및 채택](autoresearch-cycle-v1.md#학습형-내부-쓰기와-미경험-도구)

## 재현

```sh
PYTHONPATH="$PWD" python research/evaluations/rtm_persistent_transfer.py --output /tmp/persistent.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_persistent_capacity.py
PYTHONPATH="$PWD" python research/evaluations/rtm_persistent_qwen.py --checkpoint ./checkpoints/qwen35 --weights /tmp/persistent.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_persistent_probes.py --checkpoint ./checkpoints/qwen35 --weights /tmp/persistent.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_function_language.py --checkpoint ./checkpoints/qwen35 --weights /tmp/persistent.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_trained_function_language.py --checkpoint ./checkpoints/qwen35 --weights /tmp/persistent.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_sparse_training.py --baseline /tmp/persistent.safetensors --output /tmp/persistent-sparse.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_sparse_training.py --baseline /tmp/persistent.safetensors --audit /tmp/persistent-sparse.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_sparse_probes.py --checkpoint ./checkpoints/qwen35 --baseline /tmp/persistent.safetensors --weights /tmp/persistent-sparse.safetensors
PYTHONPATH="$PWD" python research/evaluations/rtm_instruction_function_language.py --checkpoint ./checkpoints/qwen35 --weights /tmp/persistent-sparse.safetensors
```

[기본 가중치](../research/models/rtm-persistent-functional.safetensors)는 열 건의 지원 관측을 학습에 사용합니다. [관측량을 증강한 가중치](../research/models/rtm-persistent-sparse.safetensors)는 각 조건당 하나의 개입만 얻는 경우도 학습했습니다. 같은 PyTorch 구조와 Qwen 어댑터를 사용하며 가중치를 바꿀 경우 관측 스냅샷에서 상태를 새 버전으로 재생하는 절차가 필요합니다. [실험 207–217과 채택 판정](autoresearch-cycle-v1.md#학습형-내부-쓰기와-미경험-도구)

자연어 설명에서 기능을 매핑하는 후보는 별도 통과 기준을 적용합니다. 외부 고객 트래픽이나 임의 API·MCP 스키마, 새로운 기능을 직접 발명하는 경우, 결과 유형을 여러 종류로 늘리는 경우에는 후속 검증이 필요합니다. [원래 설계와 증거의 추적](README.md#원래-구상과-현재-검증-범위) · [등록한 판정 기준](../research-history/autoresearch-program.md)

[조건·스키마 구조 탐색](schema-discovery.md)은 승인된 수치 채널에서 새 비교를 생성해 같은 학습형 Qwen 어댑터로 읽는 후속 경로입니다.

발견한 조건과 실제 개입을 학습형 슬롯에 쓰는 후속 시험에서는 기존 가중치가 훈련 때의 희소 관측 배치를 벗어나면 예측이 크게 열화했습니다. 여러 관측 배치로 재학습해 새 실제 파서 96건에서 Brier를 0.30689에서 0.16871로 낮췄습니다. 독립 도구에서 직접 계산과 혼합했을 때는 추가 이득이 채택 기준에 미달했고, 승인 개입의 순위를 학습형으로 정한 후보도 직접 계산보다 나빴습니다. 후속 비교에서는 관계 쓰기 입력에 대조의 방향을 보존하는 항을 추가해 같은 예산의 대조보다 Brier를 0.01337 낮췄습니다. 직접 계산은 여전히 더 낮은 오차를 보여 새 가중치는 연구 후보 단계입니다. [발견 근거와 모델 내부 쓰기 실험](../research-history/discovered-learned-memory-autoresearch.md)

새 도구의 정책 조합을 한두 개만 실행한 평가에서 관측과 일치하는 정책 분포를 내부에서 읽었습니다. 미사용 요청 480건에서 Brier는 이전 관계 가중치 0.23444에서 결합 관계 판독 0.19868로 줄었습니다. 같은 크기의 개별 관측 모델은 0.22830, 동일 근거의 효과별 직접 규칙은 0.15673이었습니다. 이전 실제 실행으로 직접 규칙과 결합하는 비중을 보정한 후속 후보의 추가 개선은 0.00063으로 채택 기준에 미달했습니다. [동일 근거 비교와 후속 보정](../research-history/sparse-policy-transfer-autoresearch.md)

어떤 입력을 먼저 실행하는지에 따른 효과도 비교했습니다. 한 번의 개입을 배정한 직접 계획은 첫 보류 시험에서 Brier가 0.14483에서 0.12999로 줄었고, 새 OpenAPI·MCP 시험에서 개선이 0.00575로 줄었습니다. 두 번의 개입을 배정한 적응 계획도 0.01 채택 기준에 미달했습니다. 이 보류 표본과 기존 판독을 고정하면, 정답을 사후에 알고 가장 나은 경로를 골라도 개선 상한은 0.00636이었습니다. [개입 계획과 관측의 상한](../research-history/active-policy-transfer-autoresearch.md)

출처 기록도 일부만 주면 관계 기억은 같은 크기의 개별 기록 신경망보다 정확했고, 가능한 출처 정책을 합산하는 직접 계산이 두 방법보다 정확했습니다. 기능별 슬롯 분리는 다른 기능의 쓰기에서 상태를 보존했으며 직접 비교의 정확도 기준에는 미달했습니다. 두 시험의 생성 계열에서 계산한 같은 근거의 기대 개선 상한은 0.00511~0.00580이었습니다. 새 960건에서는 기대 이득으로 출처를 골라 실제 한 번 더 실행한 뒤 Brier가 0.20591에서 0.17778로 줄었습니다. 같은 한 번의 실행을 배정한 가장 강한 비교보다 개선 폭은 0.00972로 0.01 채택 기준에 미달했습니다. [일부 출처 기록과 추가 관측의 가치](../research-history/partial-source-transfer-autoresearch.md)

OpenAPI·MCP 후속 시험에서는 읽기 후보마다 가능한 결과를 관계 기억에 임시로 넣어 확률 변화를 계산했습니다. 같은 직접 판독으로 비교한 960건의 Brier는 관계 선택 0.21632, 개별 기록 선택 0.22111, 개발 자료의 직접 선택 0.21310이었습니다. 두 대상의 정책이 함께 바뀌는 집단에서는 직접 판독도 추가 출처 실행 뒤 오차가 늘었습니다. 이 변화를 포함해 다시 학습한 독립 시험에서 관계 선택 Brier는 0.20802, 동일 실행 예산의 직접 선택은 0.20205였습니다. 두 시험 모두 192개 관계 선택의 결과를 별도 재실행으로 정정한 뒤 원래 내부 상태와 확률을 복원했습니다. [실행 선택과 판독의 분리 시험](../research-history/partial-source-transfer-autoresearch.md#r478-결과) · [함께 바뀌는 정책에서 재학습](../research-history/partial-source-transfer-autoresearch.md#r479-결과)

관계 유지·효과 반전·관계 단절을 함께 고려하자 같은 실제 실행을 읽은 Brier가 0.27047에서 0.23559로 낮아졌습니다. 새 도구로 바꾼 시험에서 학습형 관계 혼합은 0.23310, 같은 근거의 직접 혼합은 0.23628이었습니다. 유지 집단에서 학습형 혼합의 오차가 커져 배포 기준에 미달했습니다. [경쟁 가설의 실제 개입](../research-history/partial-source-transfer-autoresearch.md#r480-결과) · [학습형 경쟁 가설 판독](../research-history/partial-source-transfer-autoresearch.md#r481-결과)

처음에 기록하지 않은 설정을 실제 계측하고, 첫 결과에 따라 두 번째 실행을 고른 계획은 통제 평가에서 가장 강한 같은 예산 비교의 Brier 0.18163을 0.16553으로 개선했습니다. 물리 설정을 뒤집고 복원해 연결된 도구의 응답만 그 설정을 따르는 것도 확인했습니다. 고정한 계획을 새 파서 구현과 미학습 결합 반전이 들어간 평가에 적용했을 때는 같은 예산 최선 비교보다 오차가 커졌습니다. [설정 계측과 물리 개입](../research-history/partial-source-transfer-autoresearch.md#r483-결과) · [두 단계 계획과 독립 재검증](../research-history/partial-source-transfer-autoresearch.md#r484-결과)

단일 조건의 실제 계측 변화에서 두세 조건의 조합을 유도하자, 새 보류 720건의 Brier가 가장 강한 동일 예산 비교 0.21985에서 0.20481로 낮아졌습니다. 조합을 물리적으로 적용한 336건의 계측은 모두 일치했습니다. 대상이 출처와 연결된 경우에만 실제 파서 결과가 바뀌었습니다. 관계가 단절된 집단의 정확도와 같은 근거를 받은 신경망 자체 판독은 배포 기준에 미달했습니다. [조건 조합과 독립 재검증](../research-history/partial-source-transfer-autoresearch.md#r486-결과) · [설정 변경과 롤백](../research-history/partial-source-transfer-autoresearch.md#r487-결과)

두 단절 사전 사이의 실제 계측으로 확률을 갱신하는 계획과, 연결 계측 결과별로 학습형 기억의 사용량을 정하는 판독을 비교했습니다. 둘 다 가장 강한 같은 근거 비교보다 오차가 높았습니다. 알려진 통제 분포에서는 기존 승인 입력에서 두 건의 실행을 모두 최적으로 골라도, 사용한 계획 대비 추가 기대 이득이 0.00546이었습니다. [조건부 판독](../research-history/partial-source-transfer-autoresearch.md#r489-결과) · [두 건 실험의 정보 상한](../research-history/partial-source-transfer-autoresearch.md#r491-결과)

정상 요청의 실제 영수증에 사용한 정책 저장소와 적용 단계가 포함되면, 새 보류 480건에서 두 번 실행하는 최선 비교의 Brier 0.22422가 0.18716으로 낮아졌습니다. 연결이 끊긴 대상에는 출처 관계를 적용하지 않았고, 다른 요청이나 이전 버전의 영수증도 거부했습니다. 검증 범위는 실제 실행 단계를 제공하는 통제 파서 두 계열입니다. 같은 증거를 받은 학습형 관계 기억은 직접 판독보다 오차가 높았습니다. [실행 영수증과 적용 단계](../research-history/partial-source-transfer-autoresearch.md#r493-결과) · [동일 근거에서의 정보 한계](../research-history/partial-source-transfer-autoresearch.md#r494-결과)

두 대상 도구의 정책을 결합해 읽는 새 관계 기억은 보류 요청 480건에서 동결 R474보다 정확했습니다. 학습에서 제외한 순환 역할 변환과 전체 평가에서는 같은 근거를 받은 직접 열거가 더 정확했습니다. 실행기가 실제 적용한 출처 역할을 모두 관측한 뒤의 별도 평가에서도 학습형 판독은 같은 근거의 직접 판독보다 오차가 높았습니다. [결합 관계 학습, 역할 관측과 직접 대조](../research-history/joint-role-transfer-autoresearch.md)

새 검증기 환경 192개에서 실제 정규화 계측과 결함 검사를 두 번 배정했습니다. 두 번째 결과까지 고려한 계획의 Brier는 0.15336, 각 시점의 즉시 이득으로 선택한 대조는 0.15221이었습니다. 두 단계 계획과 그 근거를 사용한 학습형 판독 모두 채택 기준에 미달했습니다. 선택된 계측 여섯 건의 증거를 실제 별도 실행으로 확인해 예측을 복원했습니다. [순차 개입과 정정 시험 R517](../research-history/sequential-intervention-autoresearch.md#결과)

검증 두 단계를 독립 실행하는 읽기 진단에서 첫 실패 뒤에 가려진 다른 실패 51건을 확인했습니다. 같은 입력의 단계 결과를 함께 읽으면 Brier가 0.19554에서 0.17613으로 낮아졌습니다. 입력을 고를 수 있는 강한 대조 대비 두 단계 진단을 포함한 계획의 개선은 0.00525였습니다. 같은 근거의 학습형 판독도 채택 기준에 미달했습니다. 실제 도구를 다시 실행해 192개 정정의 예측을 모두 복원했습니다. [검증 단계의 실제 결과와 정정 R518](../research-history/sequential-intervention-autoresearch.md#r518-결과)

검사 순서가 입력마다 바뀔 수 있는 TOML·Base64 보류 시험에서는 순서 확인을 추가했을 때 192개 환경 중 한 곳에서 추가 개입이 바뀌었습니다. 전체 Brier 개선은 0.00074였고 채택 기준에 미달했습니다. 실제 재실행으로 정정한 예측은 192개 환경에서 모두 복원됐으며, 정수 검산에서 두 장치의 직접 예측 봉인이 일치했습니다. [입력별 검사 순서와 정수 검산 R520](../research-history/sequential-intervention-autoresearch.md#r520-결과)

실행기용 비교 경로에서는 실제 영수증으로 쌓은 같은 원장 리비전의 관측을 학습형 슬롯에 씁니다. Mac과 GB10의 OpenAPI·MCP 보류 시험에서 기존 가설 판독은 장치별 40/40건, 동결 관계 기억은 20/40건을 맞혔습니다. 같은 원장 관측을 따로 재생했을 때 Qwen에 쓰기 전부터 학습형 거절 확률이 거의 1이었습니다. 정정과 재시작 뒤의 복원은 통과했고 업무 결정 채택 기준에는 미달했습니다. [같은 리비전의 실제 비교 R521](../research-history/durable-learned-comparison-autoresearch.md#r521-결과)

단일 기능과 묶인 출처를 포함한 재학습에서는 미관측 조건의 Brier가 동결 가중치 0.45353에서 0.22845로 내려갔습니다. 같은 개발 자료의 직접 계산은 0.17983이었습니다. 동일 표본의 제품 회귀에서는 기존 가중치보다 오차가 커졌습니다. 개발 사후확률로 증류한 후보는 제품 회귀의 Brier를 0.32467로 낮췄지만, 별도의 미관측 조건에서는 이전 묶음 학습과 직접 계산의 기준을 넘지 못했습니다. [묶음 학습 R522](../research-history/durable-learned-comparison-autoresearch.md#r522-결과) · [사후확률 증류 R523](../research-history/durable-learned-comparison-autoresearch.md#r523-결과)

별도 미사용 조건의 비교에서 방향 항 없이 조건별로 슬롯을 나눈 후보의 Brier는 0.21963, 방향까지 기록한 주 후보는 0.23490, 같은 개발 근거의 직접 계산은 0.17234였습니다. 실제 재실행 뒤 256개 환경에서 내부 상태와 예측을 모두 복원했습니다. 분포를 따로 알려주지 않는 이 시험의 생성 설정에서 개발 빈도 직접 계산 대비 기대 개선 상한은 0.00937이었습니다. [조건별 슬롯과 정확 산술 R524](../research-history/durable-learned-comparison-autoresearch.md#r524-결과)

같은 스코프의 이전 도구 실행을 기억하고 실제 후속 호출 한 건을 고른 480개 보류 환경에서는 관계 슬롯의 Brier가 0.20295, 같은 크기의 개별 슬롯은 0.23947, 이력을 반영한 직접 계산은 0.19005였습니다. 실제로 다시 실행해 정정한 뒤 480개 환경에서 슬롯·선택·예측을 모두 복원했습니다. 과거와 현재의 정책 관계가 독립일 때 학습형과 직접 이력 계산 모두 오차가 커졌습니다. [실제 개입과 이력 전이 R525](../research-history/rolling-contrast-probes-autoresearch.md#r525-결과)

실행 경로를 읽고 두 번째 검사를 고른 512개 환경에서 Brier는 0.08391, 즉시 이득 대조는 0.10080, 진단 우선 대조는 0.10844였습니다. 출처를 연결할 수 없는 환경 128개에서는 보완 실행기로 전환했고 실제 재실행 뒤 512개 환경에서 예측을 복원했습니다. 즉시 이득 대조에 대한 쌍체 구간과 Decimal 집단 열화가 채택 기준에 미달했습니다. [실행 경로에 따른 재검증 R528](../research-history/diagnostic-route-revalidation-autoresearch.md#결과)

후속 대응 시험에서는 새 정책 1,024개를 네 검증기에서 각각 실행했습니다. 버전 확인을 포함한 계획의 Brier는 0.08151, 즉시 이득 대조는 0.10698이었고 Decimal에서도 같은 개선을 확인했습니다. 이전 진단 버전이 표시되면 성능이 회복됐지만 현재 버전으로 표시된 경로 불일치에는 오차가 커져 전체 채택 기준에 미달했습니다. [구현 대응과 진단 버전 검사 R529](../research-history/diagnostic-route-revalidation-autoresearch.md#r529-결과)
