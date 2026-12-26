# 백본과 크기를 바꾼 RTM 비교

## R671 사전 등록

동결 Qwen3.5-0.8B-Base를 대조로 두고 Qwen3.5-2B-Base·4B-Base, Gemma 4 E2B·E4B, OLMo 2 1B에 같은 RTM 판독 구조를 결합한다. 체크포인트 리비전은 실행 기록에 고정한다. 모델마다 텍스트 처리 블록의 중간 지점에 64차원 관계 벡터를 주입하고, 해당 은닉 차원에 맞춰 투영과 게이트를 학습한다. 원래 백본은 동결한다. 새 판독기를 학습하고 확률을 보정하는 데 고정 시드로 만든 합성 관계 분포만 쓴다. R669에서 실제로 봉인한 16개 스코프의 1,024개 보류 결과와 공개 일반 평가 문항은 학습과 보정에서 제외한다.

도구 예측은 동일한 R669 증거를 받은 직접 구조 계산, 경험 빈도, 같은 학습 관계 분포의 정확 합산, 분포를 텍스트로 읽은 같은 백본과 비교한다. 관계 입력을 공급하지 않은 백본과 기존 0.8B 제품 판독도 참고로 기록한다. 구조 계산 대비 Brier 감소 0.005 이상, 구조 계산과 경험 빈도 대비 개선의 쌍체 95% 구간 하한 양수, 새 구조군에서 두 비교보다 평균 열화 0을 효용 기준으로 둔다. 정확 합산 대비 추가 이득은 쌍체 구간으로 따로 판단한다. R669에서 관측한 결과를 재생하므로 새 백본의 첫 이식 시험이며, 새 모델마다 실제 고객 데이터와 새로운 공급자를 다시 실행하는 검증은 후속 단계에 해당한다.

일반 평가에는 [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) 영어 과학 공개 시험 128문항, [MMLU](https://huggingface.co/datasets/cais/mmlu) 공개 시험의 과목별 4문항, [Belebele](https://huggingface.co/datasets/facebook/belebele) 영어·한국어·일본어·스페인어의 언어별 64문항을 사용한다. 모든 문항은 고정된 해시 순서로 선택한다. 0-shot 객관식 정확도, 평균 로그 손실, 일반 경로의 전체 어휘 로짓 변경 최댓값을 기록한다. 같은 배치 설정에서 RTM 도구 판독을 실행하기 전과 실행한 후에 일반 경로 결과를 비교한다. 배포 경로의 격리 확인을 위해 모델마다 로짓이 정확히 일치해야 한다. 공개 점수는 이 표본과 채점 설정에 해당한다. 장치와 정밀도, 어댑터 크기, 도구 판독 시간도 남긴다.

### R671 결과

GB10 CUDA에서 세 모델 계열과 여섯 체크포인트에 어댑터를 직접 결합했습니다. 모델마다 공개 문항 612개의 일반 응답에서 RTM 도구 질의 전과 후의 전체 어휘 로짓이 일치했습니다. 정확도는 표본을 고정한 0-shot 정답 토큰 채점 결과입니다. 도구 Brier는 낮을수록 좋습니다.

| 동결 백본 | ARC /128 | MMLU /228 | Belebele /256 | 도구 RTM Brier | 별도 합성 보정 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B-Base | 85 | 112 | 149 | 0.17558 | 0.13807 |
| Qwen3.5-2B-Base | 105 | 153 | 187 | 0.21649 | 0.19497 |
| Qwen3.5-4B-Base | 116 | 185 | 206 | 0.24192 | 0.24503 |
| Gemma 4 E2B | 34 | 64 | 61 | 0.25044 | 0.26215 |
| Gemma 4 E4B | 30 | 54 | 58 | 0.22260 | 0.22134 |
| OLMo 2 1B | 41 | 82 | 83 | 0.21599 | 0.21932 |

같은 1,024건에서 구조 직접 계산은 0.17037, 경험 빈도는 0.15910, 학습 관계 분포의 정확 합산은 0.15242였습니다. 기존 Qwen 0.8B 배포 판독은 0.15242를 재현했습니다. 처음 사용한 이식 학습법은 기존 0.8B를 포함한 여섯 경우 모두 도구 채택 기준에 미달했습니다.

## R672 저정밀 판독의 신호 복구

R671의 첫 Qwen 2B에서는 보류 영역의 예측 확률이 10개 값에 집중됐고, 별도 합성 보정 문항에서도 평균 절대 오차가 0.19497이었습니다. 고정 백본에서 작은 메모리 개입이 저정밀 잔차와 출력층을 통과하면서 해상도를 잃는다는 가설을 세웁니다. Qwen 2B와 Gemma 4 E2B에서 도구 전용 두 로짓을 FP32로 계산하고, 네 고정 접두사의 로짓 미분에서 최소노름 주입 방향을 초기화합니다. 투영 노름 한계는 2.0, 초기화 뒤 학습률은 0.0004로 고정합니다. 합성 데이터 시드는 R671과 분리하고 일반 응답은 원래 출력층을 사용합니다.

합성 보정 보류 표본의 평균 절대 오차가 각 R671 기준보다 0.05 이상 줄어야 판독 신호를 복구한 후보로 기록합니다. R669의 서명 결과에서는 R671과 같은 효용 기준으로 재생 검증합니다. 이 변경은 출력 정밀도·초기화·크기 제한을 함께 바꾼 진단입니다. 같은 보류 기록으로 사후 후보를 확인하는 재생 평가이므로 채택하려면 독립 공급자의 새 보류 결과가 필요합니다.

Gemma E2B의 공통 객관식 점수가 낮게 나온 원인도 확인합니다. 각 공개 시험의 고정 순서 첫 16개에서 Gemma 토크나이저의 기본 특수 토큰 설정과 R671 설정을 비교합니다. 이 부가 진단은 도구 판독 학습과 R671의 고정 채점에는 관여하지 않습니다.

### R672 결과

| 백본 | 합성 보류 MAE 변화 | 서명 도구 보류 Brier 변화 | 도구 효용 기준 |
| --- | ---: | ---: | --- |
| Qwen3.5-2B-Base | 0.19497 → 0.02693 | 0.21649 → 0.15442 | 통과 |
| Gemma 4 E2B | 0.26215 → 0.15965 | 0.25044 → 0.19264 | 미달 |

Qwen 2B의 Brier 개선에 대한 쌍체 95% 구간은 구조 직접 계산 대비 [0.01153, 0.02039], 경험 빈도 대비 [0.00217, 0.00716]이었습니다. 미학습 구조에서도 각각 0.01018과 0.01029 개선됐습니다. 같은 관계 분포를 정확히 합산한 방식의 Brier 0.15242가 Qwen 2B 판독보다 0.00200 더 낮았습니다. 두 후보 모두 합성 보정 개선 하한 0.05를 넘었고 일반 질의의 전체 로짓을 보존했습니다. 이번 Qwen 2B 통과는 기존에 봉인한 도구 결과의 재생 평가에 해당합니다. [채점 결과](../research/results/rtm-autoresearch-671-cross-backbone.json) · [보류 요청별 예측](../research/results/rtm-autoresearch-671-cross-backbone-replays.json.gz)

## R673 백본 토크나이저 기본값으로 전체 문항 재채점

R672의 Gemma 진단에서는 같은 96문항에 토크나이저 기본값을 쓰자 26개에서 57개 정답으로 늘었습니다. 여섯 백본에서 공개 문항 612개 전체의 토큰을 다시 대조합니다. 후보 답변 위치를 보존하는 기본 시작 토큰이 추가되는 백본은 전 문항의 점수와 로짓을 다시 계산합니다. 변경이 없는 백본은 두 설정의 토큰이 완전히 같음을 확인하고 R671 결과를 사용합니다. 새 일반 점수도 어댑터 도구 질의 전후로 비교합니다. R671과 R672의 도구 판독 학습과 도구 예측 점수는 그대로 보고합니다.

### R673 결과

Gemma E2B와 E4B의 기본 토크나이저는 612문항 모두에 시작 토큰 ID 2를 추가했습니다. 전체 재채점에서도 도구 예측 64건을 사이에 넣기 전과 후의 일반 질의 로짓이 일치했습니다. 세 Qwen과 OLMo의 문항 토큰은 R671 설정과 백본의 기본 설정에서 동일했습니다. 공개 표본의 최종 정답 수는 다음과 같습니다.

| 백본 | ARC /128 | MMLU /228 | Belebele /256 |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B-Base | 85 | 112 | 149 |
| Qwen3.5-2B-Base | 105 | 153 | 187 |
| Qwen3.5-4B-Base | 116 | 185 | 206 |
| Gemma 4 E2B | 76 | 126 | 148 |
| Gemma 4 E4B | 103 | 164 | 182 |
| OLMo 2 1B | 41 | 82 | 83 |

두 Gemma의 언어별 점수와 시작 토큰 대조는 원본 보고서에 기록했습니다. Gemma E2B의 공개 일반 점수에는 R672 어댑터의 보존 검사 결과를 사용했습니다. E4B에는 R671 어댑터를 사용했습니다. [최종 언어별 점수와 토큰 대조](../research/results/rtm-autoresearch-673-native-tokenizer-qa.json)

## 재현

공개 입력 디렉터리에 고정한 ARC-Challenge Parquet 파일을 `arc.parquet`, MMLU 전체 과목 공개 시험 파일을 `mmlu.parquet`, 해당 리비전을 `mmlu-revision`으로 둡니다. [ARC 고정 파일](https://huggingface.co/datasets/allenai/ai2_arc/blob/16644173ab25fa007c815e3204a8b59a4034ba1b/ARC-Challenge/test-00000-of-00001.parquet) · [MMLU 고정 리비전](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all)

Belebele의 네 JSONL 파일은 원래 파일명을 사용합니다. 체크포인트에는 판독기에 선언한 고정 리비전을 받습니다. 새 체크포인트를 가져올 때는 모델 저장소 `repo`, 리비전 `revision`, 받았던 파일명 배열 `files`를 `rtm-source.json`에 기록합니다. 1단계는 Parquet를 읽는 PyArrow가 필요합니다. 고정 공개 문항의 텍스트는 결과 저장소에 포함하지 않습니다. [Belebele 고정 리비전](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data) · [백본 리비전과 실행 코드](../research/evaluations/rtm_cross_backbone_evaluation.py)

```sh
export PYTHONPATH=".:tests:research/runtime:research/evaluations"
python research/evaluations/rtm_cross_backbone_fixtures.py \
  --archive research/results/rtm-autoresearch-669-product-evidence-gb10.json.gz \
  --weights research/models/rtm-paired-revision.safetensors \
  --public "$PUBLIC_DATA" --output /tmp/rtm-r671-fixtures.json
python research/evaluations/rtm_cross_backbone_evaluation.py \
  --model gemma-e2b --checkpoint "$CHECKPOINT" --release "$(git rev-parse HEAD)" \
  --fixtures /tmp/rtm-r671-fixtures.json --bridge-output /tmp/rtm-gemma-e2b.safetensors \
  > /tmp/rtm-gemma-e2b.json
python research/evaluations/rtm_cross_backbone_evaluation.py \
  --fixtures /tmp/rtm-r671-fixtures.json --audit /tmp/rtm-gemma-e2b.json
```

두 번째 명령에 `--precise-tool-head`를 추가하면 R672를 실행합니다. R671과 R672에서 일반 질의와 도구 질의는 같은 베이스 체크포인트를 사용합니다. 실험 어댑터는 기존 배포용 가중치와 별도입니다. 해당 어댑터와 평가 기록으로 다음과 같이 기본 토크나이저를 확인합니다.

```sh
python research/evaluations/rtm_cross_backbone_native_qa.py \
  --checkpoint "$CHECKPOINT" --release "$(git rev-parse HEAD)" \
  --fixtures /tmp/rtm-r671-fixtures.json --bridge /tmp/rtm-gemma-e2b.safetensors \
  --report /tmp/rtm-gemma-e2b.json
```

## R674 새 공급자의 전향 평가 등록

두 새 네임스페이스에서 OpenAPI·MCP 스코프 16개를 구성합니다. base32 대소문자, Decimal 정밀도, JSON 제어 문자, XZ 스트림 종료를 실제 표준 라이브러리로 확인합니다. 스코프별로 버전 전후 정책 인스턴스 8개와 별도 보류 인스턴스 64개를 고정합니다. 먼저 승인 검사와 별도 파서 프로필에서 실제 개입 결과를 서명하고, 목표 프로필은 결과 공개 단계까지 공급자에서 거부합니다. 기존 0.8B 제품 판독과 고정한 R672 Qwen 2B·Gemma E2B 판독에 같은 근거를 제공합니다. 세 방식과 정확 합산·직접 구조·경험 빈도 확률이 모두 봉인된 뒤에만 별도 공급자 프로세스를 열어 목표 프로필 1,024건을 실행합니다.

모델은 R672 가중치와 보정을 그대로 사용합니다. 직접 구조 및 경험 빈도 대비 Brier 개선의 쌍체 95% 구간 하한, 구조 대비 최소 개선 0.005, 미학습 구조에서 두 비교군보다 평균 열화 없음, 무보류 예측을 효용 기준으로 둡니다. 동결한 Qwen 2B는 기존 0.8B 제품과의 Brier 차이에 대해 0.005 비열등성 허용 폭을 함께 기록합니다. 고객 자료는 포함하지 않습니다.

새 공급자의 보류 결과에 접근하기 전에 후보 범위를 고정합니다. R675의 기존 기록 재생에서 효용 기준을 통과한 OLMo 2 1B의 어댑터와 보정도 함께 봉인합니다. R674에 추가하는 OLMo의 가중치 SHA-256은 `a728f3d173e58ea4ae86f431d99c042ffe16217046594a56b97e3d38ff334840`입니다. 세 후보와 기존 0.8B 제품의 확률을 같은 요청 순서에 결합합니다.

`rtm_fresh_backbone_trial.py`의 `prepare`, `predict`, `freeze`는 공개 전에 실행합니다. `freeze`가 기록한 공동 SHA-256을 GitHub에 등록한 뒤 `outcome --published-seal`에 전달합니다. 결과 공급자는 공동 봉인에 연결한 결과에 서명하고 `audit`가 요청·출처·리비전·봉인을 다시 검증해 쌍체 차이를 계산합니다. [단계별 실행 코드](../research/evaluations/rtm_fresh_backbone_trial.py)

### R674 결과

GB10의 통제 OpenAPI·MCP 공급자에서 16개 스코프의 1,024건을 모두 실행했습니다. 세 후보와 기존 배포 판독은 목표 결과 확인 전에 예측을 등록했고 전 건에서 확률을 제출했습니다. 아래 차이는 각 대조군의 Brier에서 후보의 Brier를 뺀 값입니다. 구간은 분할별 스코프와 도구 묶음을 재표집한 쌍체 95% 구간입니다. [결과 공개 전 GitHub 커밋](https://github.com/JDeun/relational-tool-memory/commit/ab6badfb10da53844fdda57a4546ed014c620949) · [예측 봉인](../research/results/rtm-autoresearch-674-forecast-commitment.json)

| 판독 | Brier | 구조 대비 개선 [95% 구간] | 경험 빈도 대비 개선 [95% 구간] | 효용 기준 |
| --- | ---: | ---: | ---: | --- |
| 기존 Qwen 0.8B 제품 | 0.16985 | 0.01224 [0.00713, 0.01737] | 0.00272 [−0.00016, 0.00560] | 미달 |
| Qwen 2B | 0.17123 | 0.01086 [0.00531, 0.01643] | 0.00134 [−0.00183, 0.00453] | 미달 |
| OLMo 2 1B | 0.17208 | 0.01001 [0.00445, 0.01559] | 0.00049 [−0.00275, 0.00367] | 미달 |
| Gemma 4 E2B | 0.19546 | −0.01337 [−0.01865, −0.00804] | −0.02289 [−0.02766, −0.01817] | 미달 |

동일 증거의 직접 구조 계산은 0.18209, 경험 빈도는 0.17257, 학습된 관계 분포의 정확 합산은 0.16981이었습니다. Qwen 2B는 기존 제품 대비 차이의 하한 −0.00238로 사전 허용 폭 −0.005 안에 들었습니다. 기존 제품과 Qwen 2B·OLMo 2 1B의 경험 빈도 대비 구간에는 0이 포함됐습니다. 학습된 관계를 읽는 가치는 구조 계산 대비 재현됐고, 백본 내부 판독이 같은 분포의 정확 합산보다 추가로 개선한다는 근거는 확보하지 못했습니다. [채점표](../research/results/rtm-autoresearch-674-fresh-tool-gb10.json) · [서명된 예측·실행 증거](../research/results/rtm-autoresearch-674-fresh-tool-evidence-gb10.json.gz)

채점 후 도구별로 분해하니 Qwen 2B와 OLMo 2 1B의 경험 빈도 대비 점수 방향이 도구에 따라 달랐습니다. JSON 제어 문자에서는 경험 빈도 `0.15280`, Qwen `0.14792`, OLMo `0.14867`이었고 base32 대소문자에서는 각각 `0.15772`, `0.16215`, `0.16253`이었습니다. 전송별 512건에서도 두 후보의 Brier는 OpenAPI에서 경험 빈도보다 낮았고 MCP에서 높았습니다. 이 분해는 후속 검증을 위한 진단이며 위 채택 기준은 전체 봉인 표본으로 판정했습니다.

기존 R669 실행기는 이전 원본 채점 결과를 그대로 재현했습니다. R674에서 GB10과 Mac이 다시 계산한 관계 질량의 차이는 최대 `2.22e-16`이었습니다. 감사에서는 봉인 해시와 서명을 그대로 확인하고, 재계산한 확률에 기존 대조 검증과 같은 절대 허용 오차 `1e-12`를 적용합니다. 두 장치의 감사 출력이 바이트 단위로 일치했습니다.

```sh
export PYTHONPATH=".:tests:research/runtime:research/evaluations"
python research/evaluations/rtm_fresh_backbone_trial.py \
  --revision-weights research/models/rtm-paired-revision.safetensors \
  audit --inputs research/results/rtm-autoresearch-674-fresh-tool-evidence-gb10.json.gz
```

## R675 더 큰 백본의 이식 등록

R672 판독 학습법을 Qwen3.5 4B, Gemma 4 E4B, Gemma 4 12B, OLMo 2 1B와 OLMo 3 7B에 같은 합성 분포로 적용합니다. 기존에 봉인한 R669 요청으로 우선 효용을 재생 검증합니다. 과학·지식·다국어 점수는 모델의 기본 토크나이저를 사용하는 R673 설정으로 채점합니다. 새 독립 결과를 본 뒤 학습 설정을 고르지 않습니다.

R675는 위 재현 절차에서 `--precise-tool-head --extended`를 함께 전달합니다. 모델별 체크포인트는 평가 코드의 `MODEL_REVISION`과 같아야 하며, `--bridge-output`의 가중치와 표준 출력의 보고서를 다음 평가에 함께 사용합니다.

### R675 결과

GB10에서 다섯 백본 모두 기존 R669 보류 기록의 구조 계산과 경험 빈도 대비 툴 예측 기준을 통과했습니다. 각 모델에서 일반 문항 612개의 답변 위치에서 전체 어휘 로짓이 같았습니다. 도구 시험의 근거 없는 백본, 동일 분포를 텍스트로 전달한 백본, 동일 분포의 정확 합산도 함께 보존했습니다. [전체 점수·보정 계수](../research/results/rtm-autoresearch-675-extended-backbones-gb10.json) · [요청별 보류 예측](../research/results/rtm-autoresearch-675-extended-backbones-evidence-gb10.json.gz)

| 백본 | ARC /128 | MMLU /228 | Belebele /256 | RTM 도구 Brier | 합성 보정 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| OLMo 2 1B | 41 | 82 | 83 | 0.15507 | 0.02987 |
| Qwen3.5 4B | 116 | 185 | 206 | 0.15563 | 0.03490 |
| Gemma 4 E4B | 103 | 164 | 182 | 0.15588 | 0.03078 |
| OLMo 3 7B | 100 | 149 | 176 | 0.15535 | 0.02943 |
| Gemma 4 12B | 110 | 176 | 205 | 0.15527 | 0.02608 |

동일 증거의 구조 계산은 `0.17037`, 경험 빈도는 `0.15910`, 학습된 관계 분포의 정확 합산은 `0.15242`였습니다. 12B까지 관계 벡터 주입이 작동했고, 모델 크기에 따른 도구 예측 오차의 일관된 순서는 관측되지 않았습니다. 이 수치는 기존 기록 재생에서 확인한 효용입니다.

## R676 수학 생성 벤치마크 등록

[OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k)의 고정 리비전에서 해시 순서로 학습 분할 예시 네 개와 시험 분할 48개를 고릅니다. 모델의 기본 시작 토큰, 동일한 네 예시, 탐욕적 토큰 선택과 최대 192개 생성 토큰을 사용합니다. 각 요청은 마지막 `####`의 수치로 채점합니다. 도구 관계 판독 전후에 수학 답과 생성 토큰을 비교합니다. 네 예시와 고정 표본을 사용한 진단으로 기록합니다.

GSM8K `main`을 고정 리비전에서 받아 각각 `train.parquet`, `test.parquet`로 두고, 리비전은 `revision` 파일에 적습니다. 도구 출제는 위 R669 재현 단계의 `rtm-r671-fixtures.json`을 사용합니다. [GSM8K 고정 리비전](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main)

```sh
export PYTHONPATH=".:tests:research/runtime:research/evaluations"
python research/evaluations/rtm_math_generation_isolation.py prepare \
  --source "$GSM8K" --output /tmp/rtm-gsm8k-fixtures.json
python research/evaluations/rtm_math_generation_isolation.py evaluate \
  --model "$MODEL" --checkpoint "$CHECKPOINT" --bridge "$BRIDGE" --report "$REPORT" \
  --fixtures /tmp/rtm-gsm8k-fixtures.json --tool-fixtures /tmp/rtm-r671-fixtures.json \
  --release "$(git rev-parse HEAD)"
```

### R676 결과

GB10 CUDA에서 여덟 백본으로 같은 GSM8K 시험 문항을 각각 48건 생성했습니다. 각 백본에서 RTM 관계 판독 64건을 사이에 실행한 뒤 일반 경로로 같은 수학 문항을 다시 생성했습니다. 384건 모두 생성 토큰이 정확히 일치했습니다. 배치 크기는 12였으며 이 결과가 검증하는 설정은 고정한 네 예시와 생성 한도 192토큰입니다. [모델별 생성 점수](../research/results/rtm-autoresearch-676-gsm8k-generation-gb10.json) · [요청 해시와 채점한 응답](../research/results/rtm-autoresearch-676-gsm8k-generation-evidence-gb10.json.gz)

| 백본 | 호출 전 정답 /48 | 호출 후 정답 /48 | 토큰 일치 /48 | 수치 파싱 /48 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5 0.8B | 19 | 19 | 48 | 44 |
| Qwen3.5 2B | 26 | 26 | 48 | 44 |
| Qwen3.5 4B | 39 | 39 | 48 | 45 |
| Gemma 4 E2B | 11 | 11 | 48 | 46 |
| Gemma 4 E4B | 27 | 27 | 48 | 46 |
| Gemma 4 12B | 31 | 31 | 48 | 45 |
| OLMo 2 1B | 11 | 11 | 48 | 46 |
| OLMo 3 7B | 31 | 31 | 48 | 42 |

Qwen 0.8B에는 R671 실험 어댑터를, Qwen 2B와 Gemma E2B에는 R672 어댑터를, 나머지 다섯 백본에는 R675 어댑터를 사용했습니다. 고정 리비전의 Parquet에서 문항 선택을 재현하고, 보존한 답안의 마지막 수치와 문항별 채점을 다시 확인했습니다.

## R677 큰 백본의 전향 평가 등록

R674에서 Qwen 2B와 OLMo 2 1B의 구조 대비 이득이 재현됐지만, 경험 빈도 비교 기준은 충족되지 않았습니다. Qwen 4B·Gemma E4B·OLMo 3 7B·Gemma 12B의 R675 어댑터와 합성 보정을 그대로 사용해 별도의 1,024건에서 평가합니다. IP 네트워크 호스트 비트, Base64 알파벳, 쿼리의 누락 값, BZ2 스트림 종료를 쓰는 새 OpenAPI·MCP 스코프 16개를 구성합니다. R674와 다른 승인 등록, 공급자 키와 정책 인스턴스를 사용합니다. 입력 준비 단계에서는 목표 실행을 거부합니다. 네 후보의 가중치 해시를 등록하고 예측을 GitHub에 봉인한 뒤 목표 공급자를 개방합니다.

기존 Qwen 제품, 동일 증거의 직접 구조 계산, 경험 빈도, 학습된 관계 분포의 정확 합산을 함께 채점합니다. 도구 판독 효용과 기존 제품 대비 0.005 비열등성의 기준은 R674와 같습니다. 정확 합산 대비 개선의 쌍체 구간으로 백본 내부 판독의 추가 이득을 별도로 판단합니다. R674 결과는 이 후보들의 보정에 사용하지 않습니다.

### R677 결과

새 OpenAPI·MCP 스코프 16개에서 네 후보의 확률과 비교군을 먼저 봉인한 뒤 1,024건을 실제 실행했습니다. 네 후보가 전 건에서 확률을 제출했고, 새 구조군에서도 두 대조군보다 평균 오차가 낮았습니다. 기존 제품의 Brier는 `0.14854`, 학습된 관계 분포의 정확 합산은 `0.14855`, 경험 빈도는 `0.15929`, 직접 구조 계산은 `0.16471`이었습니다. Mac과 GB10에서 서명된 기록을 독립 채점한 출력이 바이트 단위로 일치했습니다. [결과 공개 전 GitHub 커밋](https://github.com/JDeun/relational-tool-memory/commit/866aefdc234422b82c354969520a2012c95cedad) · [예측 봉인](../research/results/rtm-autoresearch-677-forecast-commitment.json)

| 후보 | Brier | 구조 대비 개선 [95% 구간] | 경험 빈도 대비 개선 [95% 구간] | 제품 대비 비열등성 |
| --- | ---: | ---: | ---: | --- |
| Qwen3.5 4B | 0.15228 | 0.01243 [0.00675, 0.01813] | 0.00702 [0.00415, 0.00993] | 미달 |
| Gemma 4 E4B | 0.15164 | 0.01307 [0.00761, 0.01850] | 0.00765 [0.00487, 0.01045] | 통과 |
| OLMo 3 7B | 0.15128 | 0.01343 [0.00807, 0.01882] | 0.00802 [0.00529, 0.01068] | 통과 |
| Gemma 4 12B | 0.15097 | 0.01374 [0.00846, 0.01907] | 0.00833 [0.00564, 0.01097] | 통과 |

네 후보 모두 구조 및 경험 빈도 대비 효용 기준을 통과했습니다. Qwen 4B의 제품 대비 개선 하한은 `−0.00506`으로 허용 폭 `−0.005`에 미달했습니다. 나머지 세 후보의 하한은 Gemma E4B `−0.00409`, OLMo 3 7B `−0.00384`, Gemma 12B `−0.00336`이었습니다. 정확 합산을 대조로 두면 네 후보의 개선 구간이 모두 음수였습니다. R674의 경험 빈도 비교 미달과 함께 보면 새 도구에서의 효용은 입력 분포에 따라 달랐습니다. 이 판정은 새 백본의 통제 시험에 해당하며 제품 채택 근거는 [승인 배포 범위](../docs/commercial-readiness.md)에 기록합니다. [채점표](../research/results/rtm-autoresearch-677-fresh-tool-gb10.json) · [서명된 예측·실행 증거](../research/results/rtm-autoresearch-677-fresh-tool-evidence-gb10.json.gz)

전송별 512건으로 나눠도 네 후보가 모두 두 직접 대조군보다 낮은 Brier를 기록했습니다. 경험 빈도 대비 평균 개선은 OpenAPI에서 `0.00727`–`0.00875`, MCP에서 `0.00677`–`0.00790`이었습니다. 통계적 채택 기준에는 위의 전체 봉인 표본을 사용했습니다.

```sh
export PYTHONPATH=".:tests:research/runtime:research/evaluations"
python research/evaluations/rtm_fresh_backbone_trial.py \
  --cohort 677 --revision-weights research/models/rtm-paired-revision.safetensors \
  audit --inputs research/results/rtm-autoresearch-677-fresh-tool-evidence-gb10.json.gz
```
