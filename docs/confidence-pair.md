# 출처가 불확실할 때만 모델 안에서 두 보고를 합치면 어떨까

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/0ccb19c40d0d3dca004e2e73b7b191a907f241d6) · [입력과 코드 고정](https://github.com/JDeun/relational-tool-memory/commit/97583ecde628f7627f488d8d05332b6726097669) · [GB10 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/03d160e899571e4933fdadf28d58bfb5235628d4)

**어느 상황의 경험을 믿을지 구분하는 일은 유용했다.** 신뢰도만 다른 상황과 바꾸면 Qwen3.5-0.8B-Base와 Gemma 4 E2B 모두 512건당 평균 약 다섯 건을 더 틀렸다. 신뢰도가 맞게 주어져도 두 보고를 모델 안에서 합쳐야 더 정확하다는 근거는 얻지 못했다.

## 신뢰도는 어떻게 사용했나

[기존 이력에서 추정한 출처 신뢰도](evidence-confidence.md)를 처음 보는 수족관과 인쇄소의 16개 상황에 적용했다. 각 상황에서 같은 보고에 두 가지 질문을 한국어와 영어로 했다. 보고 쌍 네 개, 기관 두 곳까지 합해 512건이다. 정답과 두 언어의 사실 대응을 검산했고 이전 훈련·평가 자료와 같은 문장이 없음을 확인했다. [기존 판독기](training-or-inference.md)의 계수는 바꾸지 않았다.

첫 출처일 확률을 p라고 한다. 각 보고에서 얻은 어텐션 직후 잔차 x, 활성화 게이트 g, 상향 투영 u를 각각 p와 1−p로 평균한다. [17층 내부 후보](../research/evaluations/rtm_repair_memodayconfidencepair_layer.py)는 평균 게이트와 평균 상향 값의 원소별 곱을 하향 투영한 뒤 평균 잔차와 더한다. Gemma에서는 잔차를 더하기 전에 하향 투영을 정규화한다. p가 0이나 1이면 한 보고를 그대로 읽는다.

두 곱의 가중 평균에서 p(1−p)(g₁−g₂)⊙(u₁−u₂)를 빼도 같은 값이다. 모델 밖에서도 이 계산을 재현할 수 있다. GB10에서 아홉 가중치를 시험했고 첫 상황의 실제 블록에 적용한 결과는 Qwen에서 0.00000036, Gemma에서 0.000031 이내로 수동식과 맞았다. 지정하지 않은 위치와 미지정 일반 입력 24개의 다음 토큰 로짓은 그대로였다. 이 검사는 일반 대화의 품질 전체를 보장하지 않는다.

## 같은 정보로 비교한 결과

128개 이력에 여섯 변화 환경과 정상·일회성 오류·지속 오류를 균등 반영했다. 표는 512건당 평균 정답 수다. 표 안의 대조에도 같은 신뢰도와 보고를 사용할 기회를 주었다.

| 판독 방법 | Qwen | Gemma |
|---|---:|---:|
| 신뢰도에 따라 내부 결합 | 415.56 | 427.35 |
| 쓰기 끔 | 345.67 | 356.65 |
| 기존 내부 결합 hh | 411.79 | 424.20 |
| 직접 어텐션 x | 415.24 | 419.48 |
| 직접 블록 z | 405.90 | **428.53** |
| 결합으로 훈련한 판독기로 한 보고만 읽기 hz | **416.93** | 428.47 |
| x 점수를 신뢰도로 평균 | 415.24 | 419.09 |
| z 점수를 신뢰도로 평균 | 405.95 | 427.63 |
| hz 점수를 신뢰도로 평균 | 415.62 | 427.65 |
| 투영 전 곱을 평균 | 415.62 | 427.65 |
| 기존 내부 점수를 신뢰도로 평균 | 411.03 | 422.91 |
| 신뢰도만 다음 상황으로 순환 | 410.78 | 422.46 |
| 선택한 x와 평균 x를 함께 읽기 | 410.22 | 422.03 |
| 선택한 z와 평균 z를 함께 읽기 | 401.72 | 421.97 |

이력 128개와 상황 16개를 별도로 뽑되 비교 방법은 짝을 유지해 4,096회 재표집했다. 내부 후보의 개선 폭과 95% 구간은 다음과 같다.

| 비교 대상 | Qwen | Gemma |
|---|---:|---:|
| 신뢰도 순환 | +4.79 (3.65∼5.96) | +4.89 (3.83∼5.95) |
| 기존 내부 hh | +3.77 (−0.22∼8.33) | +3.16 (−1.80∼9.01) |
| 한 보고 hz | −1.36 (−2.96∼0.38) | −1.12 (−2.95∼0.69) |

신뢰도 배정은 두 모델 모두 사전 기준인 +1건과 양의 하한을 통과했다. 기존 내부 대비 +8건과 양의 하한은 달성하지 못했다. 외부에서 일회성 오류를 정정했다가 철회하면 두 모델 모두 같은 점수가 복원됐다. 정답이 주어진 정정은 주 평가에서 제외했다.

[묶음 처리 비용](confidence-cost.md)과 [한 건을 문장부터 처리한 비용](confidence-prompt.md)은 서로 다른 구간을 측정했다.

## 재현

저장본 검산은 CPU에서 진행한다. 새 측정은 다른 작업이 없는 GB10에서 CUDA PyTorch로 실행한다. QWEN_DIR와 GEMMA_DIR에는 각각 고정한 [Qwen 파일](../research/runtime/qwen35_checkpoint.py)과 [Gemma 파일](../research/evaluations/rtm_repair_memodayfocusgem_train.py)이 있는 경로를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9365 --last 9370
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayconfidencepair_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodayconfidencepair_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9365](../research-history/experience-trust-followup.md#r9365-수족관과-인쇄소의-새-두-질문) · [R9366](../research-history/experience-trust-followup.md#r9366-qwen의-아홉-가중치-개입) · [R9367](../research-history/experience-trust-followup.md#r9367-gemma의-아홉-가중치-개입) · [R9368](../research-history/experience-trust-followup.md#r9368-같은-출처-선택과-확신을-받는-열네-방식) · [R9369](../research-history/experience-trust-followup.md#r9369-확신을-알맞은-곳에-주는-효과와-결합의-한계) · [R9370](../research-history/experience-trust-followup.md#r9370-보고-대응부터-교차-재표집까지-다시-계산)
