# 질문 안에서 달라지는 답에 학습 가중치를 더 주면

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/8426c3be21e6bcb934c1ec6c023456c88262cc1c) · [자료와 계수 고정](https://github.com/JDeun/relational-tool-memory/commit/e9df900fe439adc090c078d78ab34e08f96ebf65) · [두 모델 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/3b792e5664018da9442f4ee140049d7956d24169)

**질문별로 보고 사이의 차이를 강조해도 새 문항에서 정확도가 오르지 않았다.** Qwen은 7건, Gemma는 6건 줄었다. 기존 계수를 유지하면서 추론 때 선택한 보고 하나만 읽는 방법은 두 모델 모두에서 대체 기준을 통과했다.

## 고정한 자료와 손실

[앞선 시험](gemma-pair.md)의 훈련 상태와 언어별 표준화, 절편, 릿지 규제는 유지했다. 같은 질문의 네 쌍에 각각 출처가 두 개씩 있다. 오차 벡터 e를 질문별 여덟 행의 평균으로 바꾸는 직교 투영을 P라고 하자. 새 목적함수는 기존 제곱 오차에 3‖(I−P)e‖²를 추가한다. P² = P이고 P의 전치가 P이므로 (2I−P)ᵀ(2I−P) = I + 3(I−P)다. 따라서 표준화한 입력과 중심화한 정답 양쪽에 2I−P를 적용해 같은 릿지를 풀 수 있다.

두 모델에서 내부와 직접 네 경로에 동일하게 적용하고 계수를 먼저 고정했다. 천문관과 공동 제작실 각 여덟 상황, 한영 두 언어와 두 질문을 사용했다. 오염과 정정에도 같은 계수를 썼다. 95% 구간은 16개 상황을 4,096회 짝 재표집해 구했다.

| 512건 기준 | Qwen3.5-0.8B-Base | Gemma 4 E2B |
|---|---:|---:|
| 기존 내부 | 405 | 448 |
| 가중 학습 내부 | 398 | 442 |
| 변화와 95% 구간 | −7 (−18∼+6) | −6 (−22∼+9) |
| 기존 직접 네 방식 중 최고 | 426 | 446 |
| 가중 직접 네 방식 중 최고 | 402 | 446 |
| 기존 내부 계수로 한 보고만 읽기 | 414 | 454 |

가중 학습은 +8건과 양의 구간 하한을 요구한 주 비교에 모두 미달했다. 기존 Gemma 내부가 최고 직접 방식보다 2건 앞선 차이의 구간도 −7∼+11건이었다. 두 모델 모두 원래 내부의 점수는 근거 정정 후 복원됐다. 오염 중 원래 내부 정답은 각각 323건과 354건이었다.

## 다음 시험으로 이어진 관찰

기존 내부 판독 계수를 선택 보고의 원래 블록 출력에 적용했다. 선택 보고 하나만으로 게이트와 값을 만들면 같은 블록의 직접 계산과 식이 같다. 내부 대비 Qwen +9건(+2∼+17), Gemma +6건(−2∼+14.625)이었다. 같은 보고를 고른 채 상대만 바꿀 때 판정이 바뀐 횟수는 256쌍 중 각각 3쌍과 8쌍에서 0쌍으로 줄었다.

이 경로는 추론할 때 관계 기록으로 출처를 고르지만 두 보고의 내부 결합을 생략한다. 이득이 훈련에 쓰인 표현 때문인지 [새 문항에서 학습과 추론을 교차한 시험](training-or-inference.md)으로 확인했다.

## 재현

저장한 원본을 이용한 재계산은 CPU에서 실행한다. 새 측정에는 단독 GB10과 CUDA PyTorch가 필요하다. `QWEN_DIR`에는 [고정한 Qwen3.5-0.8B-Base](../research/runtime/qwen35_checkpoint.py)의 로컬 경로를 지정한다. `GEMMA_DIR`에는 [Gemma 4 E2B 검증 코드](../research/evaluations/rtm_repair_memodayfocusgem_train.py)의 파일과 리비전에 맞는 체크포인트를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9316 --last 9322
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfreshpair_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodayfreshpair_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9316](../research-history/experience-trust-followup.md#r9316-천문관과-공동-제작실의-새-평가-자료) · [R9317](../research-history/experience-trust-followup.md#r9317-같은-질문-안의-오차-차이-강조) · [R9318](../research-history/experience-trust-followup.md#r9318-천문관과-공동-제작실의-qwen-상태) · [R9319](../research-history/experience-trust-followup.md#r9319-천문관과-공동-제작실의-gemma-상태) · [R9320](../research-history/experience-trust-followup.md#r9320-같은-계수로-한-보고만-읽기) · [R9321](../research-history/experience-trust-followup.md#r9321-질문별-가중-훈련-기각) · [R9322](../research-history/experience-trust-followup.md#r9322-가중-훈련과-대체-판정-검산)
