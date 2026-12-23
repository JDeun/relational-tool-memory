# 질문과 보고를 분리하면 내부 기억이 더 유용해질까

관현악단과 숙소의 가상 규정에서 한 질문에 두 기관이 서로 다른 보고를 믿도록 했다. **단일 벡터로 더했던 이전 방식보다 21건을 더 맞혔다.** 같은 자료로 질문과 선택한 보고를 직접 읽는 방식에는 4건 뒤졌다.

[사전 기준](https://github.com/JDeun/relational-tool-memory/commit/2d32ab150b7a56b0e7cdc60dee790d48fbf110b9) · [판독 전 상태 고정](https://github.com/JDeun/relational-tool-memory/commit/7dfb0f2669b27ac336dfaa45c37e79772c882a7c) · [새 규정 재시험](gate-only.md)

## 모델에서 바꾼 부분

동결한 Qwen3.5-0.8B-Base의 17번째 블록에서 질문 마지막 위치의 어텐션 후 잔차를 x, 두 단계 경험에서 선택한 보고 구간의 평균을 r로 둔다. 질문이 무엇을 통과시킬지 정하고 보고는 그 통로에 값을 제공한다.

```text
h(x,r) = x + D(SiLU(G(N(x))) ⊙ U(N(r)))
```

N은 MLP 앞 정규화, G·U·D는 각각 게이트·값·출력 변환이다. 해당 위치의 U 입력만 교체했다. 이전 훈련 자료로 맞춘 언어별 선형 판독기는 h와 r을 함께 읽는다. 내부 경로를 검증할 때는 판독기와 별도로 전달한 보고 r을 그대로 두고 U에만 질문 또는 반대 보고를 넣었다. 직접 비교에는 각각 따로 학습한 판독기를 허용했다.

## 정상과 오염, 정정 후 정답 수

| 512건 기준 | 정상 | 오염 | 정정 |
|---|---:|---:|---:|
| 내부 게이트와 보고 | 361 | 331 | 361 |
| 같은 판독기에서 내부 쓰기 제거 | 293 | 277 | 293 |
| 내부에만 반대 출처 | 354 | 336 | 354 |
| 출처를 양쪽 모두에서 제거 | 282 | 282 | 282 |
| 질문·보고 직접 | 365 | 333 | 365 |
| 원래 MLP·보고 직접 | 365 | 335 | 365 |
| 게이트와 값 교환 | 364 | 328 | 364 |
| 내부만 판독 | 377 | 337 | 377 |
| 합산 후 MLP | 340 | 316 | 340 |
| 보고만 판독 | 324 | 294 | 324 |

32개 규정을 4,096번 짝 재표집했다. 주 경로가 내부 제거보다 68건 앞섰고 95% 구간은 50∼87건이었다. 내부만 반전하면 차이가 7건으로 줄고 구간은 −4∼18건이다. 기관별 답이 달라야 하는 128쌍에서 실제로 다르게 답한 경우는 51쌍, 양쪽 정답은 43쌍이었다. 사전 기준 64쌍과 80쌍에 미달했다.

첫 묶음의 실제 모듈 개입과 상태 재계산이 일치했고 일반 입력 24개 다음 토큰 점수 변화는 없었다. 이 진단만으로 일반 능력 보존 전체를 판정할 수 없다. 내부만 판독한 377건은 여러 대조에서 발견한 탐색 결과다. [신뢰도 적용과 비용](soft-source.md)은 주 경로 361건을 사용한다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9223 --last 9229
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaygate_train.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaygate_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9223](../research-history/experience-trust-followup.md#r9223-관현악단과-숙소의-새-규정을-두-기관에-배정했다) · [R9224](../research-history/experience-trust-followup.md#r9224-질문의-게이트와-보고의-값-변환을-분리했다) · [R9225](../research-history/experience-trust-followup.md#r9225-일곱-판독기를-이전-훈련-자료에만-맞췄다) · [R9226](../research-history/experience-trust-followup.md#r9226-실제-모델-경로와-저장-상태로-계산한-답-위치를-비교했다) · [R9227](../research-history/experience-trust-followup.md#r9227-외부의-보고를-고정하고-내부의-출처만-바꿨다) · [R9228](../research-history/experience-trust-followup.md#r9228-분리한-게이트가-합산을-앞섰지만-직접-판독을-넘지-못했다) · [R9229](../research-history/experience-trust-followup.md#r9229-두-기관의-충돌과-복원-여부를-다시-계산했다)
