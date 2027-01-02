# 학습과 추론 중 언제 두 보고를 함께 읽을까

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/d07c982362f68651f8352876a49123704bd264dd) · [새 문항 고정](https://github.com/JDeun/relational-tool-memory/commit/9ac02866944ff138d3f2a5476d6417d907c1a7c3) · [두 모델 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/e00794d3fe939bb7d0b3c46409b13ddf64fa3662)

**기록관과 야영장 시험에서는 두 모델 모두 추론 때 선택한 보고 하나로 바꿔도 등록한 품질 기준을 지켰다.** 같은 추론 방식에서 두 보고로 훈련한 효과는 Qwen −2건, Gemma +14건이었다. 두 모델 모두 신뢰구간 하한이 0을 넘지 못했다.

## 어느 계산을 바꿨나

[직전 시험](question-training.md)의 가중 학습은 제외하고 원래 계수를 고정했다. 새 기록관과 야영장 각 여덟 상황에서 두 기관의 개별 기록과 관계를 똑같이 연결했다. 한영 두 언어, 두 질문과 보고 쌍 네 개를 유지했다. 판독기가 읽는 상태만 바꿨다. h는 선택한 보고와 두 보고 평균을 모델 안에서 결합한 상태다. z는 선택한 보고 하나의 원래 블록 출력이다. 첫 글자는 학습, 둘째 글자는 추론에 사용한 상태를 나타낸다.

| 판독 경로 | Qwen 정상 / 512 | Gemma 정상 / 512 | Qwen 오염 | Gemma 오염 |
|---|---:|---:|---:|---:|
| hh · 학습과 추론에서 두 보고 결합 | 359 | 449 | 313 | 355 |
| hz · 학습에서만 두 보고 결합 | 366 | 454 | 318 | 356 |
| zh · 추론에서만 두 보고 결합 | 365 | 423 | 315 | 357 |
| zz · 선택한 보고의 원래 블록 | 368 | 440 | 318 | 352 |
| 직접 어텐션 | 372 | 436 | 316 | 352 |
| 어텐션과 평균 | 362 | 432 | 310 | 352 |
| 블록과 평균 | 359 | 433 | 317 | 351 |
| 내부 쓰기 제거 | 308 | 360 | 308 | 360 |

정답은 근거가 잘못됐을 때도 원래대로 유지했다. 두 모델에서 열두 경로의 점수가 정정 후 정확히 복원됐다. 개입이 없는 24개 입력의 다음 토큰 로짓은 같았다.

## 같은 계산량에서의 차이

두 모델은 따로 판정했다. 아래 수치는 512건당 정답 수 차이와 16개 상황을 4,096회 짝 재표집한 95% 구간이다. 하나의 상황에 속한 언어와 기관과 질문을 항상 같이 뽑았다.

| 효과 | Qwen3.5-0.8B-Base | Gemma 4 E2B |
|---|---:|---:|
| 한 보고로 추론할 때 학습 효과 hz−zz | −2 (−6∼0) | +14 (0∼+28) |
| 두 보고로 학습했을 때 추론 효과 hh−hz | −7 (−17∼+1) | −5 (−11∼0) |
| 한 보고로 학습했을 때 추론 효과 zh−zz | −3 (−10∼+5) | −17 (−28∼−6) |
| 두 보고로 추론할 때 학습 효과 hh−zh | −6 (−14∼+2) | +26 (+18∼+33) |
| 두 효과의 상호작용 | −4 (−12∼+4) | +12 (0∼+24) |
| hz−직접 어텐션 | −6 (−20∼+10) | +18 (−2∼+38) |
| hz−어텐션과 평균 | +4 (−14∼+21) | +22 (+3∼+42) |
| hz−블록과 평균 | +7 (−4∼+17) | +21 (+11∼+32) |
| 오염 중 hz−hh | +5 (−3∼+15) | +1 (−5∼+7) |

## 무엇을 유지할까

- **한 보고로 대체할 근거가 있다.** hz−hh의 하한은 각각 −1건과 0건으로 허용치 −4건을 지켰다. [상대 보고 교체](report-key.md)로 인한 판정 전환은 256쌍 중 5쌍과 11쌍에서 모두 0으로 줄었다. 오염 중 차이의 점추정도 −4건 이상이었다. 이 기준은 해당 두 경로의 비교에 한정된다. Gemma의 오염 중 차이 구간은 −5건까지 내려간다.
- **잘못된 경험을 식별하는 문제는 남았다.** Gemma에서 hh는 정상일 때 쓰기 제거보다 89건 더 맞혔으나 오염 중에는 5건 적었다. hz도 오염 중 쓰기 제거보다 4건 적었다. 어떤 기록을 다시 확인해야 할지 결정하는 능력은 별도의 [변화 시험](field-seeds.md)에서 본다.
- **고유 우위는 채택하지 않았다.** 같은 z 추론을 쓰는 주 비교에서 +8건과 양의 구간 하한을 모두 요구했다. Gemma는 하한이 정확히 0이다. 두 보고를 추론에 사용하는 hh도 hz보다 +8건 이상 앞서지 못했다. hz와 zz의 추론 연산은 같은 구조다. 이 시험에서는 두 방식의 시간을 별도로 재지 않았다. [GB10 상태 재사용 실측](reuse-state.md)은 다른 문항의 Qwen 결과다.

## 재현

저장한 원본을 이용한 재계산은 CPU에서 실행한다. 새 측정에는 단독 GB10과 CUDA PyTorch가 필요하다. `QWEN_DIR`에는 [고정한 Qwen3.5-0.8B-Base](../research/runtime/qwen35_checkpoint.py)의 로컬 경로를 지정한다. `GEMMA_DIR`에는 [Gemma 4 E2B 검증 코드](../research/evaluations/rtm_repair_memodayfocusgem_train.py)의 파일과 리비전에 맞는 체크포인트를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9323 --last 9328
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaytransferpair_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaytransferpair_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9323](../research-history/experience-trust-followup.md#r9323-기록관과-야영장으로-독립-시험-구성) · [R9324](../research-history/experience-trust-followup.md#r9324-기록관과-야영장의-qwen-상태) · [R9325](../research-history/experience-trust-followup.md#r9325-기록관과-야영장의-gemma-상태) · [R9326](../research-history/experience-trust-followup.md#r9326-학습과-추론에서-관계를-쓰는-시점-교차) · [R9327](../research-history/experience-trust-followup.md#r9327-관계-학습과-추론의-효과-판정) · [R9328](../research-history/experience-trust-followup.md#r9328-교차-적용과-복원-검산)
