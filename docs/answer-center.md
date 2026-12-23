# 두 토큰의 언어별 편향을 줄이면 내부 기억이 더 도움이 될까

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/1812e448caf2b4628ec2c723077aa4b32e3f3fc5) · [측정 코드 고정](https://github.com/JDeun/relational-tool-memory/commit/f542998be6704eb60d027f493eb5a6fbf46969fc) · [훈련 자료의 로짓 고정](https://github.com/JDeun/relational-tool-memory/commit/866bdd2c5f1298015a3559bb768411ae23b78b78)

**언어별로 답변 편향을 보정한 뒤 내부 쓰기를 켜면 끌 때보다 Qwen은 512건당 평균 11.23건, Gemma는 8.03건을 더 맞혔다.** 같은 신뢰도를 두 최종 답에 직접 적용한 대조가 두 모델 모두 더 많이 맞혔다. 보정 자체의 순이득은 불확실했다.

## 무엇을 학습했나

[이전 전체 모델 시험](twin-native.md)에서 Qwen은 한국어 질문 128개를 신뢰도 아홉 값으로 평가한 1,152개 조합에서 모두 Yes를 골랐다. 두 언어 모두 영어 토큰 ` Yes`와 ` No`만 비교했다. 이 선택의 편향을 줄이는 것이 목적이다. 한국어로 자유롭게 답할 때의 능력을 가늠하는 시험으로 쓰기 어렵다.

[별도 학습 문항](../research/evaluations/rtm_repair_memodayfocuspair_data.py) 16개 상황만 두 모델에서 새로 실행했다. 질문마다 네 보고가 같은 횟수로 등장한다. 백본은 동결했다. 학습 문장의 언어별 평균 로짓 차를 $b$라고 하면, 각 보고의 점수는 $s=\ell_{Yes}-\ell_{No}-b$다. 두 보고를 확률로 섞을 때는 각각의 $s$를 확률로 바꾼 후 섞는다. 17층 직접 판독기 x와 z는 기존 계수를 유지했다. [검산](../research/evaluations/rtm_repair_memodayanswercenter_verify.py)에서 시험 문장이 섞이지 않았는지 확인했다.

| 모델 | 영어 b | 한국어 b | 영어 Yes 보정 전→후 | 한국어 Yes 보정 전→후 | 훈련 문항 처리 시간 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B-Base | 0.292 | 3.600 | 600→374 | 1,152→623 | 8.886초 |
| Gemma 4 E2B | 0.270 | 0.948 | 926→671 | 998→512 | 23.510초 |

응답 빈도는 언어별 1,152개 조합에서 센 값이다. 시간은 GB10에서 모델을 올린 뒤 최초 호출을 포함한 학습 자료 16묶음의 순전파 합계다. 실제 입력 토큰 준비와 이후의 CPU 보정은 제외했다. 이 단계에서 추가 GPU 할당 최고치는 각 570.83MiB, 685.50MiB였다. 본 시험의 모델 출력은 [R9458·9459 원본](twin-native.md)을 재사용했다.

## 무엇을 더 맞혔나

독립적인 오류가 있는 두 캐시에서 같은 여덟 번의 동적 조회를 썼다. 오염 단계의 두 환경을 똑같이 반영한 512건당 평균이다.

| 방식 | Qwen | Gemma |
|---|---:|---:|
| 보정 전 내부 이동 | 281.86 | 280.79 |
| 보정 후 내부 이동 | 285.23 | 284.56 |
| 같은 블록 직후 이동 | 284.83 | 284.56 |
| 기억 쓰기 제거 | 274.00 | 276.52 |
| 최종 로짓 직접 혼합 | 286.47 | 291.01 |
| 최종 확률 직접 혼합 | 286.54 | 291.26 |
| 한쪽 선택 | 288.47 | 292.22 |
| 17층 직접 x | 332.39 | 328.79 |
| 17층 직접 z | 326.08 | 334.63 |
| 출처 뒤집기 | 267.06 | 272.59 |
| 과거 방향 고정 | 285.52 | 288.06 |

- **보정 효과**는 Qwen +3.38건(95% 구간 −15.07∼+23.68), Gemma +3.77건(−17.09∼+24.10)이었다. 두 모델 모두 보정 전보다 8건 이상 개선된다는 기준에 미달했다. Qwen은 한국어가 128.22→146.73건으로 좋아졌지만 영어는 153.64→138.51건으로 나빠졌다. 언어별 분모는 256건이다.
- **쓰기 제거 대비**는 Qwen +11.23건(+2.45∼+20.88), Gemma +8.03건(+1.78∼+14.95)으로 두 모델 모두 기준을 충족했다. 내부 이동 위치를 블록 직후로 바꾸면 차이는 Qwen +0.40건, Gemma 0건이었다.
- **같은 신뢰도와 최종 로짓을 직접 섞은 경우 대비**는 Qwen −1.23건(−4.44∼+2.03), Gemma −6.46건(−13.14∼−1.19)이었다. 직접 x와 z는 각각 별도 학습한 중간층 판독기다. 최종 언어모델의 토큰 선택과 판독 조건이 다르다.

512개 이력과 16개 상황을 따로 복원 추출해 4,096회 비교했다. 정정·철회 때 같은 비율의 같은 점수를 선택했고 판정이 복원됐다. 시험 결과를 보고 후속 보정을 설계했으므로 구간은 진단용이다. 보정한 뒤의 새 문항 검증과 언어에 맞는 답변 형식의 검증은 남아 있다.

## 재현

저장본 검산은 CPU에서 진행한다. 새 측정은 다른 작업이 없는 GB10에서 CUDA PyTorch로 실행한다. QWEN_DIR와 GEMMA_DIR에는 각각 고정한 [Qwen 파일](../research/runtime/qwen35_checkpoint.py)과 [Gemma 파일](../research/evaluations/rtm_repair_memodayfocusgem_train.py)이 있는 경로를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9477 --last 9481
python -m unittest test_repair_memodayanswercenter
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayanswercenter_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodayanswercenter_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9477](../research-history/experience-trust-followup.md#r9477-별도-학습-문항의-qwen-응답-편향) · [R9478](../research-history/experience-trust-followup.md#r9478-gemma의-언어별-로짓-차-측정) · [R9479](../research-history/experience-trust-followup.md#r9479-언어별-평균을-뺀-여덟-최종-답-계산) · [R9480](../research-history/experience-trust-followup.md#r9480-보정-후-기억-제거와-강한-대조를-다시-비교) · [R9481](../research-history/experience-trust-followup.md#r9481-답변-편향과-정정-복원-독립-검산)
