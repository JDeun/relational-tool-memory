# GB10에서 설명 선택과 판독을 함께 실행한 비용

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/9047496e1440e8d79167f37e70ddb07c8fa4b6d2) · [측정 코드 고정](https://github.com/JDeun/relational-tool-memory/commit/5028151b67458f147b89cdbb19fff584b5c992dd) · [GB10 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/1231b5b327bd7e01eaa1164eede8883a1c5710de)

**Gemma 4 E2B에서는 두 보고로 훈련한 판독기로 선택한 한 보고만 읽는 hz가 다섯 경로 중 가장 정확했다.** Qwen3.5-0.8B-Base에서는 직접 어텐션이 가장 정확하고 빨랐다. 두 모델에서 내부 결합의 효율 우위는 기각했다.

## 무엇을 재었나

[R9345의 설명 선택](choose-evidence.md)을 [PyTorch 이력 모듈](../research/evaluations/rtm_repair_memodaygroupcost_memory.py)과 [17층 판독기](../research/evaluations/rtm_repair_memodaygroupcost_layer.py)에 적용했다. 처음 24개 이력으로 여섯 환경마다 정상·회신 한 건 오염·정정 세 단계를 실행했다. 모델별로 각 경로를 432회 측정했다. 이력은 달라도 질문은 [기존 기록관과 야영장](training-or-inference.md)의 같은 자료다. 표의 정답은 세 단계 전체의 평균이다.

| 모델 | 경로 | 평균 정답 / 512 | 평균 ms | p95 ms | 추가 최고 MiB | 정답당 µs |
|---|---|---:|---:|---:|---:|---:|
| Qwen | 내부 RTM | 354.97 | 1.006 | 1.021 | 54.50 | 2.834 |
| Qwen | 쓰기 제거 | 311.79 | 0.788 | 0.817 | 43.00 | 2.528 |
| Qwen | 직접 어텐션 x | 366.01 | 0.133 | 0.141 | 2.01 | 0.364 |
| Qwen | 직접 블록 z | 362.96 | 0.783 | 0.798 | 40.00 | 2.158 |
| Qwen | 한 보고 hz | 361.34 | 0.784 | 0.795 | 40.00 | 2.169 |
| Gemma | 내부 RTM | 436.29 | 4.277 | 4.372 | 100.00 | 9.802 |
| Gemma | 쓰기 제거 | 357.81 | 3.329 | 3.338 | 62.50 | 9.303 |
| Gemma | 직접 어텐션 x | 424.28 | 0.139 | 0.145 | 3.01 | 0.327 |
| Gemma | 직접 블록 z | 426.74 | 3.329 | 3.346 | 57.50 | 7.802 |
| Gemma | 한 보고 hz | 440.69 | 3.340 | 3.470 | 57.50 | 7.579 |

시간은 한 번에 512건의 이진 판정을 내는 묶음 기준이다. 정답당 시간은 틀린 답의 처리 비용도 포함한 총 경과 시간을 맞힌 건수로 나눈 값이다. 단건 요청의 지연 시간으로 해석할 수 없다.

- 공통 시작점은 모델 17층 어텐션 직후 상태와 현재 선택된 여덟 회신이 GPU에 준비된 시점이다. 각 호출마다 기관과 발견 집단의 설명을 비교하고 출처를 선택한다. 쓰기 제거도 선택까지 같은 계산을 하되 판독에서 두 보고의 평균을 쓴다. x는 피드포워드 계산을 생략한다. z와 hz는 같은 블록을 거쳐 서로 다른 계수로 읽는다.
- 모든 경로에서 이번 단계의 512행 상태 전체와 점수 및 판정을 만든다. 고유 보고 256행을 입력으로 사용하고 이전 호출의 블록 출력과 점수를 재사용하지 않는다. FP32로 실행하고 TF32는 껐다. 세 번 예열하고 각 이력과 환경에서 순서를 섞었다. 앞뒤에 CUDA를 동기화했다.
- 시간에서 제외한 항목은 과거 이력 집계와 집단 추출, 문장 인코딩, SQL 조회, CPU 결과 반환, 상태 검산, 후속 층과 자유 생성이다. 이 시험에서는 에너지를 측정하지 않았다. [다른 입력의 단일 판독 에너지](gpu-reader.md)를 여기에 적용할 수 없다.
- 추가 최고치는 매 호출 직전 대비 PyTorch CUDA 할당량 증가의 최댓값이다. 고정된 모델, 입력과 계수는 제외했다. 각 이력에서 별도 보존한 텐서는 18,048바이트다. 주소별 부호를 압축한 16,384바이트와 사건 1,024바이트, 집계 512바이트, 두 분할과 과거·최근 방향 128바이트다. [원래 코드와 행동을 모두 보관하는 CPU 배열](history-scale.md)에는 다른 정보가 더 들어 있다.

## 판정과 복원

| 내부 초당 정답을 상대 경로의 초당 정답으로 나눈 비율 | Qwen | Gemma |
|---|---:|---:|
| 직접 어텐션 대비 | 0.128 (0.127∼0.131) | 0.033 (0.033∼0.034) |
| 직접 블록 대비 | 0.761 (0.758∼0.765) | 0.796 (0.792∼0.800) |
| 한 보고 hz 대비 | 0.765 (0.761∼0.770) | 0.773 (0.770∼0.776) |

각 이력의 18회를 함께 묶어 4,096회 짝 재표집한 95% 구간이다. 하한이 1을 넘은 비교는 없었다. Gemma 내부는 z보다 9.56건 더 맞혔지만 hz보다 4.40건 적었다. 이력과 관계를 사용해 출처를 고르는 단계는 x·z·hz에도 제공했다.

오염 전후와 원복 후 내부 정답은 Qwen 356.40→352.12→356.40건, Gemma 438.65→431.58→438.65건이었다. 정정 후 모든 경로의 점수는 정확히 복원됐다. 집단과 출처 선택, 판정은 저장된 대조와 일치했다. 상태의 최대 절대 오차는 Qwen 0.000000835 이하, Gemma 0.00003434 이하였다. 각 호출의 상태 전체는 장치에서 대조하고 최대 오차를 저장했다. 저장된 점수와 판정은 모든 행을 검산할 수 있다.

## 재현

저장본 검산은 CPU에서 진행한다. 새 측정은 다른 작업이 없는 GB10에서 CUDA PyTorch로 실행한다. QWEN_DIR와 GEMMA_DIR에는 각각 고정한 [Qwen 파일](../research/runtime/qwen35_checkpoint.py)과 [Gemma 파일](../research/evaluations/rtm_repair_memodayfocusgem_train.py)이 있는 경로를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9348 --last 9351
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaygroupcost_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaygroupcost_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9348](../research-history/experience-trust-followup.md#r9348-qwen에서-과거-집단과-현재-응답을-다시-결합) · [R9349](../research-history/experience-trust-followup.md#r9349-gemma에서-같은-개입과-정정-시간-측정) · [R9350](../research-history/experience-trust-followup.md#r9350-설명-선택을-포함한-두-모델의-정답-처리량) · [R9351](../research-history/experience-trust-followup.md#r9351-정정-복원과-gpu-수치-검증)
