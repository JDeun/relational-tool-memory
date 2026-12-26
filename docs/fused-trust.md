# 정정에 쓰는 내부 기억을 준비할 때 드는 시간과 메모리

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/a42e67360b77207c9a6afb388270c581e0bd733c) · [코드 고정](https://github.com/JDeun/relational-tool-memory/commit/d237879c757b7212dd00cfe55ca784a34cc90af5) · [측정 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/095432b6e4e7431f7c0e63446f4b376426d6e8d6)

**내부 RTM의 첫 준비를 최적화하자 같은 판정과 복원을 유지하면서 평균 총시간이 Qwen에서 4.5%, Gemma에서 9.4% 줄었다. 추가 GPU 메모리 최고치는 31.4%, 51.7% 줄었다.** 두 모델 모두 이 시험에서는 어텐션 직후의 상태를 직접 평균하는 방법이 정답 수도 많고 시간과 메모리도 적게 썼다.

## 같은 기록을 네 번 정정하고 네 번 철회한 결과

32곳에서 각각 4,096건씩, 총 131,072건의 합성 이력을 보관했다. 최초 판독과 네 차례의 정정·철회까지 아홉 단계다. 매 단계에 두 언어로 구성한 512개 상태 전체와 판정 점수를 계산한다. 4,608개 판정에는 반복한 문항과 복원 검사가 들어 있다. 24회는 같은 입력의 시간을 다시 잰 횟수다.

| 모델과 방법 | 정답 / 4,608 | 첫 단계 ms | 후속 8단계 ms | 평균 합계 ms | 합계 p95 ms | 추가 최고 MiB | 정답당 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 기존 내부 | 3,355 | 2.018 | 0.729 | 2.746 | 2.768 | 59.0 | 0.819 |
| Qwen 개선 내부 | 3,355 | 1.875 | 0.748 | 2.623 | 2.808 | 40.5 | 0.782 |
| Qwen 직접 x | 3,364 | 1.023 | 0.491 | 1.513 | 1.538 | 4.002 | 0.450 |
| Qwen 직접 z | 3,346 | 1.659 | 0.488 | 2.147 | 2.174 | 40.5 | 0.642 |
| Gemma 기존 내부 | 3,654 | 6.083 | 1.319 | 7.401 | 8.051 | 119.0 | 2.026 |
| Gemma 개선 내부 | 3,654 | 5.355 | 1.350 | 6.705 | 7.005 | 57.5 | 1.835 |
| Gemma 직접 x | 3,836 | 1.044 | 0.533 | 1.576 | 1.606 | 6.002 | 0.411 |
| Gemma 직접 z | 3,646 | 4.278 | 0.549 | 4.828 | 5.256 | 57.5 | 1.324 |

정답당 시간에는 오답을 계산한 시간도 들어간다. [세 길이와 여덟 방식의 전체 CSV](history-resources.csv)에는 중앙값, 최대 시간, 프로세스 CPU 시간, 초당 정답 수와 캐시 크기도 있다. Qwen의 95백분위 지연은 0.040ms 증가했다. 반복이 24회여서 상위 꼬리는 몇 회의 영향이 크다.

직접 x는 17층 어텐션 직후 잔차를 평균해 피드포워드 연산을 생략한다. 직접 z는 각 보고를 같은 블록 끝까지 처리한 뒤 출력을 평균한다. 둘 다 내부 방식과 같은 출처 신뢰도, 같은 정정, 같은 재사용 기회를 받고 매번 512행을 전부 내놓는다. 개선 내부는 직접 z보다 각각 9건, 8건을 더 맞혔지만 추가 최고 할당이 같고 시간이 더 걸렸다. 직접 x 대비 시간은 1.73배, 4.25배였다.

## 어느 연산이 줄었나

[교차항 보관 공식](continuous-history.md)을 그대로 쓴다. [128행 분할](chunk-trust.md) 때 늘어난 행렬 곱 호출을 피하려고 256행을 유지했다. [Triton 커널](../research/evaluations/rtm_repair_memodayfusedtrust_layer.py)은 서로 겹치지 않는 네 보고와 128열을 맡아 보고별 곱과 보고 간 차이의 곱을 함께 만든다. 읽기를 마치면 두 입력 배열에 두 결과를 쓴다. 이미 만든 캐시를 사용하는 후속 여덟 단계는 동일한 코드를 쓴다. 측정된 절약은 첫 단계에서 나왔다.

- 기존 교차항 보관 대비 추가 할당 비율이 0.70 이하이고, 평균 시간 비율과 95% 구간 상한이 1.10 이하여야 한다. 4,096회 짝 재표집한 총시간 비율의 구간은 Qwen 0.9433∼0.9731, Gemma 0.8915∼0.9200이다. 두 모델 모두 기준을 통과했다.
- 직전의 256행 구현과 비교해도 최고 할당이 각각 46→40.5MiB, 72.5→57.5MiB로 줄었다. 시간 비율 구간은 0.9534∼0.9712, 0.9016∼0.9287이다. 이전 구현과는 투영과 임시 배열 처리도 달라졌다.
- 같은 커널에서 새 배열에 결과를 쓰면 최고 할당은 동일했고 평균은 2.626ms와 6.687ms였다. 제자리 쓰기 자체의 이득은 입증되지 않았다.
- 512건, 8,192건, 131,072건의 모든 단계에서 주 후보의 두 곱은 PyTorch와 같았고, 상태와 점수는 기존 내부 방식과 같았다. 모든 경로의 판정이 [이전 실험](continuous-history.md)의 해당 경로와 일치했다. 철회하면 처음 상태와 점수가 복원됐다. 이 자료는 구현 검증에 재사용했다.

## 측정 범위

GB10에서 Qwen3.5-0.8B-Base와 Gemma 4 E2B를 차례로 실행했다. CUDA FP32, PyTorch 2.15.0+cu132, Transformers 5.14.0, Triton 3.9.0을 썼다. 17층 어텐션 직후의 고유 입력 256행이 이미 있다. CPU 이력 저장소 생성, 정정, 신뢰도 갱신과 전송, GPU 캐시 구성 및 판독부터 각 단계의 CUDA 동기화까지 잰다. 도구 대기, 문장 처리, 모델 적재, 점수의 CPU 복사와 이후 생성은 빠진다. 에너지는 측정하지 않았다.

주 후보의 첫 커널 호출은 484.881ms와 680.693ms였다. 컴파일 비용이 포함될 수 있다. 별도 배열 방식은 같은 커널을 바로 이어서 호출했으므로 첫 호출끼리 비교할 수 없다. 표는 이 검사와 세 번의 예열 이후 순서를 섞은 결과다.

추가 최고치는 각 회차 직전 대비 PyTorch가 GPU에 할당한 최대 증가량이다. 캐시와 출력이 포함된다. GPU 예약 메모리와 시스템 전체 메모리는 별도로 봐야 한다. 첫 단계 이후 GPU에 남기는 캐시는 내부 2·3MiB, 직접 z 1·1.5MiB, 직접 x 0이다. CPU에 보관한 최장 이력은 공통 1,311,488바이트다.

## 재현

저장본 검산은 CPU에서 진행한다. 새 측정은 다른 작업이 없는 GB10에서 CUDA PyTorch로 실행한다. QWEN_DIR와 GEMMA_DIR에는 각각 고정한 [Qwen 파일](../research/runtime/qwen35_checkpoint.py)과 [Gemma 파일](../research/evaluations/rtm_repair_memodayfocusgem_train.py)이 있는 경로를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9449 --last 9452
python -m unittest test_repair_memodayfusedtrust
python research/evaluations/rtm_repair_history_resources.py | diff -u docs/history-resources.csv -
```

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfusedtrust_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodayfusedtrust_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9449](../research-history/experience-trust-followup.md#r9449-qwen에서-보고별-곱과-두-보고의-차이-곱을-동시에-계산) · [R9450](../research-history/experience-trust-followup.md#r9450-gemma의-두-곱과-같은-조건의-정정-비용) · [R9451](../research-history/experience-trust-followup.md#r9451-최초-준비와-누적-정정에-걸리는-시간-및-추가-할당) · [R9452](../research-history/experience-trust-followup.md#r9452-복원과-자원-기준을-별도-계산으로-검산)
