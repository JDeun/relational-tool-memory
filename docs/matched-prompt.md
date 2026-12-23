# 보고 수를 맞추면 RTM이 직접 계산보다 효율적일까

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/2f7400e2270f5e89b0aaadb892139a552e8fcfb1) · [입력과 코드 고정](https://github.com/JDeun/relational-tool-memory/commit/b32e67948bc75513cb346135ec7f69898812382e) · [GB10 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/47364f16b3be62f9531025154c8fe913202b7eff)

**이번 한영 단건 시험에서는 내부 RTM과 같은 신뢰도로 두 점수를 직접 섞는 방식이 두 모델에서 각각 64건 모두 같은 답을 냈다.** 초당 정답 비율의 95% 구간은 두 모델 모두 1을 포함했다. p95 지연은 내부가 조금 더 길었다. 두 방식의 효율이 동등하다고 확정하기에도 이 표본은 작다.

## 한 문장으로 충분할 때의 처리

[첫 단건 시험](confidence-prompt.md)에서 내부 결합은 확신이 1이면 한 보고를 읽었고, 직접 혼합은 항상 두 보고를 읽었다. 이번에는 내부와 직접 혼합 모두 같은 규칙으로 보고를 생략했다. 신뢰도 1은 [과거의 성공률을 반올림한 값](evidence-confidence.md)이므로 출처가 옳다는 보장은 없다. 이 값에서는 두 계산식이 모두 선택한 한 보고의 점수로 환원된다.

수족관과 인쇄소에서 앞서 쓴 64개 질문마다 보고 쌍을 바꾸고 이력과 환경, 기관을 다시 뽑았다. 49건은 한 보고를, 15건은 두 보고를 읽었다. 조건부 세 방식의 보고 수와 패딩 전후 토큰 수는 **요청별로 일치**했다. 질문과 상황을 재사용했으므로 새 분야로의 일반화를 보여 주는 시험은 아니다.

- 내부 RTM은 두 보고가 필요하면 [17층 게이트와 상향 투영을 각각 섞어 곱한다](confidence-pair.md).
- 직접 혼합 hz는 같은 판독기로 각 보고의 블록 출력을 읽고 두 점수를 같은 비율로 섞는다. 직접 혼합 x는 어텐션 직후의 점수를 섞는다. 두 보고는 한 번에 인코딩한다.
- 단일 hz와 단일 x는 확신과 관계없이 선택된 한 보고만 읽는다. 두 보고 고정 방식은 입력 생략의 효과를 측정하는 대조다.

## 한 건씩 처리한 결과

GB10 단독 실행에서 매번 문장 구성과 토큰화, 장치 전송, 실제 모델의 17층 어텐션까지, 판독과 호스트로 점수 반환을 측정했다. FP32를 사용했고 TF32를 껐다. Qwen3.5-0.8B-Base는 선택 사항인 가속 라이브러리가 설치되지 않아 PyTorch 기본 경로로 실행됐다. 모델 적재, 신뢰도 산출과 도구 응답 대기, 후속 층과 답변 생성은 제외했다. 두 신뢰도 조건에서 각각 두 요청을 예열한 뒤 실행 순서를 섞었다.

| 백본과 방식 | 정답 / 64 | 평균 ms | p95 ms | CPU ms | 추가 최고 MiB | 정답당 ms | 입력 토큰 합계 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 조건부 내부 | 54 | 39.589 | 41.376 | 39.611 | 55.61 | 46.92 | 3,377 |
| Qwen 조건부 hz 혼합 | 54 | 39.652 | 41.288 | 39.672 | 55.61 | 47.00 | 3,377 |
| Qwen 조건부 x 혼합 | 55 | 39.185 | 40.923 | 39.198 | 55.61 | 45.60 | 3,377 |
| Qwen 단일 hz | 55 | 39.240 | 40.419 | 39.255 | 44.51 | 45.66 | 2,753 |
| Qwen 단일 x | 58 | 38.866 | 39.977 | 38.881 | 44.51 | 42.89 | 2,753 |
| Qwen 두 보고 고정 내부 | 54 | 40.979 | 42.188 | 41.005 | 55.88 | 48.57 | 5,514 |
| Qwen 두 보고 고정 hz 혼합 | 54 | 41.011 | 42.347 | 41.039 | 55.88 | 48.61 | 5,514 |
| Gemma 4 E2B 조건부 내부 | 52 | 33.170 | 35.400 | 33.179 | 56.71 | 40.82 | 3,557 |
| Gemma 조건부 hz 혼합 | 52 | 33.138 | 35.278 | 33.152 | 56.71 | 40.79 | 3,557 |
| Gemma 조건부 x 혼합 | 51 | 31.920 | 34.079 | 31.937 | 56.71 | 40.06 | 3,557 |
| Gemma 단일 hz | 52 | 35.446 | 34.618 | 34.371 | 46.71 | 43.63 | 2,904 |
| Gemma 단일 x | 50 | 31.623 | 32.719 | 31.642 | 46.71 | 40.48 | 2,904 |
| Gemma 두 보고 고정 내부 | 52 | 34.505 | 36.410 | 34.526 | 59.18 | 42.47 | 5,818 |
| Gemma 두 보고 고정 hz 혼합 | 52 | 34.513 | 36.259 | 34.530 | 59.18 | 42.48 | 5,818 |

단일 hz의 Gemma 평균에는 198.35ms 한 건도 포함했다. 이 때문에 평균이 p95보다 컸고 중앙값은 32.83ms였다. CPU 시간은 프로세스에서 쓴 시간을 합산했다. 메모리는 각 호출 직전에 비해 추가된 PyTorch CUDA 할당량의 최고치다. 모델과 사전 적재 계수는 포함하지 않는다. 입력 토큰은 패딩 전 합계다. 조건부 방식의 패딩 포함 합계는 Qwen 3,401개와 Gemma 3,578개다.

## 효율 판정

정답당 시간은 오답 처리까지 포함한 전체 경과 시간을 정답 수로 나눴다. 아래 수치는 왼쪽 방식의 초당 정답 수를 오른쪽 방식의 값으로 나눈 비율이다. 16개 상황을 단위로 네 질문을 묶어 4,096회 짝 재표집했다.

| 비교 | Qwen 비율과 95% 구간 | Gemma 비율과 95% 구간 |
|---|---:|---:|
| 조건부 내부 / 조건부 hz 혼합 | 1.0016 (0.9973∼1.0058) | 0.9990 (0.9943∼1.0034) |
| 조건부 내부 / 두 보고 고정 내부 | 1.0351 (1.0303∼1.0402) | 1.0402 (1.0328∼1.0476) |
| 조건부 hz 혼합 / 두 보고 고정 hz 혼합 | 1.0343 (1.0306∼1.0380) | 1.0415 (1.0312∼1.0515) |

두 방식 모두 입력을 줄일 때 정답을 유지하면서 p95 지연과 메모리 기준을 통과했다. 내부 RTM의 입력 토큰은 Qwen 38.8%, Gemma 38.9% 줄었지만 평균 시간은 각각 3.4%, 3.9% 줄었다. 두 보고를 한 번에 처리할 수 있는 이 환경에서는 토큰 절감률을 대기 시간 절감률로 해석할 수 없다. [512건의 판독 단계만 잰 결과](confidence-cost.md)도 측정 범위와 배치 크기가 달라 구분해야 한다.

앞으로도 같은 관측과 확인 기회를 제공하고 입력 생략과 재사용을 양쪽에 허용한다. 정확도와 함께 정답당 시간, 지연 분포, 추가 메모리, 토큰과 재조회 횟수를 비교한다. 에너지와 전체 대화 응답 시간은 이 시험에서 측정하지 않았다.

## 세 비용 시험을 같은 단위로 확인하기

[세 시험의 52개 측정 행을 모은 CSV](reader-resources.csv)에는 총시간, p50·평균·p95·최대 지연, 초당 호출과 정답 수, 정답당 시간, CPU 시간, 추가 메모리와 토큰 합계가 있다. 한 행은 한 모델과 한 방식의 전체 측정이다. 512건 묶음은 어텐션 직후부터 시작하므로 토큰 칸을 비워 두었다. 소요 시간은 모두 밀리초다.

## 재현

저장본 검산은 CPU에서 진행한다. 새 측정은 다른 작업이 없는 GB10에서 CUDA PyTorch로 실행한다. QWEN_DIR와 GEMMA_DIR에는 각각 고정한 [Qwen 파일](../research/runtime/qwen35_checkpoint.py)과 [Gemma 파일](../research/evaluations/rtm_repair_memodayfocusgem_train.py)이 있는 경로를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9379 --last 9382
python research/evaluations/rtm_repair_reader_resources.py | cmp - docs/reader-resources.csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaymatchedprompt_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaymatchedprompt_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9379](../research-history/experience-trust-followup.md#r9379-두-보고를-읽는-조건을-맞춘-qwen) · [R9380](../research-history/experience-trust-followup.md#r9380-두-보고를-읽는-조건을-맞춘-gemma) · [R9381](../research-history/experience-trust-followup.md#r9381-입력-생략-규칙의-효과를-두-방식에서-분리) · [R9382](../research-history/experience-trust-followup.md#r9382-문항-순서와-두-가지-예열-및-결과-검산)
