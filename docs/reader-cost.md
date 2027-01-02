# 일곱 가지 판독 방식의 시간과 저장량

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/6b6e2dccc039e847194c0561ad64848078dd55ae) · [시간 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/12818c6c72465d75e88c133bc0066d0c83c937f4)

**동일한 이진 점수만 필요하면 내부 상태 전체를 만드는 계산을 생략할 수 있다.** 기존 내부 판독은 512건당 평균 102.38ms, 선형 계산을 합친 버전은 8.63ms였다. [후속 시험](reader-layout.md)에서 내부 상태 전체를 보존하는 구현도 14ms대로 개선했으므로 원래 코드 대비 91.57% 단축을 일반적인 이득으로 해석하면 안 된다.

## 공통 비용과 개별 비용

[두 질문 과제](question-pair.md)의 고정된 Qwen3.5-0.8B-Base 17층 어텐션 직후 잔차에서 출발한다. 동일한 질문·보고 상태 256개를 재사용하고 두 기관의 512건을 한꺼번에 계산했다. 양쪽 모두 입력 주소 외의 정답 정보는 받지 않는다. 준비된 미리 계산한 출력과 점수는 검산에만 썼다. 모델 로드, 텍스트 인코딩, 17층까지의 공통 연산, 관계 갱신, 후속 층과 생성은 시간 범위에서 빠진다.

맥 CPU 4스레드에서 3회 예열 후 24회 순서를 섞었다. 표의 각 시간은 512건 한 묶음 기준이다. CPU는 프로세스 시간으로 병렬 작업을 합산한다. 초당 정답은 정답 수를 평균 경과 초로 나눈 값이다.

| 경로 | 정답 | 평균 ms | 중앙값 ms | p95 ms | CPU 평균 ms | 초당 정답 | 준비 계수 B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 내부 전체 | 398 | 102.377 | 101.682 | 112.424 | 107.196 | 3,888 | 8,200 |
| 내부 쓰기 제거 | 332 | 10.244 | 10.164 | 10.981 | 12.724 | 32,410 | 8,200 |
| 직접 어텐션 상태 | 406 | 0.117 | 0.109 | 0.166 | 0.185 | 3,469,929 | 8,200 |
| 직접 블록 출력 | 404 | 9.953 | 10.082 | 10.412 | 12.115 | 40,589 | 8,200 |
| 직접 어텐션 상태와 평균 | 406 | 0.215 | 0.214 | 0.274 | 0.364 | 1,886,757 | 16,392 |
| 직접 블록 출력과 평균 | 401 | 10.199 | 10.146 | 11.559 | 12.409 | 39,317 | 16,392 |
| 외부 이진 점수 | 398 | 8.627 | 8.262 | 10.027 | 13.750 | 46,137 | 36,872 |

고유 입력은 1MiB, 주소는 4KiB, 한 단계의 기관별 출처는 128바이트다. 공통 입력 정리에 4.22ms, 내부 계수 준비에 0.11ms, 동치 계수 준비에 34.98ms가 들었다. 각각 한 번 측정한 값이다. 표의 바이트는 판독기 계수만 센다. 모델 전체 메모리, 임시 텐서 최고점 및 전력 소비는 이 수치에서 알 수 없다.

## 점수 계산을 합치는 원리

언어별 표준화를 선형 계수 a와 절편 c에 합치면 내부 출력이 s + Dv일 때 판독 점수는 a·s + (aᵀD)·v + c다. aᵀD를 미리 구해 두면 마지막 투영 D의 전체 출력을 생략할 수 있다. 이진 점수의 최대 절대 오차는 0.000003 미만이고 판정이 달라진 경우는 없었다. 경과 절감률의 시간 반복 95% 구간은 91.29∼91.88%였다. 후속 층이 상태를 소비하는 용도에는 사용할 수 없다.

## 재현

QWEN_DIR는 [고정한 Qwen3.5-0.8B-Base](../research/runtime/qwen35_checkpoint.py)의 로컬 디렉터리다. 저장본 재계산과 새 측정을 분리한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9289 --last 9291
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfocuscost_measure.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9289](../research-history/experience-trust-followup.md#r9289-공통-어텐션-상태에서-판독-일곱-경로의-비용을-잰다) · [R9290](../research-history/experience-trust-followup.md#r9290-이진-점수-계산을-합치면-내부-출력-전체를-생략할-수-있다) · [R9291](../research-history/experience-trust-followup.md#r9291-저장량과-모든-판정의-동치를-검증했다)
