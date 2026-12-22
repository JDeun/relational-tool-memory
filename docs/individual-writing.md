# 어떤 경험을 무시할지 학습할 수 있을까?

개발 자료에서 좋아 보였던 선택 규칙을 새 도구 64개에 적용하자 두 모델 모두 평균 점수가 낮아졌다. 이 규칙은 채택하지 않았다. **같은 세 선택지로 더 좋은 판단을 내릴 여지는 남아 있다.** 정답을 볼 수 없는 상태에서 얻을 수 있는 점수의 상한과, 실제로 학습한 선택 규칙의 성적을 분리해 계산했다.

## 무엇을 바꿨나

모델이 과거와 최근의 두 경험에서 하나의 관계를 만든다고 하자. 최근 기록의 출처가 부정확하다면 기록의 영향을 일부 줄이는 것이 나을까? 이번에는 관계를 쓰는 경로를 그대로 두고 과거 또는 최근 기록이 개별적으로 모델에 영향을 주는 경로만 끌 수 있게 했다. 두 경로를 모두 유지하는 것도 가능하다. 저장된 원본은 그대로 남긴다. 잘못된 기록이 통합 관계를 통해 계속 영향을 줄 수도 있다.

[선택 규칙](../research/evaluations/rtm_repair_memogatelearn_policy.py)은 과거 도구 64개에서 개별 경로를 껐을 때 답이 바뀌는 사례로 학습했다. 두 출처별 과거 12건의 오류 수와 세 후보에서 얻은 판독 차이 등을 이용해 차단의 기대 이득을 예측한다. 예상 이득이 없거나 어느 쪽을 끌지 동률이면 둘 다 유지한다. 도구를 더 호출하지 않아도 세 판독과 외부 회귀 계산이 든다. 같은 선택 규칙을 릿지 회귀에도 적용했다.

[이전 실험](recheck-transfer.md)의 도구는 개발 비교에만 사용했다. 새 시험 자료는 16개 분야에 걸친 [앞 32개](../research/evaluations/rtm_repair_memogatehold_first.py)와 [뒤 32개](../research/evaluations/rtm_repair_memogatehold_second.py) 산술 도구다. 새 입력 192개는 이전 여덟 자료와 겹치지 않았다. 두 구현의 정수 반환값과 GB10의 Qwen3.5-0.8B-Base 및 Gemma 4 E2B 판독은 실제 실행했다. 원래 오류율 다섯 쌍과 과거 감사 이력은 모의했다. 두 후보 중 하나를 선택하고 동점이면 반점을 얻는다. 독립적인 비교 단위는 분야 16개다.

## 개발과 새 시험의 결과

| 전체 유지 대비 선택 차단의 점수 차이 | Qwen | Gemma |
|---|---:|---:|
| 개발 자료에서 추가 호출 없음 | +0.276%p | +0.737%p |
| 새 도구에서 추가 호출 없음 | −0.570%p | −0.715%p |
| 새 도구에서 한 곳을 무작위로 골라 정확히 정정 | −0.532%p | −0.443%p |

새 도구에서 추가 호출 없이 두 모델 모두 0.5%p 이상 개선되고 두 비교의 Holm 보정 p값이 0.05 이하여야 했다. 실제 보정 p값은 각각 0.3784였다. 점수 하락의 통계적 근거도 부족하다. 직접 계산 등 12개 대조의 최고 평균은 Qwen에서 상태 변조를 상수로 둔 경로 63.46%, Gemma에서 외부 경로 64.58%였다. 각 대조를 2%p 이상 앞서야 하는 기준에도 미달했다.

| 새 도구에서 추가 호출 없음 | Qwen | Gemma | 직접 계산 릿지 |
|---|---:|---:|---:|
| 두 경험 모두 유지 | 63.49% | 63.25% | 62.63% |
| 학습한 선택 규칙 | 62.92% | 62.53% | 62.22% |
| 선택으로 판정이 바뀐 비율 | 2.43% | 6.88% | 4.36% |
| 바꿔서 얻은 점수 | +0.93%p | +3.08%p | +1.84%p |
| 바꿔서 잃은 점수 | −1.50%p | −3.80%p | −2.25%p |
| 세 후보 중 관측별 최선의 점수 상한 | 66.60% | 67.08% | 67.03% |
| 시행별 정답까지 알고 고른 상한 | 68.93% | 69.73% | 70.57% |

[사후 분석](../research/evaluations/rtm_repair_memogatecoverage.py)에서는 과거·최근·통합의 57개 특징이 학습 자료에 정확히 일치하는지를 확인했다. 일치하지 않는 경우의 확률은 개발 53.98%, 새 시험 54.06%였다. 새 시험에서 이 경우가 전체 점수 차이에 기여한 양은 Qwen −0.570%p, Gemma −0.670%p였다. 낯선 특징의 비율만으로 성적 역전을 설명하기 어렵다.

## 왜 이론적 여지가 남았나

두 구현이 같은 값을 돌려주면 어느 구현이 쓰였는지 알 수 없다. 도구 32개에서 두 관측 중 한 곳이 그랬다. [상한 계산](../research/evaluations/rtm_repair_memogatebound_score.py)은 도구와 순서, 감사 횟수와 두 반환값이 모두 같은 시행의 확률을 먼저 더한다. 정답이 각 버전인 결합 확률을 P₀, P₁이라 하면 그 관측에서 후보별로 얻을 수 있는 점수는 P₀, P₁ 또는 동점일 때 (P₀+P₁)/2다. 세 후보 중 가장 큰 값을 더하면 어떤 확률적 선택의 기대 점수도 이 값을 넘지 못한다.

이 계산은 실제 선택기가 모르는 도구별 두 구현의 반환값과 정답 분포를 사용한다. 세 후보를 벗어나 임의의 답도 낼 수 있다면 같은 관측에서 상한은 83.95%다. 세 후보 안에서 정답까지 알려주는 경우와는 조건이 다르다. 이번 상한은 이 자료와 고정한 판독에만 적용된다. 직접 계산의 상한도 비슷하므로 내부 RTM의 고유 이득은 아직 입증되지 않았다.

## 재현과 한계

두 모델 모두 실제 쓰기와 양방향 정정 복원을 확인했다. 복원 최대 오차는 0.000027 이하였다. 재사용한 일반 문장 120개에서 각 조건별 평균 KL은 0.0008 nat 미만이었고 최상위 토큰 변경률은 최대 2.5%였다. 이 검사는 자유형 응답 품질이나 실제 고객 환경을 다루지 않는다.

[선택·전이 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/846e036aec293b3ea2284b1b16902b0bd012d446) · [예측 고정과 상한 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/d260674bda06e7950f2b6673f4c120ee56e2ed04) · [관측 묶음 고정](https://github.com/JDeun/relational-tool-memory/commit/3daa84a487b90b0c61c541cb8487f30c82cfce19)

[학습](../research-history/experience-trust-followup.md#r7978-과거와-최근의-쓰기를-선택할-회귀식-고정) · [개발](../research-history/experience-trust-followup.md#r7979-개별-쓰기-선택의-개발-자료-결과) · [새 도구](../research-history/experience-trust-followup.md#r7981-쓰기-선택의-독립-시험-자료-고정) · [Qwen](../research-history/experience-trust-followup.md#r7982-qwen에서-개별-쓰기와-일반-문장-제어값-수집) · [Gemma](../research-history/experience-trust-followup.md#r7983-gemma에서-같은-선택과-복원-조건-수집) · [예측](../research-history/experience-trust-followup.md#r7984-새-도구의-차단-선택과-판독-고정) · [채점](../research-history/experience-trust-followup.md#r7985-새-도구에서-선택-차단의-이득이-재현되지-않았다) · [독립 검산](../research-history/experience-trust-followup.md#r7986-실제-반환값과-선택-판정을-다시-검산했다) · [상한](../research-history/experience-trust-followup.md#r7988-세-후보를-잘-고르면-더-높은-점수가-가능한-범위다) · [상한 검산](../research-history/experience-trust-followup.md#r7989-정수-가중치와-반환값-쌍으로-상한을-검산했다)

저장소 루트의 연구 환경에서 저장된 모델 실행 두 건을 검증하고 나머지 열 건을 다시 계산한다. 모델을 재실행하려면 [실험별 명령](../research-history/carry-memory.md#저장한-자료로-재현)에서 R7982와 R7983의 별도 출력 경로를 사용한다.

```bash
export PYTHONPATH=.:tests:research/runtime:research/evaluations OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --jobs 3 --first 7978 --last 7989
python research/evaluations/rtm_repair_memogatecoverage.py
```
