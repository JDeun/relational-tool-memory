# 잘못된 확인 답을 기억했다가 바로잡을 수 있을까?

**확인한 답을 고쳐 주면 예측은 복원됐다. 잘못된 답을 믿기 전에 스스로 걸러내는 능력은 부족했다.** 통제된 도구 시험에서 경험과 관계를 함께 쓴 후보가 같은 정보를 받은 직접 계산보다 일관되게 나아지지는 않았다.

## 독립 시험과 개발 평가의 구분

- [R1085–1092 독립 시험](experience-trust-followup.md#r10851092-세-백본의-독립-시험-결과)에서는 예측과 채점 절차를 공개한 뒤 서명된 도구 요청 16,384건을 실행했다. 256개 이력마다 요청이 64개씩 이어진다. 같은 요청을 세 모델에서 재사용했다.
- 통상과 변화 시점 변경 조건에 각각 128개 이력이 있다. 시기마다 과거 경험의 출처가 맞는 64개 이력 4,096건을 비교했다. 이 중 절반은 처음 보는 관계다. 출처가 다른 64개 이력은 기억을 제외하는지 확인하는 대조다.
- [R1530 이후](experience-trust-followup.md#r1530-이득이-집중된-이력과-검사-오류)는 해당 결과를 본 뒤 설계한 분석과 개발 평가다. 학습에 쓰는 정답은 별도 R1083의 192개 이력에서 가져왔다. 후속 후보의 수가 늘어도 이 시험의 독립 표본 수는 그대로다.
- 이득은 대조의 평균 제곱 확률 오차(Brier)에서 후보의 오차를 뺀 값이다. 주 비교는 두 시기 각각 모든 지정 대조보다 0.0005 이상, 이력 단위 재표집 95% 구간 하한 양수, 네 계열 및 지정 구간 무퇴행을 요구한다. 표의 최선 직접 대조는 결과를 본 뒤 정한 비교용이다.

## 실험별 판단

| 질문 | 확인한 내용 | 근거 |
|---|---|---|
| 같은 모델에 기억을 더하면 도움이 됐나? | 독립 시험의 통상 조건에서 세 모델 모두 개선됐지만 기준 미달이었다. 변화 시점을 바꾸자 이득이 사라졌다. | [R1085](../research/results/rtm-autoresearch-1085-trial.json) |
| 세 모델이 서로 다른 이력에서 좋아졌나? | 통상 조건의 OLMo와 Qwen에서 가장 크게 좋아진 세 이력이 같았다. Gemma도 이 중 두 이력이 겹쳤다. | [R1532](../research/results/rtm-autoresearch-1532-interaction.json) |
| 올바른 순간에만 쓰기를 켜면 될까? | 같은 확인을 받은 두 출력에서 매번 정답에 가까운 쪽을 골라도 통상 최대 0.0001333, 변경 최대 0.00000253이었다. | [R1531](../research/results/rtm-autoresearch-1531-ceiling.json) |
| 과거 답의 오류와 현재 검사 장치 고장을 따로 조정하면? | 보정 폭은 늘었고 장치 고장 중에는 이득이 있었다. 안정과 고장 복귀 구간에서 손해가 났다. | [R1534](../research/results/rtm-autoresearch-1534-joint.json) |
| 최근 고장 가능성에 비해 현재 확률이 낮으면 약화할까? | 최근 최댓값을 기억한 방식이 현재 확률만 쓴 경우에 여섯 비교 중 다섯 번 뒤졌다. | [R1536](../research/results/rtm-autoresearch-1536-recovery.json) |
| 같은 관측에서 추가 답의 유무에 따른 판단 차이를 학습하면? | 변경 시기의 Qwen 2B만 최선 직접 대조보다 평균 오차가 낮았다. 차이의 95% 구간은 0을 포함했다. | [R1538](../research/results/rtm-autoresearch-1538-contrast.json) |
| 실제 모델 안에 두 기억을 따로 쓰도록 학습하면? | Qwen3.5-0.8B의 두 쓰기 행렬을 함께 학습했다. 쓰기 제거 대비 이득은 통상 −0.000030, 변경 −0.000011이었다. | [R1540](../research/results/rtm-autoresearch-1540-write.json) |
| 틀린 답을 정정하면 복구되나? | 이력별 확인 시점 128곳에서 잘못된 값, 철회, 원본 복구를 실행했다. 각 상태에서 전체 모델과 기대 예측의 최대 오차는 0이었다. | [R1541](../research/results/rtm-autoresearch-1541-rewrite.json.gz) |
| 정정 전까지는 안전한가? | 영역별 최대 한 곳을 반전해 가장 불리하게 배정하면 두 시기 모두 추가 확인 생략보다 오차가 컸다. | [R1542](../research/results/rtm-autoresearch-1542-rewrite.json) |
| 두 위치를 맞바꾸면? | 두 쓰기의 기울기 격차는 48.7배에서 2.5배로 줄었지만 두 시기 모두 쓰기를 껐을 때보다 평균 오차가 컸다. | [R1544](../research/results/rtm-autoresearch-1544-placement.json) |
| 잘못 전달된 답을 스스로 감지하나? | 128개 이력의 확인 답을 한 번씩 뒤집었을 때 직접 계산은 112개, Qwen 내부 RTM은 113개를 한 번 이상 의심했다. 정상 전달에서 두 방식 모두 2개를 의심했다. | [R1546](../research/results/rtm-autoresearch-1546-channel.json) · [R1548](../research/results/rtm-autoresearch-1548-trust.json) |
| 신뢰도를 조정하면 최종 예측도 좋아지나? | Qwen 내부 쓰기를 제거했을 때와 비교하면 균등 반전에서 이득의 95% 구간이 두 시기 모두 0을 포함했다. | [R1548 상세](experience-trust-followup.md#r1548-신뢰도에-쓴-두-기억의-개발-결과) |
| 신뢰와 무시만 잘 고르면 충분한가? | 고정된 두 예측을 정답에 맞춰 매번 섞어도 변경 시기 정상 전달 이득은 최대 0.000283이었다. 이 범위에서 채택 기준에 못 미친다. | [R1549](../research/results/rtm-autoresearch-1549-ceiling.json) · [R1550](../research/results/rtm-autoresearch-1550-noninverting.json) |
| 다른 관측에 어긋날 때만 반대 방향으로 고치면? | 변경 시기의 정상 전달 이득은 최대 0.000292였다. 이 한계는 두 답에 따른 도구 예측을 고정한 경우에 적용된다. | [R1551](../research/results/rtm-autoresearch-1551-inversion.json) |
| 답을 믿는 정도를 그대로 두고 도구 예측을 따로 학습하면? | 변화 시점 변경 조건에서 정상 전달 평균 오차가 31개 중 가장 낮았지만 내부 쓰기 제거와의 차이가 불확실했다. 통상에서는 복귀 뒤 오차가 커졌다. | [R1553](../research/results/rtm-autoresearch-1553-conditional.json) |

## 결과를 해석할 때

확인 여부와 내부 쓰기를 구분해야 한다. 통상 조건에서 R1539의 내부 쓰기를 켜고 추가 확인을 받으면 추가 확인을 생략한 직접 계산보다 오차가 0.000441 낮았다. **같은 확인을 받은 직접 계산**과 비교하면 오차가 0.000030 높았다. 확인이 제공한 정보를 내부 구조의 성능으로 계산하면 이 둘이 섞인다.

기존 도구의 상태와 관측에서 직접 계산한 가설 확률을 모델이 입력으로 받는다. 모델이 관측만으로 새로운 원인을 발견하는 능력은 이 시험의 평가 대상에 포함되지 않는다. R1539는 고정된 영어 질의와 마지막 블록의 두 위치를 사용한다. 직접 대조와 학습 계수 수를 맞췄지만 백본 실행 시간이 더 든다. 비활성 경로 여섯 문장의 전체 어휘 로짓 보존은 일반 능력의 포괄적 검증으로 해석할 수 없다.

## 저장본에서 채점 재현

저장소 루트에서 연구용 Python 환경을 활성화한다. 다음 명령은 저장된 서명과 결과를 검증한다. 새 요청을 보내지 않는다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dir=$(mktemp -d)
python research/evaluations/rtm_age_audit_write_score.py \
  2d3628cddf05a5b3667be39b50d8f4f2c10e07c2f6f6bf157d8c9433ce8e06b4 > "$dir/write.json"
cmp "$dir/write.json" research/results/rtm-autoresearch-1540-write.json
python research/evaluations/rtm_age_audit_rewrite_score.py \
  10ace71bed40948ad5c32901df0ecae36298b5ad72736daee539490845d6c341 > "$dir/rewrite.json"
cmp "$dir/rewrite.json" research/results/rtm-autoresearch-1542-rewrite.json
```

[두 위치의 학습과 전체 모델 검사](experience-trust-followup.md#r1539-qwen-마지막-블록-학습-결과-고정)에는 별도 체크포인트가 필요하다. 채점 결과와 원본은 연구 브랜치에 있다.

다음 명령으로 신뢰도 학습과 구조적 상한을 검산할 수 있다. 정답을 미리 보고 선택한 상한은 학습한 모델의 점수와 구별한다.

```sh
python research/evaluations/rtm_age_audit_trust_score.py \
  d183a0a530e51d67daec03528fb676bf07ccd2f3891fa16b9513dd080ba8e0c8 > "$dir/trust.json"
cmp "$dir/trust.json" research/results/rtm-autoresearch-1548-trust.json
for spec in 1549:channel_ceiling:ceiling 1550:noninverting:noninverting 1551:inversion:inversion
do
  run=${spec%%:*}
  rest=${spec#*:}
  python "research/evaluations/rtm_age_audit_${rest%:*}.py" > "$dir/$run.json"
  cmp "$dir/$run.json" "research/results/rtm-autoresearch-$run-${rest#*:}.json"
done
```

조건별 예측의 학습 결과는 다음과 같이 검증한다.

```sh
python research/evaluations/rtm_age_audit_conditional_score.py \
  1b66bb29636802fcda6fffd97edf872a7da7d0bca2a153694c789d20c38ede1a > "$dir/conditional.json"
cmp "$dir/conditional.json" research/results/rtm-autoresearch-1553-conditional.json
```
