# 기존 관계가 틀렸는지 확인할 기회를 어디에 쓸까?

**과거에 가능하다고 생각한 가설만 비교하면 기존 가설이 틀렸다는 증거를 놓칠 수 있다.** 두 서비스를 하나씩 바꿔 반례를 먼저 시험하고 마지막 확인을 선택한 방식은 8,192건 중 기존 세 가설로 설명할 수 없는 4,163건 가운데 2,846건을 확인했다. 기존 가설만 우선하던 방식은 한 건도 확인하지 못했다.

## 같은 횟수로 확인하기

두 서비스의 승인 여부가 달라졌다는 보고가 들어오면 보고가 잘못됐을 수도 있고, 그 변화가 요청에 미치는 영향이 달라졌을 수도 있다. 첫째와 둘째 원본 확인, 한 서비스씩 변경, 동시 변경까지 다섯 검사가 있다. 먼저 두 단독 변경을 해 보고, 마지막 한 번으로 원본 한 건이나 동시 변경 결과를 확인할 수 있다.

[R436을 호출하는 실험 코드](../research/evaluations/rtm_repair_memolinkexpand_policy.py)는 로컬 OpenAPI·MCP 시험 환경에 실제 승인 요청을 보낸다. 서비스 간 연결과 변화는 모의로 만들었다. 각 대응은 정확하다고 가정했다. 모든 방법에 같은 검사 수를 배정하고 선택한 검사 결과만 공개했다. 가능한 관계는 두 비트가 만드는 대칭 규칙 여덟 가지로 한정했다. 여기서 발견은 **기존 세 가설과 모순되는 응답을 확인**한 경우다. 미지의 변수를 자유롭게 찾아낸다는 뜻으로 확대할 수 없다.

| 시험 | 비교 결과 | 사전 판정 |
|---|---|---|
| 두 번 확인, 기존 세 관계 | 두 단계 계획 7,243건, 즉시 이득 7,241건, 고정 조합 최고 6,607건 | 추가 계획의 이득 미달 |
| 세 번 확인, 여덟 관계 | 현재와 다음을 함께 고려해 87.71%, 현재만 고려해 80.45%, 세 개입 고정 88.59% | 고정 최고 대비 미달 |
| 세 번 확인, 과거 반례 빈도 제공 | 반전 허용 91.79%, 지속 가정 91.71%, 과거 무시 91.46%, 기존 가설 우선 71.19% | 지속 가정 대비 미달 |

첫 시험은 현재 두 상태를 모두 맞힌 수다. 두 번째와 세 번째는 현재와 다음 시점 정답률의 평균이다. 시험마다 사례와 조건이 다르다. 마지막 시험에서 기존 가설을 우선하더라도 두 단독 개입부터 배정하면 89.25%까지 올라갔다. 어떤 증거를 얻는지 함께 바뀌므로 재시작의 효과만 분리한 수치는 아니다.

## 어떤 경험을 믿을지 결정한 뒤 모델에 적용하면?

[두 요청을 연결한 앞선 모델 실행](record-routing.md)의 예측표에 세 번째 시험이 추정한 상태를 적용했다. 원하지 않는 작업도 언급한 문장에서 두 요청의 수량을 동시에 맞혀야 한다. 8,192개 사례에 현재와 다음, 두 기록 순서를 적용한 32,768회다. 각 행은 같은 서비스와 관측을 반복 사용하므로 구간은 언어별 서비스 쌍을 단위로 구했다.

| 방법 | Qwen | Gemma |
|---|---:|---:|
| 기존 가설 우선과 새 기록 선택 | 71.19% | 69.51% |
| 반례 먼저 확인과 기존 연속 선택 | 81.44% | 79.83% |
| 반례 먼저 확인과 새 내부 쓰기 | **91.79%** | **89.14%** |
| 같은 상태와 같은 선택의 출력 단계 투영 | 91.79% | 89.14% |
| 같은 상태의 직접 계산 최고 | **91.79%** | **90.01%** |

개선된 두 과정을 함께 쓰는 기준은 두 모델이 통과했다. 같은 상태의 직접 최고와 내부 쓰기의 차이는 Qwen 0%p, Gemma −0.87%p였다. 일반 요청에서도 새 내부 방식은 각각 88.23%와 87.15%로 기존 연속 선택 90.22%와 90.99%보다 낮았다. 모의 변화 이력에 고정된 예측표를 적용한 결과다. 모델이 새 규칙을 스스로 학습하는지는 여전히 별도 검증이 필요하다.

## 실험별 근거

- 두 번 확인 · [사전 등록](https://github.com/JDeun/relational-tool-memory/commit/5f997c569f5b2654a2dd600682a1c8b092751a0f) · [입력과 예측 고정](https://github.com/JDeun/relational-tool-memory/commit/033ea0773fd0da873947a656c19fa789fd22a3db) · [R8149](../research-history/experience-trust-followup.md#r8149-두-번의-확인으로-기록-오류와-적용-관계의-변화를-구별하는-시험을-고정했다) · [R8150](../research-history/experience-trust-followup.md#r8150-관계와-원본을-골라-확인하면-고정-조합보다-좋아졌지만-두-단계-계획의-추가-이득은-작았다) · [R8151](../research-history/experience-trust-followup.md#r8151-첫-응답별로-두-번째-확인을-달리하는-계획-36개를-열거해-대조했다)
- 후보 확장 · [사전 등록](https://github.com/JDeun/relational-tool-memory/commit/e31b7a0ec3b11afad33387fa6eb7ad551ad0b1de) · [입력과 예측 고정](https://github.com/JDeun/relational-tool-memory/commit/ce0e14223682e6bd979a3f18335a573173d84340) · [R8152](../research-history/experience-trust-followup.md#r8152-현재-추정과-다음-상황의-세-가지-예측을-다섯-검사-중-세-번-확인한-뒤-고정했다) · [R8153](../research-history/experience-trust-followup.md#r8153-다음-예측도-고려하면-새-규칙을-더-자주-찾아냈지만-모든-관계를-시험하는-방식에는-뒤졌다) · [R8154](../research-history/experience-trust-followup.md#r8154-상태와-규칙-32가지-조합에서-순차-확인과-다음-상태의-예측을-재계산했다)
- 과거 반례의 신뢰 · [사전 등록](https://github.com/JDeun/relational-tool-memory/commit/4cca0ce41c06eaf347a99e28cdbdf5d92f7df822) · [입력과 예측 고정](https://github.com/JDeun/relational-tool-memory/commit/1b0be405901edd0239299a17ff02160c40017488) · [R8155](../research-history/experience-trust-followup.md#r8155-두-단독-개입을-먼저-배정하고-원본-또는-동시-변경을-마지막에-고르도록-했다) · [R8156](../research-history/experience-trust-followup.md#r8156-반례를-먼저-확인하는-이득이-크고-과거-신뢰도를-절반으로-낮추는-추가-이득은-작았다) · [R8157](../research-history/experience-trust-followup.md#r8157-실제-반전-유무에-따라-어느-쪽이-유리한지-다시-검산했다)
- 수량 예측 · [사전 등록](https://github.com/JDeun/relational-tool-memory/commit/cdcfd6a27bd13bff56dab327f18d430a77b31d5c) · [입력과 예측 고정](https://github.com/JDeun/relational-tool-memory/commit/87a99da71490b9f47853304c824b17a60b69026f) · [R8158](../research-history/experience-trust-followup.md#r8158-관측한-다음-상황의-예측을-실제-정답-공개-전에-고정했다) · [R8159](../research-history/experience-trust-followup.md#r8159-두-요청을-동시에-맞힌-비율은-높아졌고-같은-근거의-직접-계산과-차이는-없거나-작았다) · [R8160](../research-history/experience-trust-followup.md#r8160-현재와-다음-기존-관계와-새로운-관계를-나눠-수량을-다시-대조했다)

```sh
python research/evaluations/rtm_repair_reproduce.py --jobs 3 --first 8149 --last 8160
```

[과거를 무시한 뒤 다시 신뢰할 수 있을까?](trust-recovery.md) · [경험 신뢰도 기록](repair-trust.md)
