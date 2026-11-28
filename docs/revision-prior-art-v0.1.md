# RTM: 지식 수정·출처·증분 계산 선행연구 감사

2026-11-28. [#9](https://github.com/JDeun/relational-tool-memory/issues/9), [기존 AI 기억 연구 감사](prior-art-audit-v0.1.md)의 확장. 이번 조사에서 확인한 것은 원 논문의 공식 초록, 기관 서지, 공개 초록 및 저자/학술기관 설명이다. 전체 방법·정리의 독립 증명 또는 공개 구현 재현은 수행하지 않았다. 이 범위만으로 특정 선행 연구에 RTM과 동일한 기능이 없다고 판정하지 않는다.

## 1. 기호적 지식 수정과 관계 기억

| 연구 / 1차 출처 | 확인한 핵심 | RTM에 주는 요구 및 비교 |
| --- | --- | --- |
| Doyle, 1979, [A Truth Maintenance System](https://dspace.mit.edu/entities/publication/5377b306-4ecc-4687-b1f5-78cbb4a0543a), MIT AI Memo 521 | 이유/정당화에 기초해 신념을 유지하고 가정의 모순을 수정, dependency-directed backtracking | 관측 → 가설 → 파생 지식의 근거와 재평가는 선행 문제다. 단순 ID 링크가 아니라 근거가 철회될 때 어떤 결론이 남는지 시험 |
| de Kleer, 1986, [An assumption-based TMS](https://doi.org/10.1016/0004-3702(86)90080-9) | 정당화뿐 아니라 가정 집합을 이용해 일관되지 않은 정보 및 여러 후보 해를 다룸 | 경쟁 가설/문맥을 보존하는 것 자체의 신규성 주장 금지. P15의 후보별 조건·상충·미확정 상태는 별도 후속 과제 |
| Alchourrón, Gärdenfors, Makinson, 1985, [Partial meet contraction and revision functions](https://doi.org/10.2307/2274239); [SEP 검토](https://plato.stanford.edu/archives/spr2024/entries/logic-belief-revision/) | 명제를 도입/철회하는 이론 변경, partial meet contraction과 합리성 공리 | ADD, CORRECT, RETRACT와 신념 수준의 revision을 구별. RTM은 불확실한 경험·조건부 결과 예측을 대상으로 하므로 AGM의 논리적 폐쇄/최소 변경 공리를 만족한다고 주장하지 않음 |

특히 사용자의 원문 T23/T31에서 제기한 가설 수정과 근거 철회는 기호적 지식 수정의 오래된 문제에 직접 연결된다. 다음 버전에서 별도 TMS-style 명시적 가설 레지스트리 대조군을 설계할 수 있으나 이번에는 원 논문의 알고리즘을 구현하지 않았다. 고정 슬롯에 대한 수치적 갱신만으로 TMS/AGM의 가설 수정 문제를 해결했다고 쓰지 않는다.

## 2. 데이터 출처 및 변경분의 재계산

| 연구 / 출처 | 확인한 핵심 | RTM의 설계 함의 |
| --- | --- | --- |
| Gupta, Mumick, Subrahmanian, 1993, [Maintaining views incrementally](https://doi.org/10.1145/170036.170066), [저자 기관 초록](https://www.cs.umd.edu/projects/hermes/publications/abstracts/mvi.html) | 원본의 삽입·삭제·수정에 대응하는 materialized view 갱신, derivation counting, 재귀 view의 delete-and-rederive | 가산형 제외 및 전체 재구성 비교는 증분 계산의 기본 계약. 파생 슬롯에 여러 지지 근거가 있으면 하나 철회로 슬롯 전체를 무조건 없애면 안 됨 |
| Green, Karvounarakis, Tannen, 2007, [Provenance Semirings](https://doi.org/10.1145/1265530.1265535), [서지](https://dblp.org/rec/conf/pods/GreenKT07.html) | semiring annotation으로 여러 provenance semantics를 표현; Datalog까지 확장 | 관측 ID의 집합만 보관하는 것과 대안/결합 derivation을 보관하는 것은 다름. V0의 가산 기여 추적을 완전한 semiring provenance로 부르지 않음 |
| Amsterdamer, Deutch, Tannen, 2011, [Provenance for Aggregate Queries](https://arxiv.org/abs/1101.1110) | 단순 tuple annotation만으로 aggregation의 출처를 표현하기 어렵고 집계값 자체의 provenance를 확장 | RTM의 S,n 및 가중치/분모, group membership, scope mask까지 추적. contributor ID만으로 수치 영향이 결정되지 않음 |
| McSherry et al., 2013, [Differential dataflow](https://www.microsoft.com/en-us/research/publication/differential-dataflow/) | 변하는 입력에 대해 증분 및 반복 계산 지원, 중첩 iteration | RTM의 전후 group 기여량 차분은 일반적인 증분 계산의 특수한 적용. deltaUpdate의 단순 집합 비교로 속도 이득을 주장하지 않음 |
| Budiu et al., [DBSP](https://arxiv.org/abs/2203.16684), 2023; 확장 논문 [2025](https://doi.org/10.1007/s00778-025-00922-y) | 스트림 연산의 일반적 증분화, 그룹·집계 및 재귀 질의 | 고정 상태 집계의 정정/replay는 강한 비신경망 대조군을 가져야 한다. full recomputation oracle과 증분 비용은 별도 비교 |
| Jensen & Snodgrass, 1996, [Semantics of time-varying information](https://doi.org/10.1016/0306-4379(96)00017-8) | 유효 시간과 transaction time의 분리 | observed time, validity window, committed/available time, snapshot seq를 분리. 늦게 받은 정정을 과거의 판단에 소급 적용하지 않음 |
| Bourtoule et al., [Machine Unlearning](https://arxiv.org/abs/1912.03817), 2019 preprint/2021 | SISA는 훈련 데이터 영향 제거의 재학습 비용을 줄이려는 방법 | RTM은 고정 encoder의 배포 기억 상태를 수정하는 과제. 훈련 시 학습한 영향, 정보 누출, 개인정보의 영구 삭제를 보장하지 않음 |

## 3. 인과 및 표현의 대조군

- Pearl, 2009, [Causal inference in statistics: An overview](https://escholarship.org/uc/item/6d71p32b): 관측 분포를 넘어선 인과적 질문에는 모델과 식별 가정이 필요하다. RTM의 evidence-removal은 계산 내부 개입이며 현실 인과 효과가 아니다. 동일 관측을 생성하는 여러 원인이 존재한다면 관측만으로 정답을 강제하지 않는다.
- Zaheer et al., 2017, [Deep Sets](https://papers.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html): 집합 입력의 순열 불변 함수와 신경망 구조에 대한 선행성. RTM 슬롯의 평균·가산 집계는 일반 set pooling보다 유용한 구조적 inductive bias인지 비교한다.

## 4. 실험 및 신규성 제한

RTM이 검증할 후보는 (i) 배포 중 관측 가능한 조건과 수정 이력을 보존하고, (ii) 기능적·조건부 관계를 학습해 전이하며, (iii) 동일 관측 및 비용의 단순 기억보다 독립 query의 예측과 적응이 개선되는지다. 단순 합/차, 시간축, 데이터 계보, 그래프, 근거 철회를 독립 신규성으로 주장하지 않는다. 내부 어댑터는 후속 비교다.

우선순위 대조군: 동일 E 기반 episode retrieval, 명시적 scope/group-aware 조건별 빈도/교차 통계(정확 replay), generic Deep Sets-style pooling, TMS-style 가설 레지스트리(가설 갱신 단계에 해당), ToolMem/ExpeL-style text memory, 이후 기존 AI 기억/정책 방법. 원 논문 재현과 inspired/style 구현을 구분한다.

다음 검토 관문: TMS/ATMS/AGM의 실제 규칙·모순 처리, aggregate provenance/DBSP의 전체 연산 및 구현(직접 실행 전), causal discovery의 구체 식별 방법, 그리고 #9에 남은 ToolAtlas/H-EPM/Engram Adapter/Pan CLS/Nested Learning/BASM의 전체 방법·코드 비교. 이 문서로 M1 전체를 완료하지 않는다.
