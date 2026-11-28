# RTM 기능적 전이와 불확실성: 추가 선행연구

2026-11-28. [#9](https://github.com/JDeun/relational-tool-memory/issues/9) 및 [#12](https://github.com/JDeun/relational-tool-memory/issues/12)의 범위 확장. 공식 초록/기관 서지 및 검색에 노출된 저자 원고 부분을 확인했다. 이번 조사에서 전체 논문/수식/공개 코드/학습 재현까지 감사한 것은 아니다.

| 연구 및 확인 범위 | 겹치는 개념 | RTM 요구 및 실험상 함의 |
| --- | --- | --- |
| Montesano et al., 2008, [Learning Object Affordances: From Sensory–Motor Coordination to Imitation](https://doi.org/10.1109/TRO.2007.914848); [기관 서지](https://scholar.tecnico.ulisboa.pt/records/4d218aa2-21cd-4b09-814a-47d5d942bd96), [저자 원고](https://vislab.isr.tecnico.ulisboa.pt/publications/08-ieeetro-affordances.pdf)의 검색 초록 | 행동·객체·결과 관계를 환경 상호작용으로 학습하는 Bayesian network 모델 | T21의 기능 관계/affordance 자체는 오래된 문제. 같은 관측 조건에서 알려지지 않은 기능의 예측을 비교; 로봇 결과를 API 도구 성능의 증거로 가져오지 않음 |
| Ben-David et al., 2010, [Impossibility Theorems for Domain Adaptation](https://proceedings.mlr.press/v9/david10a.html), 공식 초록 및 검색에 노출된 정리 부분 | source와 target 간 관계 가정 없이는 unlabeled target 적응의 보장 불가능; 관측상 구별 불가한 labeler 사례 | 같은 descriptor가 같은 실제 결과를 보장하지 않음. family/template/condition holdout, 두 세계 반례, 강한 가정을 별도 명시. 본 RTM 식이 논문의 정리를 일반적으로 재증명한다고 주장하지 않음 |
| Barreto et al., 2017, [Successor Features for Transfer in Reinforcement Learning](https://proceedings.neurips.cc/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html); [2018 후속](https://proceedings.mlr.press/v80/barreto18a.html), 공식 초록 | 같은 환경 dynamics에서 보상 변경 시 전이; successor features와 generalized policy improvement | P20~P22의 지식/보상 분리 자체는 신규성이 아님. RTM V0는 단일 outcome 분포와 utility, RL successor feature/GPI 보장과 구분. 동일 dynamics에서 goal만 바꾼 대조와 dynamics shift를 분리 |
| Guo et al., 2017, [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html), 공식 초록 | neural confidence의 calibration 문제 및 temperature scaling | raw softmax나 memory mass를 confidence라고 간주하지 않음. held-out NLL/Brier/ECE와 validation-only calibration을 비교. temperature scaling은 가능 후보이며 현재 참조에서 학습하지 않음 |
| Geifman & El-Yaniv, 2017, [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html); [SelectiveNet 2019](https://proceedings.mlr.press/v97/geifman19a.html), 공식 초록 | reject option 및 risk-coverage trade-off, 학습된 rejection | P19의 기권 자체는 선행 연구 있음. validation fixture의 empirical threshold 선택을 이 논문의 통계적 risk 보장 또는 SelectiveNet 구현이라고 부르지 않음 |

## 후속 비교 원칙

- 기능 표현 및 전이의 일반적 선행성, 지식/목표 분리, 기권은 독립 신규성 후보에서 제외한다.
- 예측 성능, 기권의 coverage/risk, memory revision 후 회복, source·condition shift를 각각 평가한다.
- 실제 causal affordance, successor features와 다단계 policy transfer, calibration/rejection의 이론·알고리즘 및 공개 구현의 상세 비교는 해당 실험 단계에 앞서 계속 검토한다.
- [기존 AI 기억 연구](prior-art-audit-v0.1.md), [revision/provenance/IVM](revision-prior-art-v0.1.md)의 미완료 원문/코드 검증을 대체하지 않는다.

연구 질문은 여전히 동일 정보·비용의 단순 기억과 비교해 근거 기반 관계 메모리가 미경험 기능의 예측 및 정정 후 적응을 개선하는가이다. [기능 전이 계약](functional-transfer-v0.1.md)의 합성 참조는 이 질문에 대한 성능 실험이 아니다.
