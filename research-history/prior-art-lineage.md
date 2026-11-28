# 당시 대화에서 언급된 선행연구

기준: [T01~T38 전사본](transcripts/2026-11-28-rtm.md). 이는 문헌이 **대화에서 언제 어떤 이유로 등장했는지**에 대한 기록이다. 당시 어시스턴트가 제시한 문헌명·링크·설명은 원문/코드의 이번 독립 검증을 의미하지 않는다. 해당 문헌의 서지·실제 방법·신규성은 별도 원문 감사 대상으로 남긴다.

| 대화 | 문헌 또는 연구 계열 (당시 언급) | 논의의 역할 |
| --- | --- | --- |
| T03 | TinyStories, nanochat, autoresearch, Dense vs Sparse Pretraining at Tiny Scale | 개인 규모의 아키텍처 실험 가능성 |
| T05 | [Engram](https://arxiv.org/abs/2601.07372), [ToolkenGPT](https://arxiv.org/abs/2305.11554), [ToolGen](https://arxiv.org/abs/2410.03439), [ToolMem](https://arxiv.org/abs/2510.06664), [Titans](https://arxiv.org/abs/2501.00663) | 조건부 언어 메모리와 도구 경험 표현의 차이 |
| T07 | [Toolformer](https://arxiv.org/abs/2302.04761), [STE](https://arxiv.org/abs/2403.04746), ToolMem, [ToolMaster](https://arxiv.org/abs/2601.12762) | 도구 사용 지능 장기 연구 및 시행착오 |
| T13 | Engram, [Engram Adapter](https://aclanthology.org/2026.findings-emnlp.200/), 기존 백본 동결과 학습 모듈 | scratch 학습이 아닌 retrofit 후보 |
| T15 | [Bayesian Tool Affordances](https://doi.org/10.1609/AAAI.V26I1.8433), [PEARL](https://proceedings.mlr.press/v97/rakelly19a.html), [Robot Tool Use Survey](https://pmc.ncbi.nlm.nih.gov/articles/PMC9885045/), Titans, ToolMem, Engram | 단일 경험 대신 조건부 일반화 |
| T17 | [Complementary Learning Systems](https://pubmed.ncbi.nlm.nih.gov/7624455/), [Neural Episodic Control](https://proceedings.mlr.press/v70/pritzel17a.html), Titans, Engram, [H-EPM](https://proceedings.mlr.press/v306/li26bn.html), [EvolveR](https://proceedings.mlr.press/v306/wu26bf.html) | 일화적/통합 기억의 상보성 |
| T20 | H-EPM, ToolMem, [KATE](https://aclanthology.org/2026.findings-acl.710/), [BASM](https://aclanthology.org/2026.findings-emnlp.1141/), [Hippocam](https://arxiv.org/abs/2610.12124), [DualPM](https://arxiv.org/abs/2611.33612), [Experience Rot](https://arxiv.org/abs/2611.20922) | 경험·통합·정정의 중복 위험 |
| T20 | [Pan et al., CLS for LLMs](https://elifesciences.org/reviewed-preprints/112891v1), [Hippocampo-neocortical Interaction](https://doi.org/10.1038/s41467-026-74357-6), [Nested Learning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html), Engram Adapter, [Language Models Need Sleep](https://arxiv.org/abs/2606.03979), ToolkenGPT | 가장 가까운 내부 메모리 아키텍처, 기억 통합, 갱신 주기 |
| T22 | Bayesian Tool Affordances, [A Causal Approach to Tool Affordance Learning](https://doi.org/10.1109/IROS45743.2020.9341262), [Tolman-Eichenbaum Machine](https://doi.org/10.1016/j.cell.2020.10.024), [Tool Cognition in Robots](https://www.nature.com/articles/s42256-022-00500-9), [Neural Relational Inference](https://proceedings.mlr.press/v80/kipf18a.html) | 기능적 전이, 관계 구조, 인과/실험 |
| T24/T26 | Truth Maintenance / Belief Revision, [Causal Relationships of Object Properties and Affordances](https://doi.org/10.1109/LRA.2022.3196125), Neuro-symbolic AI, ILP 등 | 근거 추적, 구조 형성, 지식 수정 |
| T28 | [KnowBert](https://aclanthology.org/D19-1005/), [K-Adapter](https://aclanthology.org/2021.findings-acl.121/), [GreaseLM](https://arxiv.org/abs/2201.08860), Titans, Engram Adapter, CLS | 기존 언어 지능과 새 기억의 결합 |
| T32 | [Causal Discovery with Language Models as Imperfect Experts](https://arxiv.org/abs/2307.02390), [LLMs as Priors](https://arxiv.org/abs/2405.13551), [Reliability of LLMs for Causal Discovery](https://aclanthology.org/2025.acl-long.471/), [Bayesian Active Learning for Bivariate Causal Discovery](https://proceedings.mlr.press/v267/wang25bp.html), [Leveraging LLMs for Causal Discovery](https://arxiv.org/abs/2602.16481) | 오류 가능한 기존 모델 지식 및 경쟁 가설 |
| T38 | [Dyna](https://doi.org/10.1016/B978-1-55860-141-3.50030-4), [RL²](https://arxiv.org/abs/1611.02779), Neural Episodic Control, PEARL, [DreamerV3](https://pmc.ncbi.nlm.nih.gov/articles/PMC12003158/), [Causal RL Survey](https://doi.org/10.1109/TNNLS.2024.3403001), ToolMaster | model-based, meta-, continual RL과 중복·결합 |

## 다음 문헌 검증 관문

특히 T20의 Pan et al. CLS, KATE, H-EPM, BASM, Nested Learning, Engram Adapter, T22의 causal affordance 및 관계 표현 연구는 기존 후속 증거 등록부에서 원문/코드 검증 범위가 충분히 명시되지 않았다. 후보별 원문 접근·버전·수식·학습/쓰기/수정·평가 조건을 확인해 비교표를 확장한다. 이를 완료하지 않은 상태에서 “동일한 연구가 없다”는 과거 설명을 최신 결론으로 채택하지 않는다.

ToolMaster는 T07/T38에서 이미 등장했고, 이후 별도 사용자 요청에 의해 [정적 코드 감사](../docs/toolmaster-audit.md)로 발전했다. [후속 검토](../docs/related-work-and-rl.md)에서 추가된 ToolAtlas, ExpeL 등의 실제 검토 기록도 당시 대화의 역사와 구별한다. 기존 [근거 등록부](../docs/evidence-register.md)의 확인 범위는 그대로 유지한다.
