# RTM 선행연구 심층 비교 — 1차 감사

2026-11-28. [#1](https://github.com/JDeun/relational-tool-memory/issues/1), [#9](https://github.com/JDeun/relational-tool-memory/issues/9). [기존 비교](related-work-and-rl.md)와 [당시 문헌 언급](../research-history/prior-art-lineage.md)을 확장한다. 아래 범위에서 이번에 원문·검색 결과·코드를 실제로 확인했다. 학습/코드 실행/논문 재현은 수행하지 않았다.

## 1. 증거 수준

- A: 초록/공식 서지/저자 설명만 확인.
- M: 원문의 명시한 방법 절/수식 확인(전 논문 전수 감사가 아님).
- C: 명시 SHA와 파일의 정적 코드 확인(실행 아님).
- R: 독립 실행/재현. 이번에는 R 없음.

| 연구·근거 | 표현 및 쓰기/학습 | 읽기/결합 | 정정 및 전이 관점 | RTM에서 필요한 대조 |
| --- | --- | --- | --- | --- |
| [Engram v1](https://arxiv.org/html/2601.07372v1) §2.1–2.4, 식 1–5 (M+C) | 토큰 suffix의 압축/다중 해시로 주소를 정하고 학습된 임베딩 표 사용 | hidden state와 key/value 투영으로 gate, 짧은 causal conv 및 residual | 정적 언어 패턴 조회 중심; 배포 경험 사건의 제외 재계산을 이 절에서 확인하지 않음 | 동일 파라미터/연산의 gate, 표·generic pooling |
| [Engram Adapter](https://aclanthology.org/2026.findings-emnlp.200/) 공식 초록 (A) | 동결 백본에 국소 n-gram 일치와 occupancy를 이용하는 post-hoc 적응 | 선택적 residual 주입과 학습 scalar gate | 도메인 적응과 OOD 보존; 경험 기록 단위 수정 및 도구 전이는 상세 방법 미검증 | 무관 기억 보존, LoRA/조건부 adapter 비용 |
| [Pan et al. CLS](https://elifesciences.org/reviewed-preprints/112891v1) 검색에 노출된 Methods/그림 설명 (M 부분) | 개별 에피소드를 masked LoRA에 빠르게 기록, consolidation에서는 기본 가중치를 변경(고랭크 LoRA merge) | 에피소드 재구성과 iRAG; 직접 QA와 구분 | 개별 기억 및 통합 기억 선행성. 연구 평가의 filtered/unfiltered 구분 중요. 고정 φ의 사건 제외와는 보장 대상 다름 | 에피소드 조회 vs 통합 vs 결합; retention과 업데이트 비용 |
| [Nested Learning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html) 및 [arXiv](https://arxiv.org/abs/2512.24695) (A) | 서로 다른 context flow의 중첩 최적화, self-modifying module/continuum memory | 여러 갱신 수준의 학습 구조 | 다중 갱신률 자체를 신규성으로 삼을 수 없음. 구체식·공개 구현 추가 감사 필요 | 상태 갱신과 파라미터 갱신 분리 |
| [H-EPM](https://proceedings.mlr.press/v306/li26bn.html) 공식 초록 (A) | 반복 tool-to-tool 의존성을 procedural graph, 엣지에 episodic context 요약. 성공 경험의 재사용 | 추론·훈련의 상황별 부분 경험 재사용 | 상보적 경험·관계 구조가 이미 있음. 실패 및 정정 semantics는 본문 확인 필요 | 성공-only, 텍스트 통찰, 관계 제거, 비용 |
| [KATE v1](https://arxiv.org/html/2606.10875v1) §3.1.2, §3.2.1; [ACL](https://aclanthology.org/2026.findings-acl.710/) (M+C) | trajectory/경험 summary/intent 지식 베이스; knowledge-aware post-training(SFT/RL) | 유사도 threshold TopK 프롬프트 삽입(식 3–5), 여러 행동 후보 집계 | instance-level 지식 우위와 무조건 결합의 한계가 보고됨. 동일 경험의 제외/replay 보장은 확인 범위 밖 | 같은 지식·샘플 수의 retrieval, E-only, text insight, E+R |
| [ToolAtlas v1](https://arxiv.org/html/2607.11126v1) §3.1–3.3 (M; C 접근 실패) | 검증 가능한 seed task/probe 실행, trace/capability/strategy 그래프 유도. tool node에 affordance/boundary/co-usage | 최초 trace 조회 후 예산 제한 그래프 탐색, task guidance 압축 및 에이전트 memory slot 제공 | provider-side 도구 기억, 실제 실행 검증, cross-tool 구성 및 환경/에이전트 전이. trace-tool/strategy 연결도 이미 있음 | 동등 probe·trace 예산의 외부 memory와 내부 memory 비교, 정확한 근거 제외/재평가 |
| [Rethinking Tool Graph Memory](https://arxiv.org/abs/2610.21571) 초록 및 [저자 연구실 설명](https://galsang.github.io/hyu-nlp-publications/papers/tool-graph-memory.html) (A) | 성공/실패 episodic summary에서 군집별 자연어 통찰을 얻는 대안 | 최근 문맥과 유사한 summary의 통찰 주입 | 저자 보고: 그래프의 일부 이득이 추가 호출로 설명, 텍스트 대안이 유용 | 같은 호출·샘플·토큰, random/no guidance, 텍스트 soft prior |
| [ToolMem](https://arxiv.org/html/2510.06664v1), [ExpeL](https://arxiv.org/html/2308.10144v3), [Titans](https://arxiv.org/html/2501.00663v1), [ToolMaster](https://arxiv.org/html/2601.12762v1) | 기존 감사 참조 | [이전 분석](related-work-and-rl.md) / [ToolMaster](toolmaster-audit.md) | 경험 기반 업데이트, 사례·통찰, 내부 기억, trial+RL의 선행성 | 동등 정보/예산, 기존 코드 재현과 style 대조군 구분 |

원문을 열지 못한 Engram Adapter/H-EPM은 공식 검색 결과의 초록으로 범위를 제한했다. Nested Learning의 arXiv HTML은 접근 실패했고 NeurIPS 공식 초록을 확인했다. Pan 논문은 eLife reviewed preprint v1의 검색에 노출된 Methods와 평가 설명을 읽었으며 페이지 직접 열기는 실패했다. 전체 원문을 읽었다고 쓰지 않는다.

## 2. 정적 코드 고정점

**Engram**: [deepseek-ai/Engram @ fb7f84a](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e).

- [engram_demo_v1.py L262–320](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py#L262-L320): n-gram hash 주소 및 embedding lookup.
- [L326–376](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py#L326-L376): forward의 lookup, gate, value projection. 논문 식 4의 개념과 대응하며 데모에는 signed sqrt 변환도 관찰된다. 논문의 전체 분산 학습·수치 결과 재현으로 해석하지 않는다.

**KATE**: [hypasd-art/KATE @ 7e9e184](https://github.com/hypasd-art/KATE/tree/7e9e184313980bf5346e63887c0f861f7ac9c4bc).

- [README L92–116](https://github.com/hypasd-art/KATE/blob/7e9e184313980bf5346e63887c0f861f7ac9c4bc/README.md#L92-L116): 성공 trajectory 추출, summary, embedding 생성 절차.
- [app_world/memp.py L184–201, L292–337](https://github.com/hypasd-art/KATE/blob/7e9e184313980bf5346e63887c0f861f7ac9c4bc/app_world/memp.py#L292-L337): 유사 사례 조회 및 trajectory prompting.
- [app_world/appworld_test.py L362–452](https://github.com/hypasd-art/KATE/blob/7e9e184313980bf5346e63887c0f861f7ac9c4bc/app_world/appworld_test.py#L362-L452): parallel decode 설정 및 후보 집계 분기. README/트리에는 BFCL-v4 관련 데이터도 있으므로 논문 BFCL-v3 실험과 동일하다고 가정하지 않는다.

두 저장소의 재귀 파일 목록 및 위 코드의 관련 줄을 정적으로 확인했다. 전체 학습 데이터, 전체 코드, 라이선스, 가중치, 재현 실험은 미검증이다. ToolAtlas 논문에 명시된 [공개 저장소](https://github.com/PuppyKnightUniversity/ToolAtlas)는 재조회에서도 404. 이는 공개 구현이 존재하지 않는다는 증거가 아니다.

## 3. 수학·연산 차이와 연구 주장

Engram: 토큰 패턴으로 결정되는 주소에서 학습된 행을 꺼내 hidden-state gate를 적용한다. RTM 후보는 배포 경험 사건이 바뀔 때 활성 집합과 관계 상태가 바뀐다. **gate 자체에는 신규성 주장을 하지 않는다.**

KATE: 조건부 검색 결과를 문맥에 삽입하고 독립 샘플의 행동을 집계한다. RTM의 고정 로그 예측은 정책·샘플 수를 고정해 메모리 표현 효과를 평가해야 한다. 자연어 instance-level 기억이 강한 대조군이다.

ToolAtlas: 세 종류 그래프와 trace 연결, 검증 실행 및 memory induction을 명시한다. 추상적 '도구 관계 학습', '실패 경계', 'provenance link', '도구 간 전이'는 독립 신규성 후보에서 제외한다. 확인한 방법 절에서 **특정 원시 관측의 정정/제외 이후 동일 학습 파라미터 아래 모든 영향을 받은 기억/예측을 재구성하는 계약**을 별도로 확인하지 못했지만, 그 부재를 증명한 것은 아니다. provider-side vs internal이라는 구현 위치의 차이만으로도 충분하지 않다.

Pan CLS와 Nested Learning은 상보적/다중 시간척도 기억의 선행성이다. 고정 슬롯 평균은 구조 발견과 동치가 아니며, 가산 집계의 제외 등식은 대수적 성질이다. 신규성을 주장하기 전에 belief revision, truth maintenance, incremental/decremental sufficient statistics, provenance, machine unlearning(훈련 가중치 vs 배포 상태), temporal validity/knowledge editing을 직접 감사해야 한다.

**현 연구 질문(후보):** 동일한 관측·도구 명세·추론 및 업데이트 비용을 줄 때, 조건부 관계 메모리가 강한 외부 텍스트/통계/일반 신경망 메모리에 비해 미경험 기능의 결과 분포와 정정 후의 예측 회복·부수 손상을 개선하는가? 단순 그룹 통계/replay가 동등하면 방법을 축소한다.

## 4. 미완료 및 다음 관문

- Engram Adapter, H-EPM, Nested Learning, Pan CLS의 전체 방법·수식 및 코드 고정; BASM, Hippocam, DualPM, causal affordance 등 남은 후보 비교.
- ToolAtlas 공개 구현 접근 재시도; 실행/검증 예산을 분리한 비교. Rethinking의 전체 논문 방법과 paired 통계 확인.
- 수정·정정·lineage 분야의 근접 선행연구를 별도 감사(아직 수행하지 않음).
- KATE 및 Engram 전체 실행/라이선스/데이터 확인은 실제 비교군 구현 이전에 수행.

M1은 진행 중이다. 연구 가설을 좁혔지만 학술적 신규성이나 성능을 확인한 것은 아니다.
