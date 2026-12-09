# RTM 통합 설계 후보와 검증 판정

2026-12-08. [개념 기준선](concept-freeze-v0.3.md), [P01–P23 추적성](design-traceability-v0.1.md), [종료 관문](m3-exit-gate.md), [탐색 절차](../research-history/autoresearch-program.md). 기존 A/B 요구를 유지한다. 상태는 설계 리뷰 후보이며 M1–M3 동결 판정은 열린 상태다.

## 아키텍처와 물리 경계

1. **공통 사건 계층.** 도구 호출 전 공개 입력, 사전 정책·어휘, 관측 결과와 유효 범위, 기록 순번, 정정·철회의 출처를 보존한다. 관측은 목표의 보상과 분리한다. 질의 prefix에서 허용된 관측만 모델에 전달한다. [admission](mathematical-admission-v0.2.md)과 [원본 기록](parallel-mathematical-pilot-v0.15.md).
2. **Track A.** 원본 경험에서 질의 시점에 episodic 및 pair-conditioned 관계 기여를 산출한다. 선언된 그룹을 기준으로 기여를 집계하고, 활성 기여가 달라지면 이전 그룹 기여 전체를 재생한다. A의 관계 슬롯은 고정된 경우의 비교 기준이다. 일부 관계의 표현·미분·수치 경계는 기존 수학 증거에 따른다. [A의 수학 명세](mathematical-design-v0.2.md)와 [실제 E/R 재생](mathematical-neural-replay-v0.2.md).
3. **Track B.** 경험과 질의 독립 관계 상태를 구별한다. 재구성한 적격 관측에서 bounded slot 상태를 계산하고 교정된 cohort에서 구조 후보를 평가한다. 수락한 단일 병합은 순번, 판정, 가중치·정책·근거 버전을 묶어 게시한다. 다른 질의에 재사용하는 조건과 무효화 시점을 조회 계약으로 검사한다. [구조와 계보](parallel-mathematical-pilot-v0.8.md), [정정·선택](parallel-mathematical-pilot-v0.11.md), [저장·복구](parallel-mathematical-pilot-v0.13.md).
4. **결과 출력과 어댑터.** M4 기준은 동일 관측 및 공개 입력에서 결과 분포를 직접 비교한다. 목표에 따른 행동 순위는 동일 분포에 별도 utility를 적용한다. M6에서 동결 백본의 조건부 잔차, 활성 기억 간섭, KL·기존 능력 및 비용을 판정한다. [기능 전이](functional-transfer-v0.1.md), [동결 백본 연결](parallel-mathematical-pilot-v0.5.md).
5. **평가와 저장.** 탐색은 탐색용 데이터에서 반복하고 최종 후보 평가는 사전 고정된 예측 함수와 별도 그룹에서 한 번 수행한다. 같은 holdout에서 여러 후보 중 고를 때는 전체 고정 집합의 동시 하한을 적용한다. 원본 사건과 정책은 복구할 수 있는 출처로 연결한다. 현재 물리 참조는 POSIX 단일 writer에 한정한다. [동시 평가](parallel-mathematical-pilot-v0.14.md), [공개 이력](parallel-mathematical-pilot-v0.15.md).

대표 shape에서 36×33 binary64 관계 상태는 9,504바이트다. 256개 경험의 길이 32 key와 value 원소 배열은 131,072바이트다. 원본과 인덱스, 버전 및 계보, allocator, activation, 저장 I/O와 forward/backward 비용은 별도 계수한다. 복구 참조의 prefix 전체 재생과 생산 캐시의 실제 비용은 동등한 메트릭으로 측정한다. [물리 비용 출발점](m3-exit-gate.md#탐색-012의-관문-기여--단일-병합-게시), [수학 대조군](mathematical-comparators-v0.2.md).

## 근접 연구와 대조 설계

아래 행은 이전 [선행연구 감사](prior-art-audit-v0.1.md)에서 확인한 범위를 확장한다. 바로 연결된 방법 절과 버전에 대한 정적 검토다.

| 비교 | 확인한 방법·구현 | RTM 검증에 반영 |
| --- | --- | --- |
| H-EPM | 논문 §4.2–4.3은 성공 궤적의 전이 빈도에 역순회 길이 보너스를 더하고, 상태 요약 또는 전이 가중치로 다음 도구를 추천한다. 고정 ToolSandbox 파일에서는 milestone similarity가 0.55보다 큰 궤적을 입력으로 하고, 코드가 순서상의 전이와 요약 전후 연결을 센다. 논문의 서술은 궤적 단위이므로 이 코드 경로와 동일하다고 가정하지 않는다. [원문](https://arxiv.org/html/2512.07287v2#S4.SS2) · [필터](https://github.com/LISijia-dev/H-EPM/blob/4ad8ad335fe63d365f4baf97df77e19055c79f1c/ToolSandbox/build_graph.py#L115-L145) · [전이](https://github.com/LISijia-dev/H-EPM/blob/4ad8ad335fe63d365f4baf97df77e19055c79f1c/ToolSandbox/build_graph.py#L150-L223) | 성공 위주 전이 대조와 동일 호출·요약 예산을 포함한다. 경험과 절차 관계의 조합은 이미 제안되어 있다. |
| Rethinking Tool Graph Memory | §3–4의 제한된 ablation에서 무작위·제안 제거와 호출 장려 조건이 일부 이득을 유지했다. 성공·실패의 같은 요약을 묶어 자연어 통찰을 검색하는 방법이 비교 조건에서 강했다. 분석은 도구 전이 그래프와 해당 벤치마크에 한정된다. [원문](https://arxiv.org/html/2610.21571v1#S3) | 동일 도구 호출·샘플·토큰, 무관·무제안 대조와 같은 관측의 텍스트 통찰을 포함한다. |
| Engram Adapter | §3 및 Proposition C.1은 여러 해시의 점유 마스크와 학습 scalar gate로 동결 백본의 잔차 주입을 조절한다. 초기 zero-occupancy의 항등과 학습 이후의 유지 성능을 별도로 다룬다. [원문](https://aclanthology.org/2026.findings-emnlp.200.pdf) | 비활성 경로 항등, 활성하되 무관한 기억의 간섭, 동등 예산의 gated 및 always-on 대조를 각각 검사한다. |
| Pan 등 CLS | 고정 코드에서 질의 embedding으로 masked LoRA를 선택해 에피소드를 복원하며 consolidation 코드에는 학습한 LoRA를 기반 가중치에 병합하는 경로가 있다. [라우팅·복원](https://github.com/xup5/Continual-Episodic-Memory-in-Large-Language-Models/blob/c19a5429dcd6b2f14229f0ef7796f63b4924e668/utils/MEGa_masked.py#L437-L483) · [병합](https://github.com/xup5/Continual-Episodic-Memory-in-Large-Language-Models/blob/c19a5429dcd6b2f14229f0ef7796f63b4924e668/experiments/7_consolidation_reconstruction/ely_embedding_recall.py#L2215-L2241) | 에피소드 라우팅·통합 자체는 기존 방법이다. RTM은 동결 가중치 아래 활성 사건의 수정·제외 결과를 전체 재생과 대조한다. |
| Nested Learning | §7.1 식 70–71에서 여러 빈도로 갱신하는 연쇄 MLP 블록을 정의한다. [원문](https://arxiv.org/html/2512.24695#S7.SS1) | 상태의 재생과 학습 파라미터 갱신은 서로 다른 보장이다. 시간척도 구분 자체는 선행성이 있다. |
| ToolAtlas | §3은 검증된 probe와 trace·도구·전략 그래프를 통해 공급자 측 기억을 만들고, 조회 단계에 그래프 탐색을 적용한다. 논문이 제시한 공개 저장소는 2026-12-08 재확인에서 HTTP 404였다. [원문](https://arxiv.org/html/2607.11126v1#S3) · [코드 주소](https://github.com/PuppyKnightUniversity/ToolAtlas) | 같은 사전 probe와 실행 예산에서 공급자 측 외부 기억도 비교 대상이다. 검증된 도구 관계, 실패 경계 및 환경 전이는 선행 연구에 나타난다. |

검증할 연구 질문은 **같은 정보와 연산 예산에서 내부의 버전된 관계 상태가 강한 텍스트·통계·일반 신경망·외부 기억 대조군에 비해 새 조건의 결과 예측 및 정정 후 회복을 개선하는가**다. 게이트, 모듈 위치, 가산 재생의 대수나 경험·관계 구분에 단독 신규성을 부여하지 않는다.

## 종료 판정에 남은 근거

| 관문 | 지금 확인된 것 | 동결 조건 |
| --- | --- | --- |
| G01/G02 | 입력 자격과 시간 순서, 원본·게시·평가의 재생, 두 후보의 핵심 연산 | 실제 배포 source의 인증, freeze된 split·지원 예산, 각 후보의 포함 연산·합의된 scope를 확정한다. |
| G03/G04/G05 | exact 집계와 finite replay, 비교 그래프의 역전파·work proxy, bounded 구조 반례 | 선택한 dtype과 경계값의 보수 수치 판정, 학습 및 read/write/revision 비용의 통합 상한, 대조군의 공통 정보·비용 규칙을 동결한다. |
| G06 | 결측 하한, 독립 그룹의 고정 후보 동시 하한, 단일 holdout 공개 참조 | 실제 독립성의 출처와 배포 시 label 접근 및 위험/coverage 요구를 확정한다. 그룹 ID의 분리만으로 독립성을 판단하지 않는다. |
| G07/G08/G09 | P01–P23 초안 추적, 추가 원문·고정 코드 비교, 독립 CI | P15–P18 등의 장기 요구와 검증한 범위를 함께 명시한다. 남은 문헌·수치 비교 및 전체 M1/M2/M3의 독립 리뷰를 완료한 뒤 최종 버전을 기록한다. |

GB10에서 실제 학습과 효용 비교를 시작하는 조건은 M1–M3 종료다. 로컬의 설계 증거는 합성 고정 예제, 정리와 반례 및 독립 실행으로 해석한다.
