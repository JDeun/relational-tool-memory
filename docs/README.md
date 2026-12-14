# RTM 연구 성과와 문서 목록

RTM은 관측에서 기억할 관계를 제안합니다. 실제 검사로 경쟁 설명을 가려내고, 확인된 관계는 동결 Qwen 내부에서 읽습니다. 관측과 개입 근거는 리비전 원장에 남습니다. 정정이나 철회가 들어오면 예측에 쓰는 관계를 다시 계산합니다. [원래 개념](concept-freeze-v0.3.md) · [현재 구조도](autonomous-relation-memory.md#구조) · [어댑터 결합 위치와 수식](observed-relation-design.md#데이터와-모델-경로)

## 완료 판정

**핵심 연구 가설과 배포 가능한 RTM 서비스 1.0의 검증을 완료했습니다.** 지원 범위의 도구에서 관측, 계측, 개입, 내부 판독, 정정이 전체 경로로 동작했고, 현재 체크포인트를 사용한 API와 복구 절차를 재현했습니다. 초기 A/B 설계의 가설마다 채택 결과가 달랐으며 그 증거는 실험 기록에 남겼습니다. [현재 설계의 판정](observed-relation-design.md#핵심-가설-판정) · [RTM 서비스 1.0](rtm-service.md)

| 검증 범위 | 현재 판정 |
| --- | --- |
| 관계의 발견과 내부 기억 | 확인 가능한 이진 조건과 제한된 관계 문법에서 완료. 호출자가 제공한 읽기 전용 계측을 바탕으로 최초 로그에 없던 변수를 확인합니다. 검증에 필요한 근거가 부족하면 보류합니다. [계측과 관계 확인](autonomous-relation-memory.md#식별과-정정의-조건) |
| 어댑터의 성능 | 동일 정보를 받은 베이스 Qwen과 학습한 텍스트 DoRA에 대한 개선을 확인한 과제가 있습니다. 직접 통계 계산도 함께 남겼으며, 어댑터의 범용 우위는 미확인입니다. [동일 정보 비교](../research/results/rtm-autoresearch-173.json) |
| 단일 노드 배포 | Mac과 Linux ARM64에서 실제 체크포인트, 인증 API, 영속 원장, 백업과 복구를 검증했습니다. 서비스 토큰은 하나의 신뢰 경계를 전제로 합니다. [지원 범위와 운영 방법](rtm-service.md) |
| 적용 범위 밖 | 외부 고객 트래픽의 처리량·지연, 다중 노드 장애 전환, 임의의 도구 스키마, 일반 장문·다국어 대화 품질 개선은 추가 평가 대상입니다. [릴리스 검증](rtm-service.md#릴리스-검증) |

## 연구 성과

| 질문 | 측정 결과 | 근거 |
| --- | --- | --- |
| 기억이 실제 모델 예측에 연결되는가 | 66,625개 파라미터의 주소 지정 어댑터가 동결 Qwen3.5-0.8B-Base의 11번 층 뒤에서 관계를 읽습니다. 실제 JSON·CSV·SQLite에서 확인 관계 36건이 맞았고 재검사 후 확률 복원 오차는 0이었습니다. | [내부 어댑터 설계](observed-relation-design.md) · [실험 185](../research/results/rtm-autoresearch-185.json) |
| 최초 로그에 없던 조건을 찾는가 | 읽기 도구를 골라 32/36건의 조건을 발견하고 실제 검사로 관계를 확인했습니다. 고정 계측 순서 대조는 9/36건이었으며, 필요한 원시 계측이 제한되면 보류했습니다. | [실험 189](../research/results/rtm-autoresearch-189.json) |
| 같은 정보를 받은 베이스 모델보다 나은가 | GB10 FP32의 ZIP·TAR에서 네 조건 모두 베이스 Qwen 및 DoRA 텍스트 비교의 조건별 최선치보다 Brier가 0.00969~0.09742 낮았고, 요청 토큰은 38.89~42.42% 적었습니다. | [실험 173](../research/results/rtm-autoresearch-173.json) |
| 새 도구로 전이하는가 | Base64·INI·UTF-8과 HTTP API·MCP stdio·Flask에서 도구당 4개 일화, 총 24개 일화의 관계를 모두 확인했습니다. 보류 입력은 도구당 512건이며, 같은 비율을 텍스트로 준 Qwen보다 Brier가 낮았습니다. HTTP·MCP·Flask는 같은 이항 AND 규칙을 서로 다른 실행 경계에서 검증했습니다. | [라이브러리 평가 195](../research/results/rtm-autoresearch-195.json) · [통합 평가 196](../research/results/rtm-autoresearch-196.json) |
| 실제 운영 기록에서도 이득이 있는가 | 작업 중 고정 계산 단계를 계측한 뒤, 보류 CI 작업 26건에서 평균절대오차가 단순 대조 99.96초에서 RTM 50.61~50.62초로 줄었습니다. 동일 관계를 직접 계산한 오차는 50.62초였습니다. | [실험 194](../research/results/rtm-autoresearch-194.json) |
| 실행 중 정정과 복구가 가능한가 | 실제 HTTP·MCP·Flask의 근거를 서비스에서 정정해 예측을 정확히 복원했습니다. 로컬 혼합 부하에서 생존 검사 16건이 통과했고, 같은 정정 8건 중 1건만 새 리비전으로 기록됐습니다. Linux 실행에서는 강제 종료와 백업 복원 뒤에도 기억과 예측이 일치했습니다. | [제품 API 197](../research/results/rtm-autoresearch-197.json) · [혼합 부하 198](../research/results/rtm-autoresearch-198.json) · [Linux 복구](../research/results/rtm-service-release-linux-arm64-v1.json) |
| 일반 질의가 영향을 받는가 | 영어 ARC-Challenge 64개 문항의 전체 어휘 로짓과, 한국어·영어 단문 16개의 생성 토큰이 RTM 사용 전후 일치했습니다. 관련 없는 관계 기억을 강제로 삽입하는 방식은 ARC에서 개선 기준에 미달했습니다. | [ARC 실험 195](../research/results/rtm-autoresearch-195.json) · [한국어·영어 생성 198](../research/results/rtm-autoresearch-198.json) |

Brier는 이진 확률과 실제 결과의 제곱 오차 평균이며 낮을수록 좋습니다. 결과의 채택은 각 실험에서 어떤 정보를 비교군과 공유했는지, 어떤 가설 문법과 보류 조건을 사용했는지에 따라 판정합니다. [사전 등록과 판정 기준](../research-history/autoresearch-program.md)

### 채택하지 않은 결과

- 초기 학습형 Track B는 공개 M4 보류 비교의 여러 조건에서 단위 교호항과 직접 통계를 이기지 못했습니다. 실제 Git 변경 이력에서도 세 관측 결합의 예측 이득은 재현되지 않았습니다. [M4 비교](../research/results/rtm-autoresearch-125.json) · [Git 변경 이력](../research/results/rtm-autoresearch-175.json)
- 작업 시작 시점이나 짧은 초기 CI 검사를 계측한 시점의 운영 예측은 채택 기준에 미달했습니다. 고정 계산 단계 완료 후의 경로를 서비스에 적용했습니다. [시작 시점 191](../research/results/rtm-autoresearch-191.json) · [초기 계측 192](../research/results/rtm-autoresearch-192.json) · [채택 경로](autonomous-relation-memory.md#운영-시간에-사용할-관계)
- 평가한 BF16 백본에서는 작은 정정의 일부가 기대 방향으로 반영되지 않았습니다. 정정 계약을 확인한 구성에는 FP32를 적용했습니다. [BF16 전이 169](../research/results/rtm-autoresearch-169.json) · [FP32 대조 170](../research/results/rtm-autoresearch-170.json)

## 설계와 연구 기록

### 현재 설계와 배포

- [자율 관계 기억](autonomous-relation-memory.md)에서 후보 학습, 추가 계측, 개입, 정정의 전체 흐름을 확인할 수 있습니다.
- [관측 결합 설계](observed-relation-design.md)에는 모델 내부 어댑터의 수식, 데이터 흐름, 주소 지정, 정정과 캐시의 계약이 있습니다. [학습한 주소 지정 어댑터](../research/models/addressed.pt)
- [서비스 1.0 운영 문서](rtm-service.md)에는 고정 모델 리비전, 컨테이너, API, 백업과 복구 방법이 있습니다. [서비스 계약 CI](../.github/workflows/rtm-service.yml)

### 개념에서 첫 모델 실험까지

| 순서 | 문서 |
| --- | --- |
| 개념과 출처 | [개념 기준선 v0.3](concept-freeze-v0.3.md), [v0.2](concept-freeze-v0.2.md), [v0.1](concept-freeze-v0.1.md), [사고 리니지](thought-lineage.md), [원문 감사](transcript-audit-2026-11-28.md), [원문 출처 등록부](../research-history/source-manifest.md) |
| 논리와 정식화 | [논리 설계](logical-design-v0.1.md), [설계 추적성](design-traceability-v0.1.md), [정식화 노트](formalization-notes-v0.1.md), [관측·범위 계약](evidence-contract-v0.2.md), [관계 정정](relation-revision-v0.2.md), [통합 참조](integrated-memory-v0.1.md) |
| 수학과 검증 | [수학 설계 v0.2](mathematical-design-v0.2.md), [v0.1](mathematical-design-v0.1.md), [정리·반례 검증](mathematical-verification-v0.2.md), [검증 경계](verification-status-v0.2.md), [수학 설계 종료 관문](m3-exit-gate.md) |
| 검증 세부 계약 | [정보 가용성](mathematical-admission-v0.2.md), [표현력](mathematical-expressivity-v0.2.md), [불확실성](mathematical-uncertainty-v0.2.md), [역미분·최적화](mathematical-optimization-v0.2.md), [수치 정밀도](mathematical-numerical-v0.2.md), [신경 재생](mathematical-neural-replay-v0.2.md), [대조군·계산 예산](mathematical-comparators-v0.2.md) |
| 실험 설계와 식별 | [통합 설계 판정](design-integration-review-v0.1.md), [병렬 연구 트랙](parallel-research-tracks-v0.1.md), [실험 판정 기준](evaluation-plan-v0.1.md), [기능 전이 계약](functional-transfer-v0.1.md), [관계 기억 기여의 식별](memory-identification.md), [M4 평가 계약](m4-evaluation-v1.1.md) |
| 최초 GB10 기준선 | [초기 동결 설계와 구조도](pre-gb10-design-v1.0.md), [설계 검증 장부](pre-gb10-verification-v1.0.md), [GB10 장비·실험 계약](pre-gb10-experiment-v1.0.md), [당시 로드맵](research-roadmap.md) |

### 실험과 근거

- [Autoresearch 실행 결과](autoresearch-cycle-v1.md), [사전 실험 등록](../research-history/autoresearch-program.md), [병렬 실험 등록부](../research-history/parallel-experiment-register.md), [의사결정 기록](../research-history/decision-log.md), [측정 결과 파일](../research/results/)
- 후속 실험 199–200에서 기록 오류와 재전송에 대응하는 독립 실행 집계를 로컬에서 검증했다. 두 실험은 현재 서비스의 배포 검증 범위와 별도로 기록한다. [후속 연구 결과](autoresearch-cycle-v1.md#독립-실행-기록을-이용한-오류와-재전송-검증)
- 후속 실험 201–206은 실행 출처 인증, 공유 오류 탐지, 제품 API 연결을 시험했다. 기록 오류 복구와 개입 계획 후보의 채택 판정도 남겼다. [출처와 잡음 조건의 후속 연구](autoresearch-cycle-v1.md#실행-출처-검증과-잡음-조건의-개입-비교)
- 병렬 수학 탐색 [001](parallel-mathematical-pilot-v0.1.md), [002](parallel-mathematical-pilot-v0.2.md), [003](parallel-mathematical-pilot-v0.3.md), [004](parallel-mathematical-pilot-v0.4.md), [005](parallel-mathematical-pilot-v0.5.md), [006](parallel-mathematical-pilot-v0.6.md), [007](parallel-mathematical-pilot-v0.7.md), [008](parallel-mathematical-pilot-v0.8.md), [009](parallel-mathematical-pilot-v0.9.md), [010](parallel-mathematical-pilot-v0.10.md), [011](parallel-mathematical-pilot-v0.11.md), [012](m3-exit-gate.md#탐색-012의-관문-기여--단일-병합-게시), [013](parallel-mathematical-pilot-v0.13.md), [014](parallel-mathematical-pilot-v0.14.md), [015](parallel-mathematical-pilot-v0.15.md)
- [근거 등록부](evidence-register.md), [선행연구 감사](prior-art-audit-v0.1.md), [ToolMaster 비교](toolmaster-audit.md), [관계 수정 선행연구](revision-prior-art-v0.1.md), [기능 전이 선행연구](transfer-prior-art-v0.1.md), [강화학습과 선행연구](related-work-and-rl.md), [당시 선행연구 기록](../research-history/prior-art-lineage.md)
- [2026-12-11 정리 전 README의 주요 실험 목록](https://github.com/JDeun/relational-tool-memory/blob/b8a9e08aa9df54c1c68ab0bd19a7e700cf1ecdf0/README.md#현재-상태)
