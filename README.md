# Relational Tool Memory (RTM)

RTM은 도구 호출의 관측에서 결과를 설명할 관계를 찾아내는 LLM 어댑터입니다. 실제 도구 검사로 경쟁 가설을 가려내고, 확인된 관계는 동결 Qwen의 내부 예측에 씁니다. 새 관측이나 정정이 들어오면 기억을 다시 계산합니다. [현재 아키텍처와 구조도](docs/autonomous-relation-memory.md#구조)

## 현재 상태

**RTM 서비스 1.0의 릴리스 검증을 마쳤습니다.** 계측할 수 있는 이진 도구 조건에서 관계 확인, Qwen 내부 판독과 예측 정정을 검증했습니다. 서비스는 단일 신뢰 경계의 CPU 노드에서 실행합니다. 원래 구상의 학습 가능한 내부 기억 쓰기·갱신과 새로운 도구로의 기능 전이에는 별도 연구가 남아 있습니다. [완료 판정](docs/README.md#완료-판정) · [원래 구상과 현재 검증 범위](docs/README.md#원래-구상과-현재-검증-범위)

| 성과 | 확인한 결과 |
| --- | --- |
| 도구 관계의 발견과 정정 | 최초 원장에 없던 조건을 32/36건에서 계측했습니다. 새 라이브러리·HTTP·MCP·Flask 평가에서는 24개 일화의 관계를 모두 확인했습니다. [발견 실험](research/results/rtm-autoresearch-189.json) · [도구 전이 결과](docs/README.md#연구-성과) |
| 베이스 모델과의 비교 | 독립 ZIP·TAR 평가에서 같은 정보를 준 Qwen 및 DoRA 텍스트 비교 중 가장 좋은 방식보다 Brier가 0.00969~0.09742 낮았고, 입력 토큰은 38.89~42.42% 적었습니다. [동일 정보 비교](research/results/rtm-autoresearch-173.json) |
| 실제 운영 기록과 배포 | 작업 도중 고정된 계산 단계를 계측한 뒤, 보류 CI 작업 26건의 평균절대오차가 단순 대조 99.96초에서 50.61~50.62초로 줄었습니다. 같은 관계를 직접 계산한 오차는 50.62초였습니다. Mac과 Linux ARM64에서 어댑터를 로드해 재시작·백업 복구를 확인했습니다. [운영 예측](research/results/rtm-autoresearch-194.json) · [서비스 검증](docs/rtm-service.md#릴리스-검증) |

## 문서 읽는 순서

| 확인할 내용 | 문서 |
| --- | --- |
| 성과, 실패와 완료 범위 | [연구 성과와 문서 목록](docs/README.md) |
| 관계 발견, 개입과 Qwen 내부 결합 | [자율 관계 기억 구조도](docs/autonomous-relation-memory.md#구조) · [관계 어댑터와 수학적 계약](docs/observed-relation-design.md) |
| API, 컨테이너와 복구 | [RTM 서비스 1.0 운영 문서](docs/rtm-service.md) |
| 최초 개념·설계·검증에서 현재까지 | [설계와 연구 기록의 읽는 순서](docs/README.md#설계와-연구-기록) |

## 로컬 검증

```sh
node research/reference/freeze-feasibility-v1.mjs
node research/reference/freeze-gold-evaluation-v1.1.mjs
node research/runtime/check-parity.mjs cpu
```

앞의 두 명령은 Node만 필요합니다. CPU 대조는 PyTorch가 설치된 Python을 사용하며 `PYTHON`으로 실행 경로를 지정할 수 있습니다. 실제 Qwen과 HTTP 서비스의 재현은 해당 환경의 설치·실행 문서를 따릅니다. [연구 검증 워크플로](.github/workflows/research-contract.yml) · [로컬 서비스와 모델 준비](docs/rtm-service.md#모델과-시작)

## 연구 기록

기준선, 후보와 채택 기준을 평가 전에 고정하고, 성공·실패와 판단 근거를 보존했습니다. [Autoresearch 전체 결과](docs/autoresearch-cycle-v1.md) · [사전 등록](research-history/autoresearch-program.md) · [실험 등록부](research-history/parallel-experiment-register.md) · [의사결정 기록](research-history/decision-log.md)
