# Relational Tool Memory (RTM)

RTM은 과거 도구 호출의 경험과 관계 패턴을 저장하고, 관측이 정정되면 관련 기억을 다시 계산하는 LLM 어댑터 연구입니다.

![RTM 구조도. 도구 기록에서 읽은 64차원 기억이 동결 Qwen의 13번 레이어 뒤 어댑터에 들어간다.](docs/figures/rtm-v1-architecture.svg)

## 현재 상태

- **설계 v1.0 동결.** 질의 독립 관계 상태를 보존하는 Track B가 주 설계이고, Track A가 동일 정보·예산의 대조군입니다. [최종 설계](docs/pre-gb10-design-v1.0.md) · [설계 동결 태그](https://github.com/JDeun/relational-tool-memory/tree/pre-gb10-design-v1.0)
- **로컬 검증 완료.** Node 참조의 수학·재생 계약과 PyTorch CPU의 예측·기억 상태·기울기 일치를 확인했습니다. [설계 검증 장부](docs/pre-gb10-verification-v1.0.md) · [CPU 대조 결과](research/results/rtm-pytorch-cpu-v1.json)
- **M4 평가 v1.1.** 결측을 오답으로 세는 v1에서는 수용률 25%와 오류율 10%를 동시에 달성할 수 없음을 계산했습니다. 첫 확인 실험에서는 완전 정답을 평가자에게만 공개합니다. [계산 근거와 평가 계약](docs/m4-evaluation-v1.1.md)
- **M4 탐색 분할의 단위 관계 한계.** 탐색에는 단위 일치 사례가 없어 해당 규칙을 따르는 예측과 무시하는 예측이 동률입니다. 최종 분할의 공개 입력에서는 2,048개 상태 중 1,356개에서 차이가 납니다. [실험 087](docs/autoresearch-cycle-v1.md#m4-탐색-분할이-구별할-수-있는-단위-관계)
- **M4의 단순 대조군.** 학습·탐색 총 8,192개 공개 파일럿 reset으로 단순 모델을 학습했습니다. 단위 교호항 하나를 더하자 별도로 제외한 단위 일치 family의 Brier가 0.0967 낮아졌습니다. [실험 088](docs/autoresearch-cycle-v1.md#m4-관측-자료에서-학습한-단순-대조군)
- **동일 비용 Track A/B 파일럿.** B는 활성 슬롯으로 평가 계산량을 낮췄고 정정된 뷰를 정확히 재현했습니다. 공개 탐색에서 Brier는 A와 단위 교호항 대조보다 높았습니다. [실험 089](docs/autoresearch-cycle-v1.md#m4-공개-관측으로-비교한-track-ab)
- **M4 PyTorch 일괄 계산.** 같은 지원 뷰를 공유하는 질의 4,088개의 NLL과 역전파를 CPU에서 실행했습니다. 별도 참조 대조에서 정수화한 확률 분포 3,072개와 역미분 좌표 228,024개가 허용치 안에서 일치했습니다. [실험 090](docs/autoresearch-cycle-v1.md#동일-지원-뷰를-공유하는-pytorch-일괄-계산)
- **공개 M4 전체 관측 학습.** 같은 비용에서 B가 A보다 공개 탐색 Brier를 0.0237 낮췄습니다. 단위 교호항 대조가 두 평가에서 B보다 낮은 Brier를 기록했습니다. [실험 091](docs/autoresearch-cycle-v1.md#공개-m4-전체-관측을-사용한-ab-학습)
- **M4 기억 절제.** 새 공개 평가에서 관계 기억이나 기억 전체를 끈 채 다시 학습한 B도 전체 B와 비슷한 Brier를 기록했습니다. 이 과제와 예산에서 관계 기억의 추가 이득이 확인되지 않았습니다. [실험 092](docs/autoresearch-cycle-v1.md#track-b-경험과-관계-기억의-절제)
- **두 숨은 상태의 조합.** 과거 관측이 현재 질의에 정보를 주는 별도 환경에서 학습된 통계 기준은 미관측 조합으로 전이했습니다. 동일 지원을 쓴 A와 B는 실패 건수 기준과 비슷했습니다. [실험 093](docs/autoresearch-cycle-v1.md#두-숨은-상태의-조합을-사용하는-관계-기억-검사)
- **학습형 채널 교호항.** 같은 합성 환경에서 작은 판독기가 사전 기준을 중앙값으로 통과했습니다. 세 초기화 중 하나는 보류 질의에서 오히려 Brier가 크게 올랐습니다. [실험 094](docs/autoresearch-cycle-v1.md#학습형-채널-교호항과-질의-인수분해)
- **보류 질의 계수 복원.** 새 합성 환경 네 개에서 공동 인수분해와 학습 뒤 계수 복원 모두 24개 평가에서 Brier가 0.5 이하였습니다. 두 방식이 이용한 질의 구조를 보류 질의에서 깼을 때는 학습 자료만으로 정답 방향을 식별할 수 없었습니다. [실험 095](docs/autoresearch-cycle-v1.md#관측-질의의-학습과-보류-계수-복원)
- **동결 Qwen에 교호항 전달.** 합성 관측의 부호 있는 교호항을 기존 어댑터에 전달하자 보류 질의의 보정된 yes/no Brier가 0.511에서 0.294로 낮아졌습니다. 관측 정정 뒤 원래 확률을 복원했습니다. [실험 096](docs/autoresearch-cycle-v1.md#동결-qwen에-채널-교호항-전달)
- **실제 압축·CSV 호출에서 판독 비교.** 어댑터가 같은 관계 값을 적은 텍스트보다 적은 토큰으로 더 낮은 Brier를 기록했습니다. 직접 판독과 비교한 사전 기준은 CSV에서 통과했고 압축에서 실패했습니다. [실험 097](docs/autoresearch-cycle-v1.md#실제-디코더-호출의-어댑터텍스트직접-판독-비교)
- **짧은 텍스트와 단일 요청 시간.** 어댑터는 짧은 텍스트 대비 27개 입력 토큰을 8개로 줄였으며 Mac CPU에서 짝지은 판독 시간의 감소율은 10.2%였습니다. 사전 속도·정확도 기준은 통과하지 못했습니다. [실험 098](docs/autoresearch-cycle-v1.md#짧은-텍스트-대조와-단일-요청-판독-시간)
- **방향을 보존하는 Track B 슬롯 판독.** 세 활성 슬롯의 역할별 합계를 읽자 보류 질의 Brier가 방향 통합 대조의 0.500에서 0.213으로 낮아졌습니다. 정정과 동일 관측 재시도 뒤 확률을 복원했고, 세 초기화 중 한 번은 크게 실패했습니다. [실험 099](docs/autoresearch-cycle-v1.md#track-b-슬롯에서-관측-역할을-보존하는-판독)
- **로컬 Gemma 대조 실험.** 실제 압축 도구의 관측 집계표를 제공했을 때 원시 기록을 제공한 경우와 예측이 같았고 입력 토큰은 28.9% 줄었습니다. [실험 038](docs/autoresearch-cycle-v1.md#로컬-gemma에-제공한-관계-기억)
- **고정 Qwen 체크포인트 CPU 검증.** 내부 어댑터 비활성 출력과 원래 출력의 일치, 어댑터 기울기 전달, 기억 정정 후 캐시 재계산을 실제 가중치로 확인했습니다. [실험 037](docs/pre-gb10-experiment-v1.0.md#고정-qwen-체크포인트의-cpu-연결-검사)
- **관계 기억 전이 대조.** 학습에 없던 조합에서 Qwen에 연결한 E+R의 Brier는 세 초기화 모두 약 0.546이었고, 정규화 쌍별 빈도표는 0.172였습니다. 이 조건에서 현재 구조의 전이 우위는 확인되지 않았습니다. [실험 044–045](docs/autoresearch-cycle-v1.md#학습된-er-기억의-새-조합-전이)
- **확률 보정의 도구 간 전이.** 워드로 확률을 보정한 Qwen XOR 어댑터는 새 CSV 물리 입력에서 AUC 0.9746–0.9995를 기록했습니다. 세 조건 중 하나에서 직접 투표 대비 Brier 허용 격차 0.02를 넘어 판정 경로에 채택하지 않았습니다. [실험 080](docs/autoresearch-cycle-v1.md#고정-확률-보정의-새-csv-입력-검증)
- **쌍 순서에 대한 대칭화.** 같은 증거의 순서만 바꿨을 때 생기는 확률 차이를 제거하자, 독립 오류 모형을 전수 계산한 세 조건 모두 사전 기준을 통과했습니다. 직접 기준의 Brier가 세 조건 모두 더 낮았습니다. [실험 081](docs/autoresearch-cycle-v1.md#쌍-순서를-평균한-고정-qwen의-전수-검사)
- **쌍별 신뢰도 정보.** 오류율이 다른 두 실행 유형을 구분하자 두 조건에서 Brier가 0.0607–0.0652 낮아졌습니다. 유형 연결이 뒤바뀌면 수용 내 오류율이 최대 27.63%까지 올랐습니다. [실험 082](docs/autoresearch-cycle-v1.md#쌍의-신뢰도-유형을-보존한-판정)
- **쌍별 신뢰도 관계의 정정.** 실제 워드·CSV 복원 영수증에서 이전 관계로 제출한 판정 32건을 차단했습니다. 새 관계로 같은 증거를 재계산해 28건을 수용했고 오판은 없었습니다. [실험 083](docs/autoresearch-cycle-v1.md#복원-영수증의-신뢰도-관계를-정정한-판정)
- **신뢰도 유형의 Qwen 연결.** 유형을 보존한 입력은 유형을 합친 입력보다 두 이질 조건에서 Brier가 낮았습니다. 직접 유형 판정과의 격차가 채택 기준을 넘어서 판정 경로에는 직접 방식을 유지했습니다. [실험 084](docs/autoresearch-cycle-v1.md#신뢰도-유형을-입력에-보존한-qwen)
- **질문 방향 전이.** 질문별 기본 편향을 보정하자 새 실패 질문은 기존 성능에 가까워졌습니다. 성공을 묻는 문형에서는 기억의 판단 방향이 뒤집히지 않아 전이 기준을 통과하지 못했습니다. [실험 085](docs/autoresearch-cycle-v1.md#질문-방향을-바꾼-qwen-전이-검사)
- **질문 방향을 전달한 기억.** 호스트가 선택한 질문 방향을 기억 벡터의 부호로 전달하자 두 이질 조건에서 최악 문형의 Brier가 0.1107–0.1395 낮아졌습니다. 기준 확률을 방향에 맞게 변환하는 대조는 여전히 더 낮은 최악 오차를 보였습니다. [실험 086](docs/autoresearch-cycle-v1.md#질문-방향을-부호로-전달한-qwen)
- **범위에 근거한 도구 판정.** 직접 빈도와 현재 입력의 서명 증명을 결합해 두 인코더에서 정정·철회 전후의 판정을 재현했습니다. 지시형 Gemma는 별도 비교에서 같은 판정과 근거 필드를 32건 모두 전달했습니다. [실험 052–053](docs/autoresearch-cycle-v1.md#지시형-모델-대조)
- **같은 설정의 확인 복원.** 공유 설정 오류가 큰 워드·CSV 실험에서 같은 설정의 확인을 사용해 수용률 95.63%, 수용 내 오류율 0.38%를 얻었습니다. 서명된 실행 기록을 대조해 다른 워커나 리비전의 확인 결과는 보류했습니다. [실험 072–073](docs/autoresearch-cycle-v1.md#같은-설정에서-정답이-알려진-입력을-함께-복원)
- **다음 장비 관문.** GB10 로그인과 CUDA 실연산, CPU 참조 일치를 확인한 뒤 LLM 없는 합성 실험을 시작합니다. [장비 점검 명령](docs/pre-gb10-experiment-v1.0.md#장비-없이-실행하는-참조-일치-검사)

## 로컬 검증

```sh
node research/reference/freeze-feasibility-v1.mjs
node research/reference/freeze-gold-evaluation-v1.1.mjs
node research/runtime/check-parity.mjs cpu
```

앞의 두 명령은 Node만 필요합니다. CPU 대조에는 PyTorch가 설치된 Python 환경이 필요하며 실행 경로는 `PYTHON`으로 지정할 수 있습니다. [GitHub 검증 워크플로](.github/workflows/research-contract.yml)

## 문서 읽는 순서

| 문서 | 확인할 내용 |
| --- | --- |
| [최종 설계와 구조도](docs/pre-gb10-design-v1.0.md) | 경험 E, 관계 상태 K, 재생과 Qwen 내부의 결합 위치 |
| [수학·구현 검증 장부](docs/pre-gb10-verification-v1.0.md) | 가정, 불변 조건, 정수 판정과 P01–P23 추적 |
| [GB10 실행 계약](docs/pre-gb10-experiment-v1.0.md) | 장비 점검, 합성 환경, 분할, 대조군과 실행 예산 |
| [M4 평가 v1.1](docs/m4-evaluation-v1.1.md) | 최종 평가의 수용률·위험 계산과 평가자 전용 라벨 |
| [관계 기억의 기여 검증](docs/memory-identification.md) | 첫 환경의 해석 범위, 정량 진단과 아키텍처 대조군 |
| [Autoresearch 실행 결과](docs/autoresearch-cycle-v1.md) | 관계식 비교, 식별 가능성 및 추가 관측의 효과 |
| [로드맵](docs/research-roadmap.md) | M0–M8의 범위와 GitHub 추적 이슈 |

## 연구 기록

- 원래 연구 질문과 발상은 [개념 기준선 v0.3](docs/concept-freeze-v0.3.md), [사고 리니지](docs/thought-lineage.md), [원문 출처](research-history/source-manifest.md)에 기록했습니다.
- 실험 방법을 실행 전에 등록하고, 성공·실패와 채택 근거를 보존합니다. [Autoresearch 사전 등록](research-history/autoresearch-program.md) · [실험 등록부](research-history/parallel-experiment-register.md) · [의사결정 기록](research-history/decision-log.md)
- 선행연구와 겹치는 범위 및 비교군 선택 근거를 기록했습니다. [통합 선행연구 비교](docs/design-integration-review-v0.1.md#근접-연구와-대조-설계)
