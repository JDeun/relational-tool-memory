# 서로 다른 호스트에서 스키마 원장 복구

## 실행 304 · GB10 백업을 macOS에서 인수

GB10 Linux ARM64에서 고정 Qwen과 승인 범위 안 새 조합 예측을 활성화한 영속 CLI를 구동한다. 실제 OpenAPI HTTP와 MCP stdio에서 승인받은 점으로 개입하고 따로 둔 새 조합 24건의 결과를 확인한다. 공식 `backup` 명령으로 첫 백업을 뜬 뒤 OpenAPI 범위에 모순을 기록하고 두 번째 백업을 뜬다. 최신 백업의 리비전과 응답은 별도로 보관한다. 시험 인스턴스를 강제 종료하고 두 백업과 선언을 macOS ARM64의 새 디렉터리로 전송한다. 운영자의 승인 동작을 재현하는 수동 복구 시험이다.

파일 해시와 두 원장의 리비전으로 최신 백업과 옛 백업을 구분한다. 새 서비스 자격증명으로 최신 리비전의 24개 응답을 복원해야 한다. 영향받은 범위는 보류하고 다른 범위에서는 예측 분류를 보존한다. 복원된 서비스에서 낡은 리비전으로 쓴 이벤트를 거부하고, 올바른 리비전에서 모순을 철회하면 24개 확률을 복원해야 한다. 확률은 같은 판정을 내리고 두 호스트 간 차이의 최댓값이 0.00001 이하여야 한다. 최신·이전 백업 및 복원 후 원장을 독립 감사하고, 현지 파일에서 첫 예측까지 120초 이하를 기준으로 한다. 자동 노드 전환과 승인된 고객 트래픽은 별도 증거가 필요하다.

[실행 304 결과](../research/results/rtm-autoresearch-304.json)에서 GB10 주 서비스를 강제 종료하고 맥에서 최신 백업을 인수했다. 맥에 전송한 파일 검사, 원장 감사, CPU 모델 준비와 24개 첫 예측에 69.29초가 걸렸다. 두 전송에서 예측 또는 보류와 리비전이 일치했으며 두 호스트 사이 확률의 최대 차이는 약 0.00000127이었다. 이전 OpenAPI 원장의 리비전은 7, 최신 백업은 8, 복원 뒤 철회를 기록한 리비전은 9였다. MCP 리비전 7은 세 원장 모두에서 일치했다. 도구를 실제 실행해 앞선 관계를 확인한 사례는 24건이고 고객 트래픽은 0건이다.

GB10에서 `primary`로 실험을 실행하면 증거 폴더를 생성한다. 복원 호스트의 빈 전용 디렉터리로 `manifest.json`, `older.sqlite3`, `newest.sqlite3`, `witness.json`을 옮긴 뒤 `restore`를 실행한다. 두 호스트의 모델과 어댑터는 같은 체크포인트 및 가중치 버전으로 준비한다. 복원 시험은 새 로컬 자격증명을 만든다.

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime"
weights=research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_cross_host_schema_recovery.py primary \
  --directory "$source_evidence_path" --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_cross_host_schema_recovery.py restore \
  --directory "$standby_evidence_path" --checkpoint "$rtm_checkpoint" --weights "$weights"
```
