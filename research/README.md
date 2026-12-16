# 연구 분석 실행 가이드

## 실행 전 확인

이 폴더는 기존 연구에 사용된 코드의 보존본을 정리한 것이다. 데이터 없이 모든 계산이 실행되는 독립 실행형 패키지는 아니다. 각 분석에 필요한 입력 ZIP/CSV는 저작권·데이터 이용 조건을 확인한 뒤 별도로 준비한다. `required_inputs.csv`의 파일명과 해시를 대조한다. 원래 Colab 입력의 정확한 바이트와 최초 다운로드 버전은 아직 일부 미확정이다. 데이터가 다른데 파일명만 바꾸어 실행하지 않는다.

`research/` 아래의 환경을 운영 앱과 분리한다. 기존 `requirements.txt`를 보존한 분석에는 해당 파일을 사용한다. 요구사항 파일이 없는 분석은 스크립트 import와 원래 실행 환경을 확인한다. 일부 노트북은 패키지 버전 전체가 고정되어 있지 않다. 하나의 통합 환경으로 모든 분석이 재현된다는 보장은 없다.

## 1. 원래 Colab 분석 (노트북 3개)

| 노트북 | 필요 입력 | 출력 및 범위 |
|---|---|---|
| `notebooks/v14_group_cv.ipynb` | `SSE_v12_original_valid_measurements.csv`, `SSE_v12_duplicate_composition_summary.csv` | A/B/C 및 기준선 5겹 CV, OOF·요약 CSV |
| `notebooks/v16_1_external_audit.ipynb` | `SSE_v12_original_valid_measurements.csv`; 외부 데이터 및 OBELiX test.csv 다운로드 | 외부 571건 감사, 학습 승인 아님 |
| `notebooks/v28_structure_model.ipynb` | `SSE_v12_original_valid_measurements.csv`, v14 ZIP 내 `SSE_v14_oof_predictions.csv` | 선별 171건 구조 특징 비교 |

Colab에서 노트북을 연 후 상단부터 실행한다. 입력 업로드 셀이 요구하는 원래 파일명을 유지한다. 다운로드 URL이 현재 버전을 가리킬 수 있으므로 원본 해시 및 버전을 별도로 기록한다. 노트북의 코드 셀은 기존 공개 준비본에서 그대로 보존했으며 실행 출력은 제거되어 있다.

## 2. 추가 분석 (보존 OOF 및 연구 ZIP 기반)

아래 명령은 저장소 루트에서 실행하는 예시이다. `inputs/`는 사용자가 로컬에 만드는 별도 폴더이다. 공개 저장소에 입력 ZIP이나 생성 결과를 무단 업로드하지 않는다. 필요한 원본 파일을 아래 이름으로 지정하고 경로는 실제 위치에 맞춘다. 명령은 Python 환경과 해당 입력이 갖춰진 경우에만 실행된다.

```bash
python research/benchmark/benchmark_reproduce.py --source "inputs/SSE_AI_Lab_v14_CV_results(2).zip" --out outputs/benchmark
python research/nested_cv/nested_cv.py --source "inputs/SSE_AI_Lab_v14_CV_results(2).zip" --out outputs/nested
python research/applicability_domain/analyze_ad.py "inputs/SSE_AI_Lab_v14_CV_results(2).zip"
python research/shap_analysis/shap_cv.py --source "inputs/SSE_AI_Lab_v14_CV_results(2).zip" --nested "inputs/SSE_AI_Lab_중첩검증_재현자료.zip" --out outputs/shap
python research/shap_analysis/plot_shap.py --out outputs/shap
python research/learning_curve/learning_curve.py --source "inputs/SSE_AI_Lab_v14_CV_results(2).zip" --nested "inputs/SSE_AI_Lab_중첩검증_재현자료.zip" --out outputs/learning
python research/learning_curve/plot_learning.py --out outputs/learning
python research/uncertainty/uncertainty.py --source "inputs/SSE_AI_Lab_v14_CV_results(2).zip" --nested "inputs/SSE_AI_Lab_중첩검증_재현자료.zip" --out outputs/uq
python research/uncertainty/plot_uq.py --dir outputs/uq
python research/external_evaluation/external_eval.py --source "inputs/SSE_AI_Lab_v14_CV_results(2).zip" --audit "inputs/SSE_AI_Lab_v16_data_audit_results(2).zip" --nested "inputs/SSE_AI_Lab_중첩검증_재현자료.zip" --out outputs/external
python research/external_evaluation/recalculate_external_weighting.py "inputs/SSE_AI_Lab_외부평가_재현자료.zip" --output outputs/external_weighting.csv
python research/external_evaluation/analyze_shift.py "inputs/SSE_AI_Lab_v14_CV_results(2).zip" "inputs/SSE_AI_Lab_외부평가_재현자료.zip" outputs/shift
python research/provenance/audit_provenance.py --root inputs --out outputs/provenance
python research/saved_results_audit/verify_saved_results.py inputs
```

`outputs/` 폴더는 실행 전 생성한다. AD 스크립트와 저장 결과 감사 스크립트는 원래 코드의 동작대로 스크립트 폴더에 일부 결과를 기록한다. `group_sensitivity/group_sensitivity.py`는 상위 폴더에서 `SSE_AI_Lab_v14_CV_results*.zip`을 검색하므로 로컬 작업 복사본에서 `research/`에 해당 ZIP을 둔 후 실행한다. `external_evaluation/plot_external.py`는 스크립트와 같은 폴더에 `external_predictions.csv`, `similarity_bins.csv`, `interval_summary.csv`를 요구하므로 로컬 출력 폴더에 스크립트를 복사한 뒤 실행한다. `literature_audit/recalculate_arrhenius.py`는 원문에 보고된 두 질화물의 수치를 코드에 명시하여 상온 외삽을 계산한다(현재 작업 폴더에 CSV 생성). 이 예시는 원문 추적성 연구의 일부이며 외부 시험 승인으로 해석하지 않는다.

## 3. 분석의 성격 및 결과 관리

- v14·v28은 원래 Colab 입력과 환경에 의존한다.
- 추가 모델 비교·중첩 검증·SHAP·학습 곡선·불확실성 및 외부 평가는 저장 OOF에서 복원한 조성 특징과 별도의 실행 환경을 이용한 연구이다. 원래 v14 적합을 완전히 재현한 결과로 해석하지 않는다.
- AD, 가중치 민감도, 외부 분포 분석, 저장 결과 감사 및 추적성 검사는 저장된 결과를 다시 집계하거나 대조한다.
- 데이터는 원자료 출처와 입력 파일 해시를 함께 기록한다. 새 출력은 원래 보존 ZIP을 덮어쓰지 않고 별도 보관한다.
- 외부 검증은 측정 조건 미확인 기록을 포함하는 잠정 평가이다. 원문 전수 확인 및 확정적 독립 시험은 완료되지 않았다.

## 4. 보존 범위

`code_manifest.csv`는 이 패키지에 수록된 분석 코드의 출처와 SHA-256을 기록한다. 기존 코드 바이트를 보존하고 폴더명 및 노트북 파일명만 정리했다. `required_inputs.csv`는 과거 공개 준비본의 입력 목록이며, 일부 항목은 보존용 아카이브이다. 원자료, 원본 연구 ZIP, 전체 결과, 모델 및 운영 앱 파일은 이 추가 패키지에 포함되지 않는다. 입력 자료가 확보되기 전에는 완전한 공개 재현성을 주장하지 않는다.
