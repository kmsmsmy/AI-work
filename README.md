# SSE-AI Lab

리튬계 고체전해질의 이온전도도 예측 및 문헌 연계형 소재 탐색 플랫폼

**연구자:** 강민서 (나노신소재공학과)  
**웹 애플리케이션:** [SSE-AI Lab](https://sse-ai-lab-midterm2.streamlit.app/)  
**저장소:** [AI-work](https://github.com/kmsmsmy/AI-work)

## 연구 개요

SSE-AI Lab은 화학식 기반 이온전도도 예측, 후보 소재 비교, 가상 원소 치환, 문헌 측정값·DOI 및 결정구조 기록 조회를 제공하는 연구용 웹 도구이다. 예측값은 실험값이 아니며 합성 가능성, 구조 안정성 또는 실제 전도도를 보장하지 않는다.

관련 연구의 국문 제목은 「머신러닝 기반 리튬계 고체전해질 이온전도도 예측과 문헌 연계형 소재 탐색 플랫폼 개발」이다. 연구에서는 OBELiX의 양의 수치형 전도도 449건(362개 조성)을 사용하여 조성 및 문헌 출처 중복을 통제한 그룹 교차검증, 구조 특징 비교, 모델 적용 가능 범위, 특징 기여도, 학습 곡선 및 예측 불확실성을 분석하였다.

## 웹 애플리케이션 실행

기존 저장소 루트에 있는 `app.py`, `requirements.txt`, 모델 및 데이터 파일을 사용한다. 웹앱과 논문 분석의 실행 환경은 별도로 관리한다. 신뢰할 수 있는 출처에서 확보한 모델 파일만 역직렬화해야 한다.

```bash
git clone https://github.com/kmsmsmy/AI-work.git
cd AI-work
python -m venv .venv
```

Windows PowerShell에서 가상환경을 활성화한다.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

macOS/Linux에서는 `source .venv/bin/activate`를 사용한다. 실제 실행에 필요한 환경 정보는 루트의 기존 `requirements.txt` 및 설치·배포 안내 파일을 따른다. 본 안내는 배포된 앱의 현재 커밋이나 모든 의존성을 독립적으로 검증했다는 의미가 아니다.

## 논문 분석 코드

논문의 연구용 분석과 운영 웹앱의 예측 모델은 구분된다. `research/`에는 보존된 연구 코드와 Colab 노트북, 스크립트별 의존성 정보(확보된 경우), 입력 자료 목록 및 코드 해시가 포함된다.

- [연구 실행 가이드](research/README.md): 단계별 입력 파일, 명령 및 제한 사항
- [코드 출처와 SHA-256](research/code_manifest.csv)
- [필요 입력 파일 목록](research/required_inputs.csv)
- [데이터 출처 및 권리 안내](research/DATA_AND_RIGHTS.md)

대표 연구 결과(논문 국문 원고 및 보존 결과 기준)는 다음과 같다. MAE는 log10(S/cm) 공간에서 계산하였다.

| 검증 조건 | 기본 조성 Extra Trees (모델 A) MAE |
|---|---:|
| 조성 분리, 5겹 교차검증 | 0.8319 |
| 조성·DOI 연결 그룹 분리, 5겹 교차검증 | 1.2890 |

위 수치는 연구용 v14 모델의 저장된 OOF 예측 결과이다. 운영 웹앱의 실시간 모델 성능과 동일하다고 해석해서는 안 된다. McHaffie 자료 209건에 대한 외부 평가는 후향적·잠정적 분석이며, 측정 조건과 개별 시료 대응을 모두 확인한 독립 시험은 아니다.

## 데이터 출처

1. Therrien et al., OBELiX: a curated dataset of crystal structures and experimentally measured ionic conductivities for lithium solid-state electrolytes, Digital Discovery (2026), [doi:10.1039/D5DD00441A](https://doi.org/10.1039/D5DD00441A). [공개 데이터 저장소](https://github.com/NRC-Mila/OBELiX) (CC BY 4.0).
2. McHaffie et al., Classification of (dis)ordered structures as superionic lithium conductors with an experimental structure–conductivity database, Digital Discovery (2025), [doi:10.1039/D5DD00052A](https://doi.org/10.1039/D5DD00052A). [CaltechDATA 원자료](https://doi.org/10.22002/23mvv-6gk43).

추가 연구 코드 패키지에는 원본 데이터베이스, 행별 예측 CSV, 모델 바이너리, CIF 및 제3자 논문 파일을 포함하지 않았다. 기존 루트의 파일에 대해서는 별도의 출처·권리 검토가 필요하다. 분석에 필요한 정확한 입력 버전과 학습 파일의 동일성은 일부 미확정이며, 저장 결과 확인과 전체 독립 재학습은 구분한다.

## 코드 이용 및 인용

코드의 별도 오픈소스 라이선스, 논문 공저자, 학술지 서지정보와 영구 식별자(DOI)는 확정된 후 기록한다. 공개 저장소라는 사실만으로 제3자 데이터의 재배포 또는 모든 코드의 자유로운 이용이 허용되는 것은 아니다. 논문 인용 시 확정된 릴리스와 전체 커밋 SHA를 기록하고 원자료 출처를 함께 인용한다. 연구의 최종 논문이나 Zenodo DOI가 발급되었다고 주장하지 않는다.
