콘크리트 배합 정보로 28일 압축강도 예측하기

콘크리트 배합 단계에서 알 수 있는 재료 7가지(시멘트, 슬래그, 플라이애시, 물, 감수제, 굵은 골재, 잔골재)만으로 28일 압축강도를 예측하는 회귀 프로젝트입니다.  
단순 재료량만 썼을 때와 물-결합재비(`wb = Water / (Cement + Slag + Fly ash)`)를 파생변수로 추가했을 때의 성능 차이를 5-Fold 교차검증 MAE 기준으로 비교했습니다.

Colab 실행 방법 (권장)

노트북 첫 번째 셀에 원본 데이터가 포함되어 있어 구글 드라이브를 마운트하거나 데이터 파일을 따로 올릴 필요가 없습니다.

1. 이 저장소에서 `concrete.ipynb` 파일을 다운로드합니다. (또는 Colab에서 바로 GitHub 탭을 통해 이 저장소 주소를 입력해 엽니다.)
2. [Google Colab](https://colab.research.google.com/) 접속 후 **파일 > 노트 열기 > 업로드**로 `concrete.ipynb`를 엽니다.
3. 상단 메뉴에서 **런타임 > 모두 실행**을 클릭합니다. (기본 Python 3 CPU 런타임 기준)
4. 첫 셀이 실행되면 현재 작업 경로(`/content/data/slump_test.data`)에 데이터 파일이 자동 생성되고, 이후 전체 분석과 시각화가 순서대로 실행됩니다.
5. 실행이 끝나면 왼쪽 파일 탭을 새로고침해 `results/` 폴더에 생성된 결과 파일(CSV 3개, PNG 3개)을 확인할 수 있습니다.

> 기본 분석은 Colab에 기본 설치된 `numpy`, `pandas`, `matplotlib`, `scikit-learn`만 사용합니다.  

파일 구성

- `concrete.ipynb` : Colab 실행용 메인 노트북 (데이터 생성, 전처리, 모델 비교, 튜닝, 결과 시각화 포함)
- `analysis.py` : 로컬 환경 실행용 파이썬 스크립트 (`python analysis.py`로 실행, 같은 폴더에 `data/slump_test.data` 필요)
- `data/slump_test.data` : UCI 원본 데이터 (103행)
- `results/` : 코드 실행 시 생성되는 결과물
  - `cv.csv`, `tuning.csv`, `predictions.csv` : 교차검증, 하이퍼파라미터 튜닝, 최종 테스트 예측 결과
  - `water.png`, `cv.png`, `prediction.png` : 분석 및 결과 그래프

요약 결과

- 데이터 분할: UCI 설명(초기 78건 + 추후 추가 25건)을 기준으로 1~78번을 학습/검증용, 79~103번을 테스트용으로 분리했습니다. (배합 후 측정되는 `SLUMP`, `FLOW` 제외)
- 파생변수 효과: 물-결합재비(`wb`) 추가 시 강도와의 상관계수가 `-0.300`(물 단독)에서 `-0.785`로 강해졌고, GBR 기준 5-Fold CV MAE가 `2.3122`에서 `1.6487 MPa`로 감소했습니다.
- 최종 테스트(25건): 튜닝된 GBR(`max_depth=2`, `n_estimators=400`, `learning_rate=0.05`) 기준 **MAE 2.7765 MPa** (RMSE 3.2950, R² 0.8070)를 기록해, 학습 데이터 중앙값 기준선(MAE 7.0326 MPa) 대비 오차를 60.52% 줄였습니다.

데이터 및 참고 출처

- Dataset: I-Cheng Yeh (2007), [Concrete Slump Test](https://doi.org/10.24432/C5FG7D), UCI Machine Learning Repository ([원본 데이터](https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/slump/slump_test.data), CC BY 4.0)
- Reference: FHWA (2006), [Petrographic Methods of Examining Hardened Concrete, Ch. 9](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/pccp/04150/chapt9.cfm) (물-결합재비 변수 참고)
