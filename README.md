# F1TENTH · 사전 맵과 PPO를 이용한 주행 비교

**어디서 시간이 줄었나?** 지도 제어기와 PPO 명령을 절반씩 섞었을 때 직선에서는 시간이 더 걸렸지만, 일반 커브와 급커브에서 그보다 많이 단축했다. 100% PPO는 두 실험 모두 완주했으나 직선에서 가장 느렸다.

[발표 슬라이드 PDF](presentation/F1TENTH.pdf) · [PowerPoint](presentation/F1TENTH.pptx) · [발표 노트](presentation/NOTES.md) · [차트와 CSV](presentation/)

## 바로 보기

`final` 브랜치의 **Code → Download ZIP**으로 받은 뒤 전체 압축을 푼다. Windows에서 `OPEN_RESULTS.cmd`를 두 번 클릭하거나 [presentation/index.html](presentation/index.html)을 브라우저로 열면 설치 없이 저장된 결과를 볼 수 있다. PPTX는 화면 배치를 고정한 이미지 슬라이드다. 원본 CSV와 그래프 생성 코드를 함께 제공한다.

```sh
git clone --branch final --single-branch https://github.com/limkskr/f1tenth-rl-project.git
cd f1tenth-rl-project
```

## 평가 결과

|조건|지도 제어기|50% PPO|100% PPO|혼합 제어의 평균 단축|
|---|---:|---:|---:|---:|
|1차 정상 접지 · 모델당 40경기|56.16초|54.63초|81.67초|1.53초/랩 (2.72%)|
|2차 마모 · 모델당 20경기|56.07초|54.47초|73.72초|1.60초/랩 (2.85%)|

세 모델 모두 위 평가에서 모든 경기를 완주했다. 2차는 20랩 총시간을 20으로 나눈 값이며 피트 시간을 포함한다. 단축률은 반올림 전 평균을 사용했다.

![공통 출발 조건별 랩타임 차이](presentation/08_paired.png)

**해석 범위** 1차는 이미 평가한 트랙의 재시험이다. 2차는 Spa 충돌을 확인한 후 세 모델 모두 첫 출발을 0%에서 10%로 바꾸고 다른 트랙에도 적용한 비교다. 전체 출발 위치는 10·20·40·60·80%다. 출발 지점 선택과 평가가 독립적이지 않으므로 미사용 트랙의 기대 완주율로 일반화하지 않는다. [실험 설정](evaluation_protocol.json)과 [전체 경기 기록](presentation/races.csv)을 참고한다.

## 시뮬레이션을 다시 실행하기

Windows에서 Python 3.11을 설치한 뒤 `RUN_TESTS.cmd`를 실행하면 가상환경 설치와 두 단계 평가를 순서대로 수행한다. 첫 설치는 인터넷이 필요하다. 직접 실행할 때는 다음 중 필요한 명령을 사용한다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_bundle.py
.\.venv\Scripts\python.exe evaluate_dry.py
.\.venv\Scripts\python.exe evaluate_official.py --workers 3
```

- 1차는 4트랙 × 10개 출발 × 3모델, 2차는 4트랙 × 5개 출발 × 3모델이다. 실행기는 저장된 가중치로 추론하고, 새 결과를 `reruns/` 아래에 저장한다. 평가 후 일치 건수를 출력한다.
- 빠른 확인은 `python evaluate_official.py --track Budapest --slot 0`으로 한다. 세 모델을 각각 20랩 실행한다. 2차 병렬 실행이 어렵다면 `--workers 1`로 줄인다.
- 재학습과 저장된 모델 재평가는 다르다. 운영체제, 수치 라이브러리, CPU에 따라 작은 차이가 생길 수 있다. 검증 환경은 Windows, Python 3.11, PyTorch 2.15.0+cpu다.
- 그래프 재생성은 가상환경에 `python -m pip install -r requirements-presentation.txt`로 설치한 뒤 `python build_presentation.py`를 실행한다. 맑은 고딕, AppleGothic, Noto Sans CJK KR, 나눔고딕 중 하나가 필요하다.

## 자료 위치

- 1차 학습은 [블록별 기록](runs/dry_png_road_geometry_20261213/completion_progress.json), [선정 시점과 결과](runs/dry_interim_retest_20261213/)에 있다. B80 시점에 50% B77과 100% B34를 골랐다. 이후 B81~95는 이 비교에서 제외했다.
- 2차는 [학습 계획](phase_2_protocol.json)의 16블록 스케줄에서 [B10까지 실행](phase_2_selection.json)했다. 50% B1과 100% B7을 선정했다. [평가 결과](phase_2_comparison.json)와 각 ppo 폴더에 검증·테스트 기록이 있다.
- 지도·시뮬레이터와 라이선스는 [.assets](.assets/)에 있다. 재평가에는 전용 실행기를 사용한다. 이전 개발 실험의 일부 선택 기능은 별도 자료를 요구할 수 있다.
