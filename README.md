# F1TENTH 자율주행 강화학습

최종 모델은 사전 서킷 지도와 LiDAR를 함께 사용하는 **무충돌 1랩 주행 모델**이다. 지도 기반 제어 코드가 기본 조향과 목표 속도를 계산하고, 다중 트랙에서 학습한 PPO가 이를 보정한다. 차량의 성능 상한은 **20 m/s**다. 최종 평가에서는 7개 트랙에서 각각 50회씩, **350회 모두 충돌 없이 60초 이내에 완주**했다. [최종 설정](runs/map_corner80/config.json) · [저장된 주행 GIF와 평가 기록](runs/map_corner80/evaluation)

## 저장된 모델 실행

Windows PowerShell과 Python 3.11에서 확인했다. 첫 실행에는 고정 버전의 시뮬레이터와 트랙 자료를 내려받기 위해 인터넷 연결이 필요하다. 이미 `kkc` 브랜치를 받았다면 저장소 폴더에서 가상환경 생성부터 시작한다.

```powershell
git clone --branch kkc --single-branch https://github.com/limkskr/f1tenth-rl-project.git
cd f1tenth-rl-project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

아래 명령은 최종 모델과 설정을 별도 폴더에 복사하고 트랙당 1회씩 평가한다. `evaluate`가 생성하는 결과는 해당 폴더의 `evaluation`에 저장된다.

```powershell
New-Item -ItemType Directory -Force runs/team_demo | Out-Null
Copy-Item runs/map_corner80/best.zip,runs/map_corner80/config.json -Destination runs/team_demo
.\.venv\Scripts\python.exe run_ppo.py evaluate --output runs/team_demo --cases 1
```

최종 실험과 동일한 350회를 평가하고, 평가가 끝난 뒤 GIF를 만들려면 다음 명령을 차례로 실행한다.

```powershell
.\.venv\Scripts\python.exe run_ppo.py evaluate --output runs/team_demo --cases 50
.\.venv\Scripts\python.exe replay.py --run runs/team_demo
```

## 지도를 사용하는 시점과 PPO의 역할

- **트랙에 들어갈 때** 점유 지도 PNG, 좌표 원점과 해상도를 담은 YAML, 중심선 CSV를 사용한다. 중심선의 굽은 정도와 벽까지의 여유로 구간별 목표 속도를 계산하고, 코너에 맞춰 미리 감속할 수 있도록 트랙을 역방향으로 훑어 제동 계획을 만든다.
- **주행 중에는** 0.08초마다 시뮬레이터가 제공하는 현재 위치와 자세로 중심선과 속도 계획을 조회한다. 코드가 앞쪽 중심선을 따라가도록 기본 조향을 계산하고 실제 회전 속도로 보정한다. 직선에서는 전방 LiDAR 여유가 충분하고 조향각이 작을수록 더 빠른 목표 속도를 허용한다. 다음 코너를 위한 제동 계획이 우선한다.
- **PPO 입력**은 전방 270°에서 추출한 LiDAR 54개 값(최대 12 m)과 차량 속도의 최근 4프레임, 그리고 현재와 3·8·16 m 앞의 계획 속도다. PPO는 기본 조향에 최대 ±0.002 rad를 더하고 계획 속도에 0.98~1.00을 곱한다. 학습 중 보상으로 갱신되는 것은 PPO 가중치다. 평가 중에는 저장된 가중치를 고정한다.

## 학습과 최종 속도 설정

Spielberg, Monza, Budapest, Austin에서 학습했다. 곡률 기준으로 트랙을 두 그룹으로 나눠 출발 횟수를 균형 있게 배분했다. 6,144스텝마다 Catalunya에서 8회 검증하며 총 12,288스텝을 학습했고, 완주율과 평균 랩타임으로 **6,144스텝 체크포인트**를 선택했다. 보상은 진행 거리 1 m당 +1, 완주 +50, 충돌 −60, 주행 1초당 −1.5이며 정체 종료 시 −20이다.

| 설정 | PPO 학습 당시 | 최종 평가 모델 |
|---|---:|---:|
| 차량 속도 상한 (`--speed-cap`) | 20 m/s | 20 m/s |
| 직선 목표 속도 상한 (`--straight-cruise`) | 13 m/s | 20 m/s |
| 코너 속도 계획의 횡가속도 기준 (`--map-pace`) | 7.6 m/s² | 8.0 m/s² |

학습 후 같은 PPO 가중치로 직선 목표 상한과 코너 기준을 조정했다. 최종 모델을 실행할 때는 위 옵션을 다시 지정할 필요 없이 저장된 `config.json`을 사용한다. [모델 가중치](runs/map_corner80/best.zip) · [설정 검증 기록](runs/map_corner80/speed_calibration.json)

## 최종 평가 결과

각 트랙의 서로 다른 50개 출발 위치에서 정지 상태로 시작해 한 바퀴를 주행했다. 전체 평균 랩타임은 **49.66초**, 최단은 **37.76초**(Spielberg), 최장은 **57.36초**였다. 실제 최고속도는 **18.25 m/s**였다. [최고속도 회차 GIF](runs/map_corner80/evaluation/Catalunya_24.gif)

| 트랙 | PPO 학습에서의 용도 | 평균 랩타임 | 60초 이내 무충돌 완주 |
|---|---|---:|---:|
| Spielberg | 학습 | 38.31초 | 50/50 |
| Monza | 학습 | 46.57초 | 50/50 |
| Budapest | 학습 | 49.30초 | 50/50 |
| Austin | 학습 | 56.81초 | 50/50 |
| Catalunya | 체크포인트 검증 | 49.39초 | 50/50 |
| Melbourne | 가중치 학습에서 제외 | 54.81초 | 50/50 |
| Sakhir | 가중치 학습에서 제외 | 52.44초 | 50/50 |

Melbourne과 Sakhir는 PPO 가중치 학습에서 제외했으며, 지도 제어기의 예비 시험과 최종 설정 검증에는 포함했다. 따라서 두 트랙의 수치는 사전 지도가 제공되고 설정 검증에 사용한 트랙에서의 성능으로 해석한다.

트랙별 `within_60s`는 전체 출발 중 60초 이내 무충돌 완주 횟수다. 회차별 JSON에는 완주 여부와 랩타임이, 대표 주행의 NPZ에는 위치·속도·LiDAR·곡률·제어 명령이 들어 있다. PNG로 궤적과 LiDAR를, `*_last2s.csv`로 마지막 2초의 제어 기록을 확인할 수 있다. [평가 폴더](runs/map_corner80/evaluation)

초기 단일·다중 트랙 및 관측 프레임 비교 실험은 [실험 노트북](experiment.ipynb)에 있다. 시뮬레이터와 지도의 원본 라이선스는 첫 실행 시 `.assets`에 함께 저장된다. [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym) · [F1TENTH Racetracks](https://github.com/f1tenth/f1tenth_racetracks)
