# F1TENTH 자율주행 강화학습

LiDAR와 현재 속도만 관측하는 PPO로 조향과 목표 속도를 함께 학습한다. 단일 트랙 정책과 다중 트랙 정책을 같은 학습량·시드로 훈련하고, 새로운 트랙의 같은 출발 조건에서 무충돌 1랩 완주율과 성공한 주행의 랩타임을 비교한다.

## 실행

Python 3.12 또는 3.13 가상환경에서 이 폴더를 열고 실행한다. 첫 실행에는 GitHub에서 고정 버전의 F1TENTH 시뮬레이터 코어와 트랙 자료를 내려받는다.

```shell
python -m pip install -r requirements.txt
python run_ppo.py train --mode single --output runs/single
python run_ppo.py train --mode multi --output runs/multi
python run_ppo.py evaluate --output runs/single
python run_ppo.py evaluate --output runs/multi
python replay.py runs/multi/evaluation/Melbourne_0.npz
```

## 실험 기준

- 기본 관측은 전방 약 270°에서 균일하게 선택한 54개 빔(거리 상한 12 m)과 현재 속도다. 행동은 연속 조향각과 목표 속도(0~20 m/s)이며 Actor와 Critic은 각각 64유닛 은닉층 2개를 사용한다.
- 학습 4개, 검증 1개, 최종 평가 2개 트랙을 코드의 TRAIN, VALID, TEST에서 지정한다. 다중 학습은 중심선 곡률의 95백분위수로 학습 트랙을 두 그룹으로 나눈다. 두 에피소드마다 각 그룹에서 한 번씩 뽑고 그룹 안에서는 무작위로 선택한다. 이 구분은 급커브 정도의 근사치다.
- 기본 보상은 진행 거리(m) + 완주 50점 − 충돌 20점 − 경과 시간(초) × 0.1이다. 가중치는 초기 실험값이다. 예를 들어 `python run_ppo.py train --mode multi --collision 30 --time 0.05 --note "저속 정체 여부 비교" --output runs/trial02`처럼 실험마다 새 폴더를 사용한다.
- 기본 학습량은 정책당 20,480스텝이다. 검증 트랙에서 완주율, 성공 랩타임, 진행률 순으로 체크포인트를 선택한다. 실험 설정과 변경 이유는 config.json, 검증 과정은 validation.json, 선택 모델은 best.zip에 저장한다. 가중치와 모델을 확정한 후 evaluate를 실행한다.
- 평가 시 트랙별 8개 고정 출발 조건을 사용한다. evaluation 폴더에 각 회차 기록과 트랙별 완주율·충돌 수·시간 초과 수·성공 랩타임이 저장된다. 완주가 없으면 랩타임은 null이다.
- 미학습 트랙의 PNG에서 곡률로 색칠한 궤적과 마지막 위치를 확인하고, 같은 주행의 시간별 LiDAR 그림으로 충돌 전 어느 방향의 거리가 줄었는지 확인한다. NPZ에는 원래 시간·위치·자세·속도와 행동 직전의 54개 거리 및 중심선 곡률이 들어 있다.

시뮬레이터와 지도 출처는 [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym)과 [F1TENTH Racetracks](https://github.com/f1tenth/f1tenth_racetracks)이다. 두 자료의 원본 라이선스는 처음 실행할 때 .assets에 함께 저장된다.
