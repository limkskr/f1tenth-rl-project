# F1TENTH 자율주행 강화학습

실험 설계와 실행 방법은 이 문서에 정리하며, 공개한 검증 결과와 체크포인트는 `runs/`에서 확인할 수 있다.

현재 실험은 사전 트랙 맵이 주어진 환경에서 0%·50%·100% PPO의 일반화 성능을 비교한다. 0%는 지도 제어기가 주행하고, 50%는 매 스텝에서 지도 제어기와 PPO가 출력한 조향각과 목표 속도를 각각 평균하며, 100%는 PPO가 두 값을 직접 결정한다. 두 PPO는 트랙 PNG와 최근 4프레임의 LiDAR·속도를 관측한다. 1차 정상 접지에서는 두 PPO를 새 가중치로 시작해 정책당 524,288스텝을 우선 학습한다. 차량 속도 상한은 20 m/s다.

```shell
python sequential_training.py runs/mixed_speed_gate --train-to-speed-target --completion-blocks 16
python sequential_training.py runs/mixed_speed_gate --report-completion
python sequential_training.py runs/mixed_speed_gate --wear-study --wear-steps 524288
```

새 가중치에서 단계별로 학습하려면 `python sequential_training.py runs/dry_staged_dynamics --staged-study --observe-dynamics --completion-blocks 16 --workers 1`을 실행한다. 일반 출발에서 완주를 익힌 뒤 같은 출발 분포에서 직선 속도 보상을 소폭 높인다. 그 보상 수준으로 급커브 진입과 자세 회복을 연습하고 강건성 검증을 통과한 뒤 랩타임 단축 보상을 단계적으로 높인다. 최종 후보는 마지막 단계에서 검증 완주와 지도 제어기 대비 속도 기준을 만족한 모델로 고정한다.

초기에는 32,768스텝마다 검증한다. 각 정책이 모든 학습 트랙에서 3회 이상 완주하고 두 블록 연속 검증 40/40을 기록하면 시간 비용과 직선 주행 보상을 높인다. 이 단계부터 16,384스텝마다 검증한다. `--staged-study`에서는 두 정책에 같은 스텝을 배정하고 각 모델의 검증 결과에 따라 다음 학습에 사용할 가중치를 따로 선택한다. 무충돌 완주 횟수를 우선하고, 동률이면 공통 완주 사례의 평균 랩타임을 비교한다. 공통 완주 사례가 없으면 평균 진행률을 비교한다. 가중치가 채택되지 않은 블록에서 사용한 스텝도 전체 학습 예산에 포함한다.

학습에는 12개 트랙을 사용하고, 별도의 4개 검증 트랙에서 가중치를 선택한다. 방향 오차와 초기 속도를 바꾼 강건성 평가는 검증에서 수행한다. 새 실험의 최종 테스트는 Spa, Sochi, Silverstone, Budapest에서 기본 출발을 트랙당 10회씩 평가한다. 예비 트랙은 Sakhir, Montreal, Catalunya다. 단계별 학습의 최종 평가에 사용한 모델별 블록은 `phase_1_selection.json`에 기록한다. 최종 결과는 `phase_1_final_comparison.json`과 `phase_1_final`에 저장한다.

`--train-to-speed-target`은 정상 접지에서 두 정책이 검증 40/40을 유지하고 적어도 하나가 지도 제어기보다 공통 출발 평균 랩타임이 빨라질 때까지 검증 트랙만 사용한다. 2차는 이 조건을 충족한 1차 가중치에서 시작해 두 PPO에 같은 학습량을 적용한다. 레이스마다 타이어 내구도 100%로 시작하고 레이스 중에는 0.006 마모 계수와 내구도 50% 아래의 접지력 급락을 적용한다. 피트는 주행선 위에서 정차 후 2초가 걸린다. 0%는 60% 내구도를 기준으로 교체하고, 100%는 조향·속도·교체를 학습하며, 50%는 두 방식의 명령을 평균한다. 최종 테스트는 각 트랙에서 10랩과 20랩을 각각 10회 평가하고 `phase_2_comparison.json`에 기록한다.

검증을 통과한 두 정상 접지 정책의 급커브 주행을 보완할 때는 `--corner-refine-from`에 이전 실행을 지정한다. 두 정책 모두 기존 가중치에서 이어받고, 동일한 학습 트랙에서 일반 출발과 급커브 진입 직전 출발을 섞는다. 학습 보상은 코너에서 과도한 횡가속과 주행 방향 오차를 줄이면서 직선 진행을 보상한다. 기본 검증과 랩타임 기준을 만족한 블록을 강건성 검증으로 다시 비교해 최종 후보를 고정한다. 기존 최종 테스트 트랙은 그 뒤 재평가하며, 채택 결과는 `phase_1_acceptance.json`에 기록한다.

```shell
python sequential_training.py runs/corner_refinement --corner-refine-from runs/mixed_speed_gate --completion-blocks 4
python sequential_training.py runs/corner_refinement --report-completion
```

`--observe-dynamics`를 붙이면 기존 PNG와 LiDAR·속도 4프레임에 현재 요레이트, 직전 적용 조향각, 직전 적용 목표 속도를 추가한다. 세 값은 0~1로 정규화한다. 50%는 혼합 후 차량에 전달한 명령을 기록한다. 기존 가중치에서 이어받을 때 추가 입력의 초기 가중치는 0으로 설정한다. 평가 명령은 실험에 기록된 관측 설정을 사용한다.

## 타이어 마모·피트 실험 재개

`runs/dry_staged_dynamics_20261212_wear_pit_priority`에는 정상 접지 테스트를 재현한 50% PPO 29블록과 100% PPO 28블록, 그리고 피트 보상을 조정한 마모 학습 체크포인트가 있다. 0% 지도 제어기는 내구도 60%를 기준으로 피트를 요청한다. 50% PPO는 매 스텝 조향과 속도 및 랩 경계의 피트 점수를 지도 제어기와 평균한다. 100% PPO는 직접 판단한다. 피트 교체는 실제 정차 후 2초가 걸린다.

```shell
python -m pip install -r requirements.txt
python sequential_training.py runs/dry_staged_dynamics_20261212_wear_pit_priority --wear-study --tested-dry-checkpoints --wear-steps 524288 --wear-validation-interval 32768 --wear-prioritize-pit --workers 2
```

평가에 필요한 시뮬레이터와 지도는 처음 사용 시 고정된 원본 커밋에서 내려받는다. 재개하면 저장된 가중치와 부모 체크포인트의 해시를 확인한다. 블록당 32,768스텝마다 검증 트랙 4개에서 10랩과 20랩을 각각 트랙당 2회 평가한다. 공개된 비교 JSON으로 중간 결과를 확인할 수 있고, 재개 명령은 작업 폴더에 없는 평가 에피소드를 다시 실행한다. 정식 검증과 최종 테스트에서는 랩 수별로 트랙당 10회 평가한다.

## 초기 실험 기록

[초기 비교 노트북](runs/_archive/legacy_experiments/experiment.ipynb)은 단일·다중 트랙 각각에 대해 관측 1개와 4개를 같은 시드와 학습량으로 비교한 기록이다. 기본 설정은 총 네 번의 학습이며, 보상 가중치와 행동 범위는 네 조건에서 같다.

명령행에서 다중 트랙 두 조건만 비교할 수도 있다.

```shell
python run_ppo.py train --mode multi --frames 1 --steps 20480 --seed 19 --output runs/multi_f1
python run_ppo.py train --mode multi --frames 4 --steps 20480 --seed 19 --output runs/multi_f4
python run_ppo.py evaluate --output runs/multi_f1
python run_ppo.py evaluate --output runs/multi_f4
python replay.py runs/multi_f4/evaluation/Melbourne_0.npz
```

학습 명령의 기본값은 `--frames 4`이다. 55개 값으로 구성된 최근 관측 4개를 오래된 순서부터 연결한다. 시작 시에는 첫 관측을 반복하며 이전 에피소드의 관측은 버린다. 기존 모델은 해당 실험의 config.json에 frames 항목이 없으면 관측 1개로 평가한다. 새 학습에는 새 출력 폴더를 지정한다.

`training_exposure.json`에는 트랙별 누적 출발·제어 스텝·충돌·완주 횟수가 기록된다. 검증 때 출력되는 `validation.json`에서 체크포인트별 추이를 확인한다. 최종 평가의 `*_last2s.csv`는 마지막 2초와 겹치는 제어 구간별로 명령 직전·직후 속도, 목표 속도, 조향 명령(rad), 좌·전·우 최소 거리와 마지막 구간의 종료 사유를 담는다. 전방은 ±30°이며 양옆은 나머지 빔이다. 최소 거리는 관측과 동일하게 12 m에서 잘린다. NPZ에는 전체 명령 이력도 저장된다.

## 완주 모델의 랩타임 단축

`--resume-from`에 완주 모델의 실험 폴더를 지정하면 해당 폴더의 `best.zip`에서 추가 학습을 시작한다. 원본의 학습 트랙, 관측 프레임 수, 정체 페널티, 진행·완주·충돌 가중치를 사용한다. 기본 시간 페널티는 초당 1점과 원본 값의 두 배 중 큰 값이며 `--time`으로, 추가 학습의 목표 속도 상한은 `--speed-cap`으로 변경할 수 있다.

```shell
python run_ppo.py train --resume-from runs/ppo_fast_01 --speed-cap 8.8 --rollout-steps 2048 --eval-every 2048 --steps 4096 --output runs/ppo_fast_example
python run_ppo.py evaluate --output runs/ppo_fast_example
```

`--steps`는 추가 학습 스텝 수다. 롤아웃 크기와 검증 간격의 기본값은 각각 2,048스텝이다. `validation.json`의 첫 행은 원래 속도 상한에서 측정한 기준 기록이다. 검증 완주율이 높은 모델을 우선 저장하고, 완주율이 같으면 평균 랩타임이 짧은 모델을 선택한다. `config.json`에는 선택된 모델과 함께 평가에 사용할 속도 상한을 저장한다.

추가 학습에서도 `--collision`, `--stall-penalty`, `--timeout`으로 충돌·정체·시간 초과 페널티를 지정할 수 있다. `--time`은 주행 1초당 감점이고, `--learning-rate`로 기존 정책의 업데이트 크기를 낮출 수 있다. 평가 기록의 `peak_finish_speed_mps`는 완주한 주행에서 실제로 기록한 최고 속도다.

## 속도 상한 검증과 전체 트랙 GIF

`calibrate`는 저장된 PPO 정책의 목표 속도 상한을 바꿔 학습·검증 트랙에서 같은 출발 조건으로 비교한다. 모든 비교 트랙에서 기준 완주율 이상인 후보 중 트랙별 평균 랩타임의 상대 변화율이 가장 낮은 설정을 저장한다. 개선 후보가 없으면 원래 속도 상한을 유지한다. 테스트 트랙은 설정 선택이 끝난 뒤 평가한다.

```shell
python run_ppo.py calibrate --resume-from runs/ppo_fast_01 --speed-candidates 8.4 8.8 9.2 --output runs/ppo_speed_example
python run_ppo.py calibrate --resume-from runs/ppo_speed_example --speed-step 1 --speed-limit 20 --min-completion 0.90 --workers 5 --output runs/ppo_speed_next
python run_ppo.py evaluate --output runs/ppo_speed_example --gifs
```

`--speed-candidates`를 생략하면 원본 실험의 상한에서 1 m/s씩 최대 20 m/s까지 높인다. 비교 트랙 중 하나라도 완주율이 90% 미만이면 탐색을 중단한다. `--speed-step`, `--speed-limit`, `--min-completion`으로 기준을 변경할 수 있다. 후보별 비교는 `speed_calibration.json`에 저장한다. 전체 트랙에서 사용할 설정은 테스트 트랙의 완주율도 확인해 결정한다.

전체 트랙을 속도 상한 선택에 포함하려면 `--all-tracks`를 사용한다. 아래 명령은 트랙당 50회 중 45회 이상 완주를 요구한다. 처음 실패한 상한에서 탐색을 멈추기 전에, 마지막 통과 상한보다 0.5 m/s 높은 설정을 한 번 더 비교한다.

```shell
python run_ppo.py calibrate --resume-from runs/ppo_speed_verified --all-tracks --cases 50 --speed-step 1 --fallback-step 0.5 --min-completion 0.90 --workers 7 --output runs/ppo_speed_50cases
```

학습과 상한 탐색은 기본적으로 GIF를 생성하지 않는다. 최종 실험을 고른 뒤 `python replay.py --run <실험폴더> --workers 7`로 저장된 평가 기록에서 대표 주행과 최고속도 주행만 재현해 GIF를 생성한다. 트랙별 완주율과 랩타임은 각 출발 조건을 모두 평가해 집계한다.

`--straight-boost`는 PPO 조향 명령의 절댓값이 0.14 rad보다 작고 전방 ±10° LiDAR 최솟값이 4 m보다 클 때 목표 속도를 높인다. 전방 거리와 조향각에 따라 증가량을 연속적으로 조정하고 설정한 속도 상한을 적용한다. 기본값은 0 m/s이고, 선택한 값은 모델의 `config.json`에 저장한다. 회차별 기록에는 최고 실제 속도, 최고 목표 속도, 가속이 적용된 제어 스텝 비율을 남긴다.

GIF는 트랙별 대표 회차와 전체 완주 회차 중 실제 최고속도가 가장 높았던 회차를 저장한다. 새 NPZ는 0.01초 물리 스텝에서 측정한 최고속도 시점의 위치와 속도를 별도로 보존한다. 최고속도 프레임도 다른 프레임과 같은 속도로 재생하며 화면 위에 회차 최고속도를 소수 둘째 자리까지 표시한다. 이전 NPZ는 저장된 재생 표본의 최고속도를 표시한다.

## 일반화 비교와 충돌 분석

초기 `run_ppo.py` 지도 보정 실험의 직선 목표 속도는 `--straight-cruise`로 13~20 m/s 범위에서 설정한다. 13 m/s를 넘는 증속분은 중심선이 곧고 전방 LiDAR 여유가 크며 조향각이 작을 때 적용한다. 다음 코너의 제동 계획을 우선한다. `runs/map_straight20`은 당시 PPO 가중치와 20 m/s 설정으로 7개 트랙에서 각각 50회를 평가해 모두 60초 이내에 무충돌 완주했다.

`train --map-pace 7.6 --speed-cap 20 --frames 4 --rollout-steps 6144 --steps 12288`은 점유 지도 PNG, 해상도와 원점이 기록된 YAML, 미터 단위 중심선 CSV를 사용한다. 중심선 곡률과 벽 여유로 코너 목표속도를 계산한 뒤 다음 코너까지 감속할 수 있도록 폐곡선을 역방향으로 순회한다. 새로 학습하는 PPO에는 LiDAR 및 속도 이력과 함께 현재와 3·8·16 m 앞의 계획 속도를 입력한다. 주행 중에는 시뮬레이터의 위치·자세로 중심선을 추적하고 실제 회전 속도로 조향을 보정한다. 차량 속도 상한은 20 m/s다. 위 학습 명령은 직선 순항 목표의 기본 상한인 20 m/s를 사용한다. 최종 평가 모델 `runs/map_corner80`은 `--straight-cruise 20`과 `--map-pace 8.0`을 사용해 직선에서 조건이 맞으면 목표 속도를 최대 20 m/s까지 허용한다. PPO는 조향을 ±0.002 rad, 목표 속도를 0~2% 범위에서 보정한다. 트랙별 `within_60s`는 전체 출발 중 충돌 없이 60초 이내에 완주한 횟수다.

`--rollout-steps 4096`으로 PPO가 업데이트 전에 수집하는 경험을 4,096스텝으로 늘릴 수 있다. 검증 간격을 생략하면 매 롤아웃이 끝날 때 검증한다. `--straight-pace`를 지정하면 중심선 곡률 0.03 m⁻¹ 미만 구간의 진행 거리와 실제 속도에 비례하는 보상을 추가한다. 중심선 곡률은 이 보상 계산과 평가에 쓰이며 정책 입력은 LiDAR와 속도다.

`calibrate --adaptive-throttle`은 기본 가속 응답 기울기에 기존 검증값 8 m/s를 사용한다. 입력이 절반을 넘으면 전방 여유 및 조향각에 따라 추가 속도 범위를 열며, 전방 8 m 이상·조향 0·최대 입력에서 설정 상한까지 명령할 수 있다. 20 m/s 상한을 고정해 검증하려면 `--start-speed-cap 20 --speed-candidates 20 --all-tracks --cases 50 --min-completion 0.90`을 함께 사용한다.

직선 주행을 비교할 때는 중심선 곡률이 0.03 m⁻¹ 미만인 제어 스텝에서 측정한 실제 평균 속도(`straight_mean_mps`)를 사용한다. 중심선 곡률은 평가 지표에 사용한다. `calibrate --narrow-corridor --corridor-assist`는 가속을 판단할 때 전방 ±5°를 보고, 그 거리가 4 m를 넘으면 전방 ±35° LiDAR에서 멀리 보이는 방향을 향하도록 PPO 조향을 점진적으로 보정한다.

단일·다중 정책의 학습 트랙 효과를 비교할 때는 관측 프레임 수, 보상, 속도 상한, 시드, 학습 스텝, 롤아웃 크기와 체크포인트 선택 조건을 맞춘다. 두 정책은 미학습 트랙에서 동일한 출발 조건으로 평가한다. 테스트 트랙을 상한 선택에 포함한 실험은 전 트랙 상한 조정 결과로 해석한다.

다중 트랙의 곡률 그룹은 시작 회차 수를 균형 있게 배분한다. 주행 길이와 종료 시점에 따라 제어 스텝 수는 달라질 수 있으므로 `training_exposure.json`에서 시작 수와 스텝 수를 함께 확인한다. 새 학습의 `config.json`에는 사용한 LiDAR 빔 수와 시야각, 트랙별 곡률 95백분위수를 저장한다.

```shell
python diagnostics.py runs/ppo_speed_50cases
```

충돌 분석은 해당 모델의 미학습 트랙 평가 기록에서 트랙별 실패 한 건을 같은 조건으로 재현한다. 전체 궤적, 마지막 2초 확대 궤적과 LiDAR, CSV, 요약 JSON을 `evaluation/failure_diagnostics_*`에 저장한다. `--case-limit`로 트랙당 재현 건수를 늘릴 수 있다.

## 설치 및 기본 실행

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
- 평가는 기본적으로 트랙별 10개 고정 출발 조건을 사용한다. `--cases`로 횟수를 지정할 수 있다. evaluation 폴더에 각 회차 기록과 트랙별 완주율·충돌 수·시간 초과 수·성공 랩타임이 저장된다. 완주가 없으면 랩타임은 null이다.
- 미학습 트랙의 PNG에서 곡률로 색칠한 궤적과 마지막 위치를 확인하고, 같은 주행의 시간별 LiDAR 그림으로 충돌 전 어느 방향의 거리가 줄었는지 확인한다. NPZ에는 원래 시간·위치·자세·속도와 행동 직전의 54개 거리 및 중심선 곡률이 들어 있다.

시뮬레이터와 지도 출처는 [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym)과 [F1TENTH Racetracks](https://github.com/f1tenth/f1tenth_racetracks)이다. 두 자료의 원본 라이선스는 처음 실행할 때 .assets에 함께 저장된다.
