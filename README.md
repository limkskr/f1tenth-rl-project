# F1TENTH 자율주행 강화학습

최신 실험 설계, 코드 변경과 검증 결과는 [실험 기록](EXPERIMENT_LOG.md)에 정리한다.

현재 연구 질문은 **사전 점유지도와 차량 위치가 주어질 때, 지도와 센서를 관측한 PPO가 학습·튜닝에 사용하지 않은 형상의 트랙에서 직접 조향과 속도를 결정해 얼마나 잘 완주하는가**이다. 모든 실험의 차량 성능 상한은 **20 m/s**다.

## 타이어 마모와 피트 비교

최신 마모 실험은 내구도 100%의 새 타이어에서 시작한다. 기본 마모율은 0.006점/m이고, 내구도가 50% 아래로 내려가면 접지력이 더 빠르게 떨어진다. 지도제어기는 랩 종료 시 내구도가 60% 이하이면 교체를 요청한다. 피트 서비스는 완전히 정지한 뒤 2초 동안 진행한다.

50% PPO는 일반 주행과 피트 동작에서 모두 지도제어기와 PPO의 조향각과 목표 속도를 절반씩 섞는다. 검증 트랙 4개에서 각각 10회 평가한 결과, 피트 동작을 PPO가 전담했을 때 대비 10랩 완주는 30/40에서 38/40으로, 20랩 완주는 22/40에서 33/40으로 늘었다. [피트 혼합 비교 결과](runs/ppo_pit_mix/validation/comparison.json) · [피트 유무 비교 결과](runs/wear_pit_ablation/pit_ablation.json)

포함된 체크포인트로 50% PPO의 검증 트랙 한 곳을 실행할 수 있다. `--keep-timing`은 혼합 비율을 비교할 때 기존 교체 시점 모델을 그대로 사용한다.

```powershell
python pit_motion_ppo.py validate runs/ppo_pit_generalization/driver50 runs/ppo_pit_coordinated/motion50 runs/ppo_pit_coordinated/strategy50/lap_strategy.json runs/pit_mix_repro --track Melbourne --laps 20 --cases 10 --coordinate --site-check swept --pit-mix 50 --keep-timing
```

## 지도 관측형 직접 제어 실험

### 12/11 연구 가이드라인 실험

`guideline_experiment.py`는 차량 위치 표시가 없는 **전체 트랙 PNG**를 종횡비를 보존한 64 × 64 이미지로 변환한다. PPO는 이 이미지와 최근 네 프레임의 LiDAR·속도를 입력받는다. 100%에서는 PPO가 두 명령을 직접 출력하고, 50%에서는 매 0.08초마다 지도 제어기와 PPO의 조향·목표 속도 후보를 각각 평균한다. 0%는 지도 제어기 단독이다. 차량 성능 상한 20 m/s와 조향 범위 ±0.4189 rad를 공통 적용한다. 이 절 이후의 기존 차량 주변 이미지 및 지도 보정 모델은 이전 실험이다.

| 구분 | 트랙 |
|---|---|
| 학습 | Monza, Shanghai, Spielberg, Hockenheim, MexicoCity, YasMarina, IMS, SaoPaulo, Sepang, Austin, MoscowRaceway, Zandvoort |
| 검증 | Melbourne, Nuerburgring, BrandsHatch, Oschersleben |
| 최종 테스트 | Spa, Montreal, Silverstone, Budapest |
| 예비 | Sakhir, Sochi, Catalunya |

Budapest는 과거 실험의 학습과 튜닝에 사용했다. 이번 실험의 새 정책은 가중치를 처음부터 학습하고, 위 최종 트랙은 이번 학습과 파라미터 선택에서 제외한다. 평가에는 트랙당 호 길이 기준 10개 출발점을 사용한다. 기본 조건은 정지 상태의 ±0.025 rad이고 별도 검증에서 방향 오차 확대와 초기 속도 0~4 m/s를 각각 적용한다. 각 정책의 출발 조건과 평가 시드는 동일하다.

```powershell
python guideline_experiment.py baseline runs/guideline_baseline_repro --pace 7 8
python guideline_experiment.py train runs/guideline_trial100 --mode 100 --pace 8 --steps 32768
python guideline_experiment.py train runs/guideline_trial50 --mode 50 --pace 8 --steps 32768
python guideline_experiment.py validate runs/guideline_trial100 runs/guideline_trial100_robust
```

두 PPO 조건은 같은 시드와 환경 스텝을 사용한다. 기본 보상은 진행 1 m당 +1점, 완주 +50점, 충돌 −30점, 경과 1초당 −0.5점, 정체 −20점이다. 제한 시간은 트랙 1 m당 2초를 제어 스텝으로 올림한 값이다. 검증 완주 수가 같은 체크포인트는 둘 다 완주한 출발 조건의 랩타임으로 비교한다.

LiDAR 거리는 12 m로 제한한다. `train --resume-from <모델폴더> --sensor-frames 4` 또는 `--sensor-frames 8`로 LiDAR와 속도 이력 길이를 비교할 수 있다. 두 실험 모두 옵티마이저를 초기화하고 PPO의 기존 정책 가중치를 유지한다. 8프레임 모델에서 추가된 과거 입력의 가중치는 0으로 시작한다. 50%와 100% 양쪽에 같은 이력 길이, 보상, 추가 학습 예산을 적용하고 0% 기준선과 동일한 트랙별 10개 출발 조건으로 비교한다.

마모 실험은 `train --wear`로 잔여 내구도를 센서 관측에 추가한다. 기본 마모율은 **주행 거리 1 m당 0.004점**이다. 여기에 속도와 코너 부담을 곱하고, 내구도 70 미만에서 접지력을 점진적으로 내린다. 초기 내구도 35와 0은 이미 마모된 타이어를 가정한 가혹 조건이다. 65% 그립 하한과 마모율은 시뮬레이션 가정이며 실차 측정으로 확정한 값은 아니다. `--wear-rate`를 기록해 수치 변경 전후를 구분한다. 기존 0.015점/m 결과는 가속 마모 예비 시험으로 보관한다.

`baseline --wear --durability 35`는 지도 제어기에 동일한 물리만 적용한다. `validate`는 마모 모델을 초기 내구도 100·35·0에서 각각 평가한다. 정상 대조군은 고정 초기 마찰계수로 평가한다. [IFMAR 1/10 규정의 타이어 사용 조건](https://www.ifmar.org/wp-content/uploads/2025/04/ifmar_wc_10_ic_track_2024V1.pdf#page=19)

새 타이어로 시작해 지도 제어기로 검증 트랙별 한 번씩 10랩 연속 주행한 진단에서는 1랩 후 내구도가 96.5~98.3, 10랩 후 62.3~80.1이었다. 모든 트랙에서 10랩을 마쳤다. 이는 마모율의 규모를 확인한 진단이며, 본 가이드라인의 1랩 무충돌 완주 평가와는 별개다.

비교할 체크포인트와 설정을 확정한 뒤 `guideline_experiment.py final <결과폴더> <50%모델폴더> <100%모델폴더> --confirm`으로 테스트한다. 모델·설정·코드 해시를 기록하며, `paired.json`에 동일 조건 공통 완주 시간차를 저장한다.

### 이전 차량 주변 이미지 실험

`--residual-mode direct`의 지도 입력은 차량 위치와 방향에 맞춰 서킷 PNG를 잘라낸 16 × 16 점유지도 이미지다. 정책은 이 픽셀과 LiDAR·속도 이력, 회전 속도를 받아 조향각과 목표 속도를 직접 출력한다. 지도 사진에 구간별 조향이나 목표 속도를 붙이는 과정은 없다. 환경은 중심선을 출발 위치 선정, 트랙 난이도 분류, 진행 보상, 완주 판정 및 지표 계산에 사용한다. 이 실험은 정확한 차량 위치와 지도 정합을 가정한다.

이전 실험의 학습 트랙은 Spielberg·Monza·Budapest·Austin, 체크포인트 선택과 튜닝은 Catalunya였다. `race_protocol.py validate <실험폴더>`는 Catalunya에서 서로 다른 출발 위치 10곳을 평가한다. 방향 오차 −8°·−4°·0°·4°·8°와 초기 속도 0·1·2·3·4 m/s는 각각 두 번씩 등장한다. `race_protocol.py compare <실험폴더>`는 같은 방식으로 기존 7개 트랙을 총 70회 평가한다. 모든 정책에 동일한 조건과 시드를 적용한다.

아래 명령은 시범 행동 없이 PPO를 처음부터 학습한다. `validation.json`에 학습 전과 이후 16,384스텝마다 같은 Catalunya 출발 조건 8개의 완주율·충돌 수·평균 진행률을 기록한다. 가장 높은 검증 완주율, 가장 짧은 완주 랩타임, 가장 높은 평균 진행률 순으로 체크포인트를 선택한다.

```powershell
.\.venv\Scripts\python.exe run_ppo.py train --residual-mode direct --speed-cap 20 --rollout-steps 2048 --steps 131072 --eval-every 16384 --cases 8 --collision 30 --time 0.5 --learning-rate 0.0003 --output runs/photo_pixels_repro
.\.venv\Scripts\python.exe race_protocol.py validate runs/photo_pixels_repro
```

## 기존 지도 제어 기준 모델

`runs/map_corner80`은 지도 기반 제어 코드가 기본 조향과 목표 속도를 계산하고 PPO가 소폭 보정하는 기존 모델이다. 아래의 실행 예시와 **350회 무충돌·60초 이내 완주**는 이 모델의 기록이다. [기준 모델 설정](runs/map_corner80/config.json) · [주행 GIF와 평가 기록](runs/map_corner80/evaluation)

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
