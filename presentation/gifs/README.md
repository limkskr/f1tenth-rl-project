# F1TENTH 주행 GIF

각 링크는 해당 모델의 실제 좌표 기록으로 만든 GIF다. 표에 보이는 시간은 한 경기의 총시간이며 모델 평균이 아니다. 애니메이션에는 트랙 중심선, 현재 위치, 속도, 최고 속도와 달성 시각을 표시했다. 흰 사각형은 출발 지점이다.

## 1차 · 정상 접지

1랩, 약 4배속. 완주 시간 순으로 정렬해 저장된 대표 1건씩이며 출발 위치가 다를 수 있다. 50% B77, 100% B34.

|트랙|지도 제어기|50% PPO|100% PPO|
|---|---|---|---|
|Spa|[62.24초](phase1/Spa_ppo0.gif)|[62.40초](phase1/Spa_ppo50.gif)|[95.92초](phase1/Spa_ppo100.gif)|
|Sochi|[58.48초](phase1/Sochi_ppo0.gif)|[54.96초](phase1/Sochi_ppo50.gif)|[80.08초](phase1/Sochi_ppo100.gif)|
|Silverstone|[55.12초](phase1/Silverstone_ppo0.gif)|[53.52초](phase1/Silverstone_ppo50.gif)|[79.76초](phase1/Silverstone_ppo100.gif)|
|Budapest|[48.80초](phase1/Budapest_ppo0.gif)|[47.84초](phase1/Budapest_ppo50.gif)|[72.00초](phase1/Budapest_ppo100.gif)|

## 2차 · 타이어 마모와 피트

20랩, 약 40배속. 공통 10% 출발을 재실행해 공식 기록과 대조했다. 50% B1, 100% B7. 타이어 교체 시점은 노란색으로 표시한다.

|트랙|지도 제어기|50% PPO|100% PPO|
|---|---|---|---|
|Spa|[1243.12초](phase2/Spa_ppo0.gif)|[1243.84초](phase2/Spa_ppo50.gif)|[1692.64초](phase2/Spa_ppo100.gif)|
|Sochi|[1166.64초](phase2/Sochi_ppo0.gif)|[1090.72초](phase2/Sochi_ppo50.gif)|[1428.64초](phase2/Sochi_ppo100.gif)|
|Silverstone|[1101.68초](phase2/Silverstone_ppo0.gif)|[1069.20초](phase2/Silverstone_ppo50.gif)|[1439.52초](phase2/Silverstone_ppo100.gif)|
|Budapest|[978.96초](phase2/Budapest_ppo0.gif)|[957.04초](phase2/Budapest_ppo50.gif)|[1315.52초](phase2/Budapest_ppo100.gif)|

로컬에서 이 폴더의 index.html을 열면 실험·트랙·모델별로 선택할 수 있다. 저장된 좌표에서 다시 만들려면 프로젝트 루트에서 다음 명령을 실행한다. 별도 시뮬레이션은 필요 없다.

```sh
python render_replays.py --phase 1
python render_replays.py --phase 2
```


## Phase 2 detailed pit-stop replays

The `phase2_detailed/` folder contains all 12 track/controller trajectory replays. Ordinary driving is accelerated 40?; pit approach, braking, service and restart are shown at 2?. The overlay shows current speed, lap, tire durability, pit phase and stop count. Open [`phase2_detailed/index.html`](phase2_detailed/index.html) for the gallery. These are visualizations of existing logged trajectories; no training or new evaluation was run.
