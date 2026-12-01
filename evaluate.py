"""
[4/4] 평가 스크립트 (추가 학습 없음)

- 저장된 모델(best.zip + best_vecnormalize.pkl)을 지정한 트랙에서 결정적 정책으로 평가
- 모든 모델이 같은 출발 위치(센터라인 등간격)에서 달리도록 해 공정하게 비교
- 그룹(예: single vs multi)별로 시드 평균 ± 표준편차 표 생성, CSV/Markdown/HTML용 JSON 저장
- 선택: Follow-the-Gap 규칙 기반 기준선(ftg) 포함

사용 예:
    python evaluate.py --group single="runs/single_*" --group multi="runs/multi_*" --group ftg=ftg --tracks test --n_starts 8 --v_max 7.0
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import pickle
from pathlib import Path

import numpy as np

from diagnostics import save_trace
from f1_env import F1TenthEnv, PARAMS
from multitrack import TEST_TRACKS, TRAIN_TRACKS, VAL_TRACKS, MultiTrackEnv, check_split


# ---------------------------------------------------------------- 정책
def load_rl_policy(run_dir: Path, which: str):
    from stable_baselines3 import PPO

    model_file = run_dir / ("best.zip" if which == "best" else "final_model.zip")
    vn_file = run_dir / f"{which}_vecnormalize.pkl"
    model = PPO.load(model_file, device="cpu")
    with open(vn_file, "rb") as f:
        vn = pickle.load(f)

    def act(obs: np.ndarray) -> np.ndarray:
        o = vn.normalize_obs(obs[None, :])
        a, _ = model.predict(o, deterministic=True)
        return a[0]

    return act


def make_ftg_policy(v_max: float, gap_thresh_m: float = 2.0, steer_gain: float = 0.5):
    """간단한 Follow-the-Gap (튜닝 안 한 기준선). 관측의 LiDAR 60구간(전방 180°)만 사용."""
    n = F1TenthEnv.n_beams
    front_deg = F1TenthEnv.front_deg
    lidar_max = F1TenthEnv.lidar_max
    v_min = F1TenthEnv.v_min_cmd
    max_steer = PARAMS["s_max"]
    ang = np.deg2rad(-front_deg / 2.0 + (np.arange(n) + 0.5) * front_deg / n)

    def act(obs: np.ndarray) -> np.ndarray:
        d = obs[:n] * lidar_max
        free = d > gap_thresh_m
        if free.any():
            best_len, best_c, i = 0, int(np.argmax(d)), 0
            while i < n:
                if free[i]:
                    j = i
                    while j + 1 < n and free[j + 1]:
                        j += 1
                    if j - i + 1 > best_len:
                        best_len, best_c = j - i + 1, (i + j) // 2
                    i = j + 1
                else:
                    i += 1
            target = best_c
        else:
            target = int(np.argmax(d))
        steer = np.clip(ang[target] * steer_gain / max_steer, -1.0, 1.0)
        front = d[n // 2 - 5 : n // 2 + 5].min()
        speed = np.clip(front * 0.6, v_min, v_max)
        a1 = (speed - v_min) / max(1e-6, v_max - v_min) * 2.0 - 1.0
        return np.array([steer, a1], dtype=np.float32)

    return act


# ---------------------------------------------------------------- 평가 루프
def eval_policy(
    policy,
    env: MultiTrackEnv,
    tracks: list[str],
    n_starts: int,
    eval_seed: int,
    trace_dir: Path | None = None,
):
    """트랙별 결과 dict와 에피소드 상세 로그 반환. 출발 위치는 센터라인 등간격 고정."""
    out = {}
    episodes = []
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)

    for track in tracks:
        env.reset(seed=eval_seed, options={"track": track})
        n_wp = len(env.points)
        res = {"done": 0, "crash": 0, "timeout": 0, "backward": 0, "lap_times": []}

        for case in range(n_starts):
            start_idx = int(case * n_wp // n_starts)
            obs, _ = env.reset(
                seed=eval_seed + case,
                options={
                    "track": track,
                    "index": start_idx,
                    "yaw_offset": (-1) ** case * 0.025,
                },
            )
            path, scans, curves = [], [], []
            finished = False
            while not finished:
                if trace_dir is not None:
                    path.append(env.pose_row())
                    scans.append(obs[: F1TenthEnv.n_beams].copy())
                    curves.append(env.curvature[env.segment])
                obs, _, term, trunc, info = env.step(policy(obs))
                finished = term or trunc

            if info["finished"]:
                res["done"] += 1
                res["lap_times"].append(env.simulated_seconds)
                status = "finish"
            elif info["collision"]:
                res["crash"] += 1
                status = "collision"
            elif info.get("backward"):
                res["backward"] += 1
                status = "collision"
            else:
                res["timeout"] += 1
                status = "timeout"

            episodes.append(
                dict(
                    track=track,
                    case=case,
                    result=status,
                    seconds=env.simulated_seconds,
                    progress=float(env.progress / env.length),
                )
            )
            if trace_dir is not None:
                save_trace(trace_dir, track, case, status, env._env, path, scans, curves)

        out[track] = {
            "completion": res["done"] / n_starts,
            "crash": res["crash"] / n_starts,
            "timeout": res["timeout"] / n_starts,
            "backward": res["backward"] / n_starts,
            "lap_time": float(np.mean(res["lap_times"])) if res["lap_times"] else np.nan,
        }
    return out, episodes


def save_report_compatible_json(eval_dir: Path, tracks: list[str], episodes: list[dict]):
    """report.py 대시보드와 호환되는 test_episodes.json / test_metrics.json 저장."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "test_episodes.json").write_text(
        json.dumps(episodes, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics_by_track = {}
    for track in tracks:
        rows = [r for r in episodes if r["track"] == track]
        laps = [r["seconds"] for r in rows if r["result"] == "finish"]
        metrics_by_track[track] = dict(
            completion_rate=len(laps) / len(rows),
            mean_lap_s=float(np.mean(laps)) if laps else None,
            collisions=sum(r["result"] == "collision" for r in rows),
            timeouts=sum(r["result"] == "timeout" for r in rows),
            mean_progress=float(np.mean([np.clip(r["progress"], 0.0, 1.0) for r in rows])),
        )
    (eval_dir / "test_metrics.json").write_text(
        json.dumps(metrics_by_track, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------- 집계/출력
METRICS = ["completion", "crash", "timeout", "backward", "lap_time"]


def ms(x):
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return "-"
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--group",
        action="append",
        required=True,
        help='이름=glob패턴 (예: multi="runs/multi_s*"), 규칙 기반은 ftg=ftg',
    )
    ap.add_argument("--tracks", default="test")
    ap.add_argument("--n_starts", type=int, default=8)
    ap.add_argument(
        "--v_max",
        type=float,
        default=8.5,
        help="평가 시 속도 상한 (학습 최종 커리큘럼 단계와 맞출 것)",
    )
    ap.add_argument("--which", choices=["best", "final"], default="best")
    ap.add_argument("--seed", type=int, default=110)
    ap.add_argument("--out", type=Path, default=Path("eval_results"))
    ap.add_argument("--no_traces", action="store_true", help="PNG/NPZ 궤적 저장 생략")
    args = ap.parse_args()

    presets = {"test": list(TEST_TRACKS), "val": list(VAL_TRACKS), "train": list(TRAIN_TRACKS)}
    tracks = presets.get(args.tracks) or [t.strip() for t in args.tracks.split(",")]
    check_split(download=True)
    if args.tracks == "test":
        print("[주의] TEST 트랙 평가입니다. 개발이 모두 끝난 뒤 최종 1회만 실행하세요.")
    args.out.mkdir(parents=True, exist_ok=True)

    env = MultiTrackEnv(tracks, v_max=args.v_max, seed=args.seed)

    rows = []
    for g in args.group:
        name, pattern = g.split("=", 1)
        if pattern == "ftg":
            runs = [("ftg", make_ftg_policy(args.v_max), args.out / "ftg" / "evaluation")]
        else:
            model_name = "best.zip" if args.which == "best" else "final_model.zip"
            dirs = sorted(
                Path(d) for d in glob.glob(pattern) if (Path(d) / model_name).is_file()
            )
            if not dirs:
                raise FileNotFoundError(
                    f"[{name}] '{pattern}'에서 {model_name}을 찾지 못했습니다."
                )
            runs = [(d.name, load_rl_policy(d, args.which), d / "evaluation") for d in dirs]

        for run_name, policy, eval_dir in runs:
            print(f"[eval] group={name} run={run_name} tracks={tracks}")
            trace_dir = None if args.no_traces else eval_dir
            res, episodes = eval_policy(
                policy, env, tracks, args.n_starts, args.seed, trace_dir=trace_dir
            )
            save_report_compatible_json(eval_dir, tracks, episodes)
            for t, m in res.items():
                rows.append({"group": name, "run": run_name, "track": t, **m})
                print(
                    f"   {t:<14} completion={m['completion']:.2f} crash={m['crash']:.2f} "
                    f"timeout={m['timeout']:.2f} lap={m['lap_time']:.2f}"
                )
    env.close()

    # CSV 저장
    csv_path = args.out / "results_raw.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "run", "track"] + METRICS)
        w.writeheader()
        w.writerows(rows)

    # ----- 요약표 -----
    groups = list(dict.fromkeys(r["group"] for r in rows))
    lines = []

    lines.append(
        f"## 전체 요약 (트랙 평균 -> 시드 평균 ± 표준편차) | 트랙 {len(tracks)}개, 출발 {args.n_starts}개"
    )
    lines.append("")
    lines.append("| 그룹 | 시드 수 | 완주율 | 충돌률 | 시간초과율 | 역주행 | 평균 랩타임(s) |")
    lines.append("|---|---|---|---|---|---|---|")
    overall = {}
    for g in groups:
        g_runs = sorted({r["run"] for r in rows if r["group"] == g})
        per_run = {m: [] for m in METRICS}
        for rn in g_runs:
            rr = [r for r in rows if r["group"] == g and r["run"] == rn]
            for m in METRICS:
                vals = [r[m] for r in rr]
                per_run[m].append(np.nanmean(vals) if not np.all(np.isnan(vals)) else np.nan)
        overall[g] = per_run
        lines.append(f"| {g} | {len(g_runs)} | " + " | ".join(ms(per_run[m]) for m in METRICS) + " |")

    if "single" in overall and "multi" in overall:
        d = np.nanmean(overall["multi"]["completion"]) - np.nanmean(overall["single"]["completion"])
        lines += ["", f"**다중 − 단일 완주율 차이: {d * 100:+.1f}%p** (가설 기준 +20%p)"]

    lines += ["", "## 트랙별 완주율 (시드 평균 ± 표준편차)", ""]
    lines.append("| 트랙 | " + " | ".join(groups) + " |")
    lines.append("|---|" + "---|" * len(groups))
    for t in tracks:
        cells = []
        for g in groups:
            v = [r["completion"] for r in rows if r["group"] == g and r["track"] == t]
            cells.append(ms(v))
        lines.append(f"| {t} | " + " | ".join(cells) + " |")

    lines += ["", "## 트랙별 평균 랩타임 (완주한 경우만, s)", ""]
    lines.append("| 트랙 | " + " | ".join(groups) + " |")
    lines.append("|---|" + "---|" * len(groups))
    for t in tracks:
        cells = []
        for g in groups:
            v = [r["lap_time"] for r in rows if r["group"] == g and r["track"] == t]
            cells.append(ms(v))
        lines.append(f"| {t} | " + " | ".join(cells) + " |")

    md = "\n".join(lines)
    summary_path = args.out / "summary.md"
    summary_path.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"\n저장 완료: {csv_path}, {summary_path}")


if __name__ == "__main__":
    main()