"""
실시간 주행 데모 화면

- 트랙 맵 + 센터라인 위에 차량 폴리곤, 전방 180° 60구간 LiDAR 빔, 주행 궤적, HUD 표시
- 학습한 PPO 모델(best.zip + best_vecnormalize.pkl) 또는 Follow-the-Gap(ftg) 정책으로 구동
- 에피소드가 끝나면 결과(완주/충돌/역주행/시간초과) 배너를 잠시 보여주고 새 출발 위치에서 재시작

사용 예:
    python demo.py --policy runs/multi_s0 --track Spielberg --v_max 8.5 --follow
    python demo.py --policy ftg --track Austin
    python demo.py --policy runs/multi_s0 --track Budapest --save demo.gif --frames 300
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import matplotlib
import numpy as np
import yaml
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon

from evaluate import load_rl_policy, make_ftg_policy
from f1_env import ASSETS, CONTROL_REPEAT, DT, F1TenthEnv, PARAMS, prepare_assets
from multitrack import MultiTrackEnv

# 다크 슬라이드 테마 컬러
BG, PANEL, TRACK = "#0F1F33", "#16304D", "#DCE4EE"
MINT, CORAL, TXT = "#7DE3D0", "#FF7A59", "#E8EEF5"


# ---------------------------------------------------------------- 트랙 그리기
def load_map(track: str):
    prepare_assets(track)
    yaml_path = ASSETS / f"{track}_map.yaml"
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    img_path = ASSETS / meta["image"]

    import matplotlib.pyplot as plt

    img = plt.imread(str(img_path))
    if img.ndim == 3:
        img = img[..., 0]
    res, (ox, oy) = float(meta["resolution"]), meta["origin"][:2]
    h, w = img.shape
    extent = [ox, ox + w * res, oy, oy + h * res]

    free = img > 0.9 if img.max() <= 1.0 else img > 230
    rgba = np.zeros((h, w, 4))
    rgba[...] = to_rgba(BG)
    rgba[free] = to_rgba(TRACK)
    return rgba, extent


def get_pose(env: MultiTrackEnv):
    raw = env._env.raw
    return (
        float(raw["poses_x"][0]),
        float(raw["poses_y"][0]),
        float(raw["poses_theta"][0]),
    )


def car_polygon(x, y, th, length=0.58, width=0.31, scale=3.0):
    L, W = length * scale / 2, width * scale / 2
    corners = np.array([[L, W], [L, -W], [-L, -W], [-L, W]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return corners @ R.T + np.array([x, y])


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="ftg 또는 run 폴더 경로 (예: runs/multi_s0)")
    ap.add_argument("--which", choices=["best", "final"], default="best")
    ap.add_argument("--track", required=True)
    ap.add_argument("--v_max", type=float, default=8.5)
    ap.add_argument("--follow", action="store_true", help="차량을 따라가는 확대 화면")
    ap.add_argument("--view", type=float, default=12.0, help="follow 모드 표시 반경(m)")
    ap.add_argument("--car_scale", type=float, default=3.0, help="차량 표시 배율")
    ap.add_argument("--speedup", type=int, default=1, help="프레임당 제어 스텝 수 (빠르게 보기)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None, help="gif 저장 경로 (지정 시 창 대신 파일로 저장)")
    ap.add_argument("--frames", type=int, default=400)
    args = ap.parse_args()

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = MultiTrackEnv([args.track], v_max=args.v_max, seed=args.seed)
    policy = (
        make_ftg_policy(args.v_max)
        if args.policy == "ftg"
        else load_rl_policy(Path(args.policy), args.which)
    )

    n = F1TenthEnv.n_beams
    front_deg = F1TenthEnv.front_deg
    lidar_max = F1TenthEnv.lidar_max
    max_steer = PARAMS["s_max"]
    beam_ang = np.deg2rad(-front_deg / 2.0 + (np.arange(n) + 0.5) * front_deg / n)

    # ----- 화면 구성 -----
    rgba, extent = load_map(args.track)
    fig, ax = plt.subplots(figsize=(9.5, 7.2), facecolor=BG)
    ax.set_facecolor(BG)
    ax.imshow(rgba, extent=extent, origin="upper", zorder=0)

    env.reset(seed=args.seed, options={"track": args.track})
    cl = env.points
    ax.plot(cl[:, 0], cl[:, 1], color="#9FB3C8", lw=0.8, ls="--", alpha=0.6, zorder=1)
    ax.set_aspect("equal")

    pad = 4.0
    ax.set_xlim(cl[:, 0].min() - pad, cl[:, 0].max() + pad)
    ax.set_ylim(cl[:, 1].min() - pad, cl[:, 1].max() + pad)
    ax.axis("off")

    rays = LineCollection([], colors=MINT, linewidths=0.9, alpha=0.75, zorder=3)
    ax.add_collection(rays)
    (trail,) = ax.plot([], [], color=CORAL, lw=1.8, alpha=0.85, zorder=2)
    car = Polygon(np.zeros((4, 2)), closed=True, fc=CORAL, ec="white", lw=1.2, zorder=5)
    ax.add_patch(car)

    hud = ax.text(
        0.015,
        0.985,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        color=TXT,
        fontsize=10.5,
        family="monospace",
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.5", fc=PANEL, ec=MINT, alpha=0.92),
    )
    banner = ax.text(
        0.5,
        0.5,
        "",
        transform=ax.transAxes,
        ha="center",
        va="center",
        color="white",
        fontsize=22,
        weight="bold",
        zorder=11,
        bbox=dict(boxstyle="round,pad=0.6", fc=PANEL, ec=MINT, alpha=0.0),
    )

    st = {
        "obs": None,
        "steps": 0,
        "pause": 0,
        "ep": 0,
        "last": {},
        "act": np.zeros(2),
        "trail": deque(maxlen=250),
        "done_count": 0,
        "total": 0,
    }

    def new_episode():
        st["obs"], _ = env.reset(options={"track": args.track})
        st["steps"], st["pause"] = 0, 0
        st["trail"].clear()
        st["ep"] += 1
        banner.set_text("")
        banner.get_bbox_patch().set_alpha(0.0)

    new_episode()

    def update(_frame):
        if st["pause"] > 0:
            st["pause"] -= 1
            if st["pause"] == 0:
                new_episode()
            return car, rays, trail, hud, banner

        for _ in range(args.speedup):
            a = policy(st["obs"])
            st["act"] = a
            obs, _, term, trunc, info = env.step(a)
            st["obs"], st["last"] = obs, info
            st["steps"] += 1
            if term or trunc:
                st["total"] += 1
                if info["finished"]:
                    st["done_count"] += 1
                    msg = f"LAP COMPLETE  {env.simulated_seconds:.2f} s"
                elif info.get("backward"):
                    msg = "WRONG WAY"
                elif info["collision"]:
                    msg = "CRASH"
                else:
                    msg = "TIME OUT"
                banner.set_text(msg)
                banner.get_bbox_patch().set_alpha(0.95)
                banner.get_bbox_patch().set_edgecolor(MINT if info["finished"] else CORAL)
                st["pause"] = 25
                break

        x, y, th = get_pose(env)
        car.set_xy(car_polygon(x, y, th, scale=args.car_scale))
        st["trail"].append((x, y))
        t = np.array(st["trail"])
        trail.set_data(t[:, 0], t[:, 1])

        d = st["obs"][:n] * lidar_max
        ends = np.stack([x + d * np.cos(th + beam_ang), y + d * np.sin(th + beam_ang)], axis=1)
        starts = np.tile([x, y], (n, 1))
        rays.set_segments(np.stack([starts, ends], axis=1))

        speed = float(st["obs"][n]) * args.v_max
        steer_deg = np.degrees(float(st["act"][0]) * max_steer)
        prog = env.progress
        length = env.length
        hud.set_text(
            f"TRACK  {args.track}\n"
            f"EP     {st['ep']}   (laps {st['done_count']}/{st['total']})\n"
            f"SPEED  {speed:5.2f} m/s  (max {args.v_max:.1f})\n"
            f"STEER  {steer_deg:+6.1f} deg\n"
            f"PROG   {max(prog, 0.0) / length * 100:5.1f} %\n"
            f"TIME   {env.simulated_seconds:6.1f} s"
        )

        if args.follow:
            ax.set_xlim(x - args.view, x + args.view)
            ax.set_ylim(y - args.view * 0.75, y + args.view * 0.75)
        return car, rays, trail, hud, banner

    step_dt = DT * CONTROL_REPEAT
    interval_ms = int(step_dt * 1000)
    if args.save:
        ani = animation.FuncAnimation(fig, update, frames=args.frames, interval=interval_ms, blit=False)
        ani.save(args.save, writer=animation.PillowWriter(fps=max(1, round(1.0 / step_dt))))
        print("saved:", args.save)
    else:
        ani = animation.FuncAnimation(
            fig, update, interval=interval_ms, blit=False, cache_frame_data=False
        )
        plt.show()
    env.close()


if __name__ == "__main__":
    main()