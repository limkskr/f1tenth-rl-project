"""
결과 시각화 스크립트

입력
- 학습 로그: runs/<run>/tb/ (TensorBoard 이벤트) 또는 validation.json -> fig1 학습 곡선
- 평가 결과: eval_results/results_raw.csv -> fig2~4

출력 (figures/)
  fig1_learning_curves.png     검증 완주율 / 학습 완주율 / 보상 / 속도 커리큘럼
  fig2_completion_by_track.png 트랙별 + 전체 완주율 (70% 기준선 표시)
  fig3_outcomes.png            결과 구성 (완주/충돌/시간초과/역주행)
  fig4_laptime.png             트랙별 평균 랩타임 (완주한 경우만)

사용 예:
    python plot_results.py --group single="runs/single_*" --group multi="runs/multi_*" --eval_csv eval_results/results_raw.csv --theme dark
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

# ---------------------------------------------------------------- 테마 / 색 / 문구
THEMES = {
    "dark": dict(
        bg="#0F1F33",
        fg="#E8EEF5",
        grid="#2A4566",
        colors={"multi": "#7DE3D0", "single": "#FF7A59", "ftg": "#9FB3C8"},
    ),
    "light": dict(
        bg="#FFFFFF",
        fg="#1B2A3A",
        grid="#D5DDE6",
        colors={"multi": "#12A594", "single": "#E0553A", "ftg": "#7B8CA0"},
    ),
}
EXTRA = ["#F2C14E", "#9B8CFF", "#5AA9E6", "#E87BB0"]
OUTCOME_COLORS = {
    "completion": "#4CC9A7",
    "crash": "#FF7A59",
    "timeout": "#F2C14E",
    "backward": "#9B8CFF",
}

LABELS = {
    "ko": dict(
        step="학습 스텝 (M)",
        val="검증 트랙 완주율",
        train="학습 에피소드 완주율",
        rew="에피소드 보상 평균",
        vmax="속도 상한 v_max (m/s)",
        comp="무충돌 1랩 완주율",
        overall="전체",
        target="1차 목표 70%",
        track="트랙",
        lap="평균 랩타임 (s)",
        dnf="완주 없음",
        outcomes="결과 구성 (전체 평균)",
        completion="완주",
        crash="충돌",
        timeout="시간 초과",
        backward="역주행",
        curves="학습 곡선",
        bytrack="미학습 트랙별 완주율",
        laptime="트랙별 평균 랩타임 (완주한 경우만)",
    ),
    "en": dict(
        step="Training steps (M)",
        val="Validation completion",
        train="Training completion",
        rew="Mean episode reward",
        vmax="Speed cap v_max (m/s)",
        comp="Collision-free lap completion",
        overall="Overall",
        target="Target 70%",
        track="Track",
        lap="Mean lap time (s)",
        dnf="no finish",
        outcomes="Outcome breakdown (mean)",
        completion="Completed",
        crash="Crash",
        timeout="Timeout",
        backward="Wrong way",
        curves="Learning curves",
        bytrack="Completion by unseen track",
        laptime="Mean lap time per track (completed laps only)",
    ),
}


def pick_korean_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for c in [
        "Malgun Gothic",
        "AppleGothic",
        "NanumGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "NanumBarunGothic",
    ]:
        if c in names:
            return c
    return None


def apply_theme(theme: str):
    t = THEMES[theme]
    plt.rcParams.update(
        {
            "figure.facecolor": t["bg"],
            "axes.facecolor": t["bg"],
            "savefig.facecolor": t["bg"],
            "axes.edgecolor": t["grid"],
            "axes.labelcolor": t["fg"],
            "text.color": t["fg"],
            "xtick.color": t["fg"],
            "ytick.color": t["fg"],
            "grid.color": t["grid"],
            "legend.facecolor": t["bg"],
            "legend.edgecolor": t["grid"],
            "axes.grid": True,
            "grid.alpha": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    )
    return t


def color_for(name: str, theme: dict, idx: int):
    return theme["colors"].get(name, EXTRA[idx % len(EXTRA)])


# ---------------------------------------------------------------- 로그 읽기 (TensorBoard + JSON 폴백)
def read_scalar(run_dir: str, tag: str):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        files = glob.glob(
            os.path.join(run_dir, "tb", "**", "events.out.tfevents.*"), recursive=True
        )
        steps, vals = [], []
        for d in sorted({os.path.dirname(f) for f in files}):
            acc = EventAccumulator(d, size_guidance={"scalars": 0})
            acc.Reload()
            if tag in acc.Tags().get("scalars", []):
                ev = acc.Scalars(tag)
                steps += [e.step for e in ev]
                vals += [e.value for e in ev]
        if steps:
            order = np.argsort(steps)
            return np.asarray(steps)[order], np.asarray(vals)[order]
    except ImportError:
        pass

    # TensorBoard 로그가 없거나 패키지가 없을 경우 validation.json에서 대체 읽기
    val_json = os.path.join(run_dir, "validation.json")
    json_key_map = {
        "val/completion": "completion_rate",
        "curriculum/v_max": "v_max",
    }
    if tag in json_key_map and os.path.isfile(val_json):
        data = json.loads(open(val_json, encoding="utf-8").read())
        steps = [row["step"] for row in data if json_key_map[tag] in row]
        vals = [row[json_key_map[tag]] for row in data if json_key_map[tag] in row]
        return np.asarray(steps), np.asarray(vals)

    return np.asarray([]), np.asarray([])


def collect(pattern: str, tag: str):
    out = []
    for d in sorted(glob.glob(pattern)):
        s, v = read_scalar(d, tag)
        if len(s) > 1:
            out.append((s, v))
    return out


def band(ax, runs, color, label, smooth):
    if not runs:
        return
    lo = max(s[0] for s, _ in runs)
    hi = min(s[-1] for s, _ in runs)
    if hi <= lo:
        lo, hi = min(s[0] for s, _ in runs), max(s[-1] for s, _ in runs)
    grid = np.linspace(lo, hi, 300)
    ys = np.array([np.interp(grid, s, v) for s, v in runs])
    if smooth > 1:
        ys = np.array(
            [pd.Series(y).rolling(smooth, min_periods=1).mean().values for y in ys]
        )
    m, sd = ys.mean(0), ys.std(0)
    ax.plot(grid / 1e6, m, color=color, lw=2, label=f"{label} (n={len(runs)})")
    if len(runs) > 1:
        ax.fill_between(grid / 1e6, m - sd, m + sd, color=color, alpha=0.2, lw=0)


# ---------------------------------------------------------------- 그림 1: 학습 곡선
def fig_learning_curves(groups, theme, L, smooth, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [
        ("val/completion", L["val"], (0, 1.02), smooth),
        ("curriculum/train_completion", L["train"], (0, 1.02), smooth * 2),
        ("rollout/ep_rew_mean", L["rew"], None, smooth * 2),
        ("curriculum/v_max", L["vmax"], None, 1),
    ]
    for ax, (tag, title, ylim, sm) in zip(axes.ravel(), panels):
        for i, (name, pattern) in enumerate(groups):
            runs = collect(pattern, tag)
            c = color_for(name, theme, i)
            if tag == "curriculum/v_max":
                for k, (s, v) in enumerate(runs):
                    ax.step(
                        s / 1e6,
                        v,
                        where="post",
                        color=c,
                        alpha=0.7,
                        lw=1.6,
                        label=name if k == 0 else None,
                    )
            else:
                band(ax, runs, c, name, sm)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(L["step"])
        if ylim:
            ax.set_ylim(*ylim)
        if tag == "val/completion":
            ax.axhline(0.7, color=theme["fg"], ls="--", lw=1, alpha=0.5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=True, fontsize=9)
    fig.suptitle(L["curves"], fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=args_dpi)
    plt.close(fig)


# ---------------------------------------------------------------- 평가 CSV 기반 그림
def grouped_bars(ax, cats, series, colors, ylabel):
    """series: {name: (means, stds)}"""
    k = len(series)
    w = 0.8 / k
    x = np.arange(len(cats))
    for j, (name, (m, s)) in enumerate(series.items()):
        ax.bar(
            x + (j - (k - 1) / 2) * w,
            m,
            w * 0.92,
            yerr=s,
            color=colors[name],
            label=name,
            capsize=3,
            error_kw=dict(ecolor=plt.rcParams["text.color"], alpha=0.7, lw=1),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    return x, w


def fig_completion(df, groups, tracks, colors, L, out):
    series = {}
    for g in groups:
        d = df[df.group == g]
        m = [d[d.track == t].completion.mean() for t in tracks]
        s = [d[d.track == t].completion.std(ddof=0) for t in tracks]
        per_run = d.groupby("run").completion.mean()
        series[g] = (
            np.nan_to_num(m + [per_run.mean()], nan=0.0),
            np.nan_to_num(s + [per_run.std(ddof=0)], nan=0.0),
        )
    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(tracks) + 3), 5))
    grouped_bars(ax, list(tracks) + [L["overall"]], series, colors, L["comp"])
    ax.axhline(0.7, color=plt.rcParams["text.color"], ls="--", lw=1, alpha=0.6)
    ax.text(ax.get_xlim()[1], 0.71, L["target"], ha="right", va="bottom", fontsize=9, alpha=0.8)
    ax.axvline(len(tracks) - 0.5, color=plt.rcParams["grid.color"], lw=1)
    ax.set_ylim(0, 1.08)
    ax.set_title(L["bytrack"], fontsize=13, weight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=args_dpi)
    plt.close(fig)


def fig_outcomes(df, groups, colors, L, out):
    keys = ["completion", "crash", "timeout", "backward"]
    fig, ax = plt.subplots(figsize=(9, 1.2 * len(groups) + 2.2))
    for yi, g in enumerate(groups):
        d = df[df.group == g]
        vals = [d.groupby("run")[k].mean().mean() for k in keys]
        left = 0.0
        for k, v in zip(keys, vals):
            ax.barh(
                yi,
                v,
                left=left,
                color=OUTCOME_COLORS[k],
                height=0.6,
                label=L[k] if yi == 0 else None,
            )
            if v > 0.05:
                ax.text(
                    left + v / 2,
                    yi,
                    f"{v * 100:.0f}%",
                    ha="center",
                    va="center",
                    color="#0F1F33",
                    fontsize=10,
                    weight="bold",
                )
            left += v
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(False)
    ax.set_title(L["outcomes"], fontsize=13, weight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=args_dpi)
    plt.close(fig)


def fig_laptime(df, groups, tracks, colors, L, out):
    series, missing = {}, {}
    for g in groups:
        d = df[df.group == g]
        m, s = [], []
        for t in tracks:
            v = d[d.track == t].lap_time.dropna()
            m.append(v.mean() if len(v) else 0.0)
            s.append(v.std(ddof=0) if len(v) else 0.0)
            missing[(g, t)] = len(v) == 0
        series[g] = (m, s)
    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(tracks) + 2), 5))
    x, w = grouped_bars(ax, list(tracks), series, colors, L["lap"])
    k = len(series)
    for j, g in enumerate(groups):
        for i, t in enumerate(tracks):
            if missing[(g, t)]:
                ax.text(
                    x[i] + (j - (k - 1) / 2) * w,
                    0.3,
                    L["dnf"],
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    alpha=0.8,
                )
    ax.set_title(L["laptime"], fontsize=13, weight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=args_dpi)
    plt.close(fig)


# ---------------------------------------------------------------- 메인
args_dpi = 200


def main():
    global args_dpi
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--group",
        action="append",
        default=[],
        help='이름=glob패턴 (학습 곡선용), 예: multi="runs/multi_s*"',
    )
    ap.add_argument("--eval_csv", default="eval_results/results_raw.csv")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--lang", choices=["ko", "en"], default="ko")
    ap.add_argument("--smooth", type=int, default=5, help="학습 곡선 이동평균 창 (점 개수)")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    args_dpi = args.dpi

    theme = apply_theme(args.theme)
    lang = args.lang
    if lang == "ko":
        font = pick_korean_font()
        if font:
            plt.rcParams["font.family"] = font
        else:
            print("[경고] 한글 폰트를 찾지 못해 영어 라벨로 전환합니다.")
            lang = "en"
    L = LABELS[lang]
    os.makedirs(args.out, exist_ok=True)

    # fig1
    if args.group:
        groups = [tuple(g.split("=", 1)) for g in args.group]
        p = os.path.join(args.out, "fig1_learning_curves.png")
        fig_learning_curves(groups, theme, L, args.smooth, p)
        print("saved:", p)
    else:
        print("[건너뜀] --group이 없어 학습 곡선(fig1)은 만들지 않습니다.")

    # fig2~4
    if os.path.exists(args.eval_csv):
        df = pd.read_csv(args.eval_csv)
        gnames = list(dict.fromkeys(df.group))
        tracks = list(dict.fromkeys(df.track))
        colors = {g: color_for(g, theme, i) for i, g in enumerate(gnames)}
        for fn, f in [
            ("fig2_completion_by_track.png", lambda p: fig_completion(df, gnames, tracks, colors, L, p)),
            ("fig3_outcomes.png", lambda p: fig_outcomes(df, gnames, colors, L, p)),
            ("fig4_laptime.png", lambda p: fig_laptime(df, gnames, tracks, colors, L, p)),
        ]:
            p = os.path.join(args.out, fn)
            f(p)
            print("saved:", p)
    else:
        print(f"[건너뜀] {args.eval_csv}가 없어 평가 그림(fig2~4)은 만들지 않습니다. evaluate.py를 먼저 실행하세요.")


if __name__ == "__main__":
    main()