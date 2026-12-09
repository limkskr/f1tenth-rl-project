{
 "cells": [
  {
   "id": "intro",
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# F1TENTH PPO 관측 이력 비교\n",
    "같은 시드와 학습량으로 단일·다중 트랙에서 관측 1개와 4개를 비교한다. 설정을 확정한 뒤 평가 셀을 실행한다."
   ]
  },
  {
   "id": "run-0",
   "cell_type": "code",
   "metadata": {},
   "source": [
    "from pathlib import Path\n",
    "import subprocess, sys\n",
    "from IPython.display import Image, display\n",
    "root = Path.cwd()\n",
    "assert (root / \"run_ppo.py\").is_file()\n",
    "def run(*args):\n",
    "    subprocess.run([sys.executable, *args], cwd=root, check=True)\n",
    "\n",
    "seed = 19\n",
    "steps = 20480\n",
    "trials = [(mode, frames, Path(f\"runs/{mode}_f{frames}_s{seed}_{steps}\"))\n",
    "          for mode in (\"single\", \"multi\") for frames in (1, 4)]"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "id": "run-1",
   "cell_type": "code",
   "metadata": {},
   "source": [
    "for mode, frames, folder in trials:\n",
    "    run(\"run_ppo.py\", \"train\", \"--mode\", mode, \"--frames\", str(frames),\n",
    "        \"--steps\", str(steps), \"--seed\", str(seed), \"--output\", str(folder))"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "id": "run-2",
   "cell_type": "code",
   "metadata": {},
   "source": [
    "import json\n",
    "for mode, frames, folder in trials:\n",
    "    run(\"run_ppo.py\", \"evaluate\", \"--output\", str(folder))\n",
    "    scores = json.loads((folder / \"evaluation/test_metrics.json\").read_text())\n",
    "    for track, m in scores.items():\n",
    "        print(mode, frames, track, m)"
   ],
   "outputs": [],
   "execution_count": null
  },
  {
   "id": "run-3",
   "cell_type": "code",
   "metadata": {},
   "source": [
    "trace = trials[-1][2] / \"evaluation/Melbourne_0.npz\"\n",
    "run(\"replay.py\", str(trace))\n",
    "display(Image(filename=str(trace.with_suffix(\".png\"))))\n",
    "display(Image(filename=str(trace.with_suffix(\".gif\"))))"
   ],
   "outputs": [],
   "execution_count": null
  }
 ],
 "nbformat": 4,
 "nbformat_minor": 5,
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 }
}
