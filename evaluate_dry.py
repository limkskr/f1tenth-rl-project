"""Fresh phase 1 test. Output is always separate from recorded data."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sequential_training as st
from sequential_training import cumulative_cosine_rate

root = Path(__file__).resolve().parent
sel = st.read_json(root/'runs/dry_interim_retest_20261213/selection.json')

def evaluate(mode):
    race = st.race
    race.torch.set_num_threads(1)
    model = None
    if mode:
        block = sel["checkpoint_blocks"][str(mode)]
        path = root/f'ppo{mode}/phase_1/block_{block:02}/checkpoint.zip'
        if race.digest(path) != sel["checkpoint_sha256"][str(mode)]:
            raise ValueError("Checkpoint hash mismatch")
        model = race.race.PPO.load(path, device="cpu")
    tracks = tuple(sel['tracks'])
    return race.evaluate(model, tracks, mode, 8., "basic", phase=race.test_phase(tracks),
                         stall_penalty=60., time_cost=.5, frames=4, cases=10, observe_dynamics=True)

if __name__ == "__main__":
    dest = root/"reruns"/datetime.now().strftime("dry_%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for mode, rows in zip((0,50,100),pool.map(evaluate,(0,50,100))):
            st.race.save_results(dest/str(mode),rows)
            baseline=st.read_json(root/f'runs/dry_interim_retest_20261213/phase_1_final/basic/{mode}/episodes.json')
            matched=sum((a['track'],a['case'],a['result'])==(b['track'],b['case'],b['result'])
                        and abs(a['seconds']-b['seconds'])<1e-5 for a,b in zip(rows,baseline))
            print(f"PPO {mode}%: {matched}/40 matching times and outcomes",flush=True)
    print(dest)
