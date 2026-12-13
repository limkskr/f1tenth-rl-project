"""Run fresh 20-lap evaluations without reading cached race results."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import argparse, json, os
ROOT = Path(__file__).resolve().parent
os.environ.pop('F1TENTH_SCAN_MAP_CACHE', None)
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sequential_training as st
from sequential_training import cumulative_cosine_rate

tracks = ['Spa','Sochi','Silverstone','Budapest']
def run(task):
    m, t, slots, dest = task
    select = st.read_json(ROOT/'phase_2_selection.json')
    ck = 'classical' if not m else 'checkpoint_%02d' % select['checkpoint_blocks'][str(m)]
    if m and st.race.digest(ROOT/f'ppo{m}/phase_2/{ck}.zip') != select['checkpoint_sha256'][str(m)]:
        raise ValueError('Model hash mismatch')
    rows = st.evaluate_wear(ROOT,m,ck,'final',20,t,False,cases=5,start_slots=slots,save_root=dest)
    print(m,t,[(r['case'],r['result'],round(r['seconds'],3)) for r in rows],flush=True)
    return m,rows

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--track',choices=tracks)
    a.add_argument('--slot',type=int,choices=range(5))
    a.add_argument('--workers',type=int,default=3)
    opt=a.parse_args()
    slots=[opt.slot] if opt.slot is not None else list(range(5))
    dest=ROOT/'reruns'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    jobs=[(m,t,slots,dest) for t in ([opt.track] if opt.track else tracks) for m in [0,50,100]]
    groups={m:[] for m in [0,50,100]}
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for m,rows in pool.map(run,jobs):
            groups[m].extend(rows)
    st.race.race.write_json(dest/'comparison.json',st.wear_study_comparison(groups,20))
    for m,rows in groups.items():
        base={(e["track"],e["case"]):e for p in (ROOT/f"ppo{m}/phase_2/final").rglob("episodes.json") for e in st.read_json(p)}
        matches=0
        for r in rows:
            old=base[r["track"],r["case"]]
            matches+=int(all(r[k]==old[k] for k in ("result","seed","start_index","yaw_rad","initial_speed_mps"))
                         and abs(r["seconds"]-old["seconds"])<1e-5 and len(r["pit_stops"])==len(old["pit_stops"]))
        print(f"PPO {m}%: {matches}/{len(rows)} matching starts, times, outcomes and pit counts")
    print(dest)
if __name__=='__main__':
    main()

