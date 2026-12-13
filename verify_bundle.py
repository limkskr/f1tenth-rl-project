from pathlib import Path
import hashlib,json,statistics,math
root=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text(encoding='utf8'))
def check():
    dry=read(root/'dry_source.json')
    stats=read(root/'phase_2_comparison.json')['final']['20']
    sel=read(root/'phase_2_selection.json')
    keys=[]
    for m in ['0','50','100']:
        folder=root/f'ppo{m}'
        if m!='0':
            block=read(root/'phase_1_selection.json')['checkpoint_blocks'][m]
            rel=Path(f'ppo{m}/phase_1/block_{block:02}/checkpoint.zip')
            for base in (root,root/'runs/dry_interim_retest_20261213',root/'runs/dry_png_road_geometry_20261213'):
                assert hashlib.sha256((base/rel).read_bytes()).hexdigest()==dry['checkpoint_sha256'][m]
            ck=folder/'phase_2'/('checkpoint_%02d.zip'%sel['checkpoint_blocks'][m])
            assert hashlib.sha256(ck.read_bytes()).hexdigest()==sel['checkpoint_sha256'][m]
        rows=[e for f in sorted((folder/'phase_2/final').rglob('episodes.json')) for e in read(f)]
        keys.append([(e['track'],e['case'],e['start_index'],e['yaw_rad'],e['seed'],e['initial_speed_mps']) for e in rows])
        y=[e for e in rows if e['result']=='finish']
        assert len(rows)==20 and len(y)==stats[m]['finishes']
        assert sum(len(e['pit_stops']) for e in rows)==stats[m]['pit_stops']
        assert math.isclose(statistics.mean(e['seconds']/20 for e in y),stats[m]['mean_lap_s_per_finished_race'])
    assert keys[0]==keys[1]==keys[2] and len(set(keys[0]))==20
    print('OK: checkpoints, matching starts, 60 race records and summary')
if __name__=='__main__':check()
