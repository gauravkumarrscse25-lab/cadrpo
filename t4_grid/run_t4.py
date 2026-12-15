"""T4 3x2 grid (sampling x difficulty bonus) with the final notebook's code, all cells in one environment."""
import json, pickle, time
from pathlib import Path
cells = [''.join(c['source']) for c in json.load(open('cadrpo_final.ipynb'))['cells'] if c['cell_type'] == 'code']
cells = [c for c in cells if 'google.colab' not in c]
end = next(i for i, c in enumerate(cells) if c.startswith('t0 = time.time()\nTASKS'))
exec('\n\n'.join(cells[:end]))
exec(next(c for c in cells if c.startswith('SETTINGS = {')).replace('for name in TASKS', "for name in ['T1','T2','T3','T4','T5','T6']"))
ABLATIONS['type-balanced + bonus'] = dict(curriculum='uniform')
ABLATIONS['natural, no bonus'] = dict(curriculum=False, lambda_d=0.0)
GRID = ['', 'no difficulty bonus', 'type-balanced + bonus', 'type-balanced', 'no curriculum', 'natural, no bonus']
out = Path('jobs'); out.mkdir(exist_ok=True)
t4 = ScreeningAgent(DATA / 'djia_2006_2017.csv'); cfg = dict(SETTINGS['T4']); cfg.pop('mode')
for seed in range(100, 108):
    todo = [v for v in GRID if not (out / f"{v or 'full'}_{seed}.pkl").exists()]
    if not todo: continue
    t4.ckpt[seed] = t4.make_warm(seed)
    for v in todo:
        t0 = time.time(); r = train_cadrpo(t4, seed, variant=v, **cfg); r.pop('policy', None)
        (out / f"{v or 'full'}_{seed}.pkl").write_bytes(pickle.dumps(r))
        print(f"{v or 'full'} {seed} {r['final']['score']:.4f} {time.time()-t0:.0f}s", flush=True)
print('DONE', flush=True)
