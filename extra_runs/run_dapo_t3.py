"""DAPO vs DAPO++ on T3 (ConvFinQA), seeds 100-119, both trained here with the paper's own code (cadrpo_final.ipynb).
Pre-specified analysis: two-sided paired t-test over the 20 seeds and the exact sign-flip permutation test."""
import json, pickle, sys, time, torch
torch.set_num_threads(1)
from pathlib import Path
cells = [''.join(c['source']) for c in json.load(open('cadrpo_final.ipynb'))['cells'] if c['cell_type'] == 'code']
cells = [c for c in cells if 'google.colab' not in c]
end = next(i for i, c in enumerate(cells) if c.startswith('t0 = time.time()\nTASKS'))
code = '\n\n'.join(cells[:end])
assert "for name in URLS:\n    fetch(name)" in code
code = code.replace("for name in URLS:\n    fetch(name)", "for name in ['convfinqa.zip']:\n    fetch(name)")
exec(code)
exec(next(c for c in cells if c.startswith('SETTINGS = {')).replace('for name in TASKS', "for name in ['T1','T2','T3','T4','T5','T6']"))
t3 = ConvFinQAPrograms(DATA / 'convfinqa.zip'); cfg = dict(SETTINGS['T3']); cfg.pop('mode')
out = Path('jobs')
seeds = [int(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(100, 120)
for seed in seeds:
    todo = [a for a in ['DAPO', 'DAPO++'] if not (out / f'{a}_{seed}.pkl').exists()]
    if not todo: continue
    t3.ckpt[seed] = t3.make_warm(seed)
    for a in todo:
        t0 = time.time()
        r = train_online(t3, a, seed, **cfg) if a == 'DAPO' else train_variant(t3, a, seed, **cfg)
        r.pop('policy', None)
        (out / f'{a}_{seed}.pkl').write_bytes(pickle.dumps(r))
        print(f"{a} {seed} {r['final']['score']:.4f} {time.time()-t0:.0f}s", flush=True)
print('DONE', flush=True)
