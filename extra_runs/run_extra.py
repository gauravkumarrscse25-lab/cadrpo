"""Additional experiments for Section VIII-E of the paper, with the paper's own code (cadrpo_final.ipynb), in one environment:
  T4: the seven baselines given CAdRPO's type-based question sampling (p(1-p) over the 14 types), plus CAdRPO.
  T1, T3: Dr. GRPO and DAPO+GRESO, plus GRPO, DAPO and CAdRPO for pairing.
  T1, T3, T4: GRPO-LEAD (built on GRPO, same loss, KL term and reference model;
      alpha=0.05, A=0.4, B=1.5, rho0=0.75, k=10; on T4 with type-based sampling).
  T1: unit-weight check 'GRPO-LEAD (unit)' (alpha=0, A=B=1), which should reproduce GRPO.
Results: extra_per_seed.csv (137 runs). The 20-seed DAPO vs DAPO++ T3 rerun is run_dapo_t3.py.
Usage: python run_extra.py <task> <comma-separated methods> <comma-separated seeds>"""
import json, pickle, sys, time, torch
torch.set_num_threads(1)
from pathlib import Path
cells = [''.join(c['source']) for c in json.load(open('cadrpo_final.ipynb'))['cells'] if c['cell_type'] == 'code']
cells = [c for c in cells if 'google.colab' not in c]
end = next(i for i, c in enumerate(cells) if c.startswith('t0 = time.time()\nTASKS'))
code = '\n\n'.join(cells[:end])
assert "for name in URLS:\n    fetch(name)" in code
code = code.replace("for name in URLS:\n    fetch(name)",
                    "for name in ['finqa_train.json', 'finqa_test.json', 'convfinqa.zip', 'djia_2006_2017.csv']:\n    fetch(name)")
exec(code)
exec(next(c for c in cells if c.startswith('SETTINGS = {')).replace('for name in TASKS', "for name in ['T1','T2','T3','T4','T5','T6']"))

# ---------- Dr. GRPO: group-mean baseline without std scaling, token sum over a constant length, no KL
_adv, _loss = advantages, rl_loss
def advantages(algo, r, group, kl=None):
    if algo == 'Dr. GRPO':
        r = r.view(-1, group)
        return (r - r.mean(1, keepdim=True)).flatten()
    return _adv(algo, r, group, kl)
def rl_loss(algo, lp, old_lp, ref_lp, mask, adv):
    if algo != 'Dr. GRPO':
        return _loss(algo, lp, old_lp, ref_lp, mask, adv)
    m = mask.float(); lp, old_lp = zero_where(lp, mask), zero_where(old_lp, mask)
    ratio = (lp - old_lp).exp(); a = adv[:, None]; c = CFG['clip']
    surr = torch.min(ratio * a, ratio.clamp(1 - c, 1 + c) * a)
    clipped = ((ratio > 1 + c) & (a > 0)) | ((ratio < 1 - c) & (a < 0))
    return -((surr * m).sum(1) / mask.shape[1]).mean(), (clipped & mask).sum().item() / max(1, mask.sum().item())
MODEL_COPIES['Dr. GRPO'] = 1
MODEL_COPIES['DAPO+GRESO'] = 1

# ---------- collect variants
_collect = collect
STATE = {}
def collect(task, policy, algo, n_prompts, group, rng):
    mode = STATE.get('mode')
    if mode == 'typed':                     # type-based curriculum sampling, plain task reward
        agent = STATE['agent']
        tries = 1 + (CFG['max_resample'] if algo == 'DAPO' else 0)
        parts, kept, drawn, zero, rewards = [], 0, 0, 0, []
        for _ in range(tries):
            keys = agent.draw(n_prompts, rng)
            ro = task.cad_play(policy, keys, group, rng)
            agent.update(keys, ro['correct'].float().view(-1, group).mean(1).numpy())
            good = informative(ro, group); drawn += n_prompts; zero += int((~good).sum())
            rewards.append(ro['reward'].mean().item())
            if algo != 'DAPO':
                return ro, dict(drawn=drawn, zero_frac=zero / drawn, reward=rewards[0])
            parts.append(take_groups(ro, good, group)); kept += int(good.sum())
            if kept >= n_prompts: break
        ro = concat_rollouts(parts)
        ro = {k: (v[:n_prompts * group] if torch.is_tensor(v) else v) for k, v in ro.items()}
        return ro, dict(drawn=drawn, zero_frac=zero / drawn, reward=float(np.mean(rewards)))
    if mode == 'greso':                     # DAPO dynamic sampling + skip prompts predicted to give no signal
        dead = STATE['dead']; nk = len(dead)
        parts, kept, drawn, zero, rewards = [], 0, 0, 0, []
        for _ in range(1 + CFG['max_resample']):
            keys = []
            while len(keys) < n_prompts:
                k = int(rng.integers(nk))
                if dead[k] > 0 and rng.random() < min(0.95, 1 - 0.5 ** dead[k]):   # skip prob grows with the zero-variance streak
                    continue
                keys.append(k)
            keys = np.array(keys)
            ro = task.cad_play(policy, keys, group, rng)
            good = informative(ro, group)
            for k, g in zip(keys, good.tolist()):
                dead[k] = 0 if g else dead[k] + 1
            drawn += n_prompts; zero += int((~good).sum()); rewards.append(ro['reward'].mean().item())
            parts.append(take_groups(ro, good, group)); kept += int(good.sum())
            if kept >= n_prompts: break
        ro = concat_rollouts(parts)
        ro = {k: (v[:n_prompts * group] if torch.is_tensor(v) else v) for k, v in ro.items()}
        if task.cache:
            ro['reward'] = ro['reward'] + overlong_penalty(ro['length'], task.max_len, task.cache)
        return ro, dict(drawn=drawn, zero_frac=zero / drawn, reward=float(np.mean(rewards)))
    return _collect(task, policy, algo, n_prompts, group, rng)

# ---------- GRPO-LEAD [Zhang and Zuo, arXiv:2504.09696], on top of GRPO (same loss, KL term and reference model):
# correct answers earn exp(-alpha z), z = the answer's length standardized among the group's correct answers;
# wrong answers earn -1; group-normalized advantages are reweighted by the group's accuracy p:
# positive ones by w(p), negative ones by w(1 - p), with w(p) = A + (B - A) / (1 + exp(k (p - rho0))).
# LEAD_PARAMS holds the values used; 'GRPO-LEAD (unit)' sets alpha = 0 and A = B = 1, which must reproduce GRPO.
LEAD_PARAMS = dict(alpha=0.05, A=0.4, B=1.5, rho0=0.75, k=10.0)
UNIT = dict(alpha=0.0, A=1.0, B=1.0, rho0=0.75, k=10.0)
def _lead_cfg(algo):
    return UNIT if algo.endswith('(unit)') else LEAD_PARAMS
def _is_lead(algo):
    return algo.startswith('GRPO-LEAD')
# GRPO-LEAD needs GRPO's frozen reference model: re-define train_online with it included
_src = next(c for c in cells if 'def train_online(' in c)
assert _src.count("if algo in ('GRPO', 'REINFORCE++') else None") >= 1
exec(_src.replace("if algo in ('GRPO', 'REINFORCE++') else None",
                  "if (algo in ('GRPO', 'REINFORCE++') or algo.startswith('GRPO-LEAD')) else None", 1))
for _m in ['GRPO-LEAD', 'GRPO-LEAD (unit)']:
    MODEL_COPIES[_m] = 2
_adv2 = advantages
def advantages(algo, r, group, kl=None):
    if not _is_lead(algo):
        return _adv2(algo, r, group, kl)
    c = _lead_cfg(algo)
    rr = r.view(-1, group)
    a = (rr - rr.mean(1, keepdim=True)) / (rr.std(1, keepdim=True, unbiased=False) + 1e-6)
    p = torch.as_tensor(STATE['lead_p'], dtype=torch.float32)[:, None]
    w = lambda q: c['A'] + (c['B'] - c['A']) / (1 + torch.exp(c['k'] * (q - c['rho0'])))
    return torch.where(a > 0, a * w(p), a * w(1 - p)).flatten()
_rl2 = rl_loss
def rl_loss(algo, lp, old_lp, ref_lp, mask, adv):
    return _rl2('GRPO' if _is_lead(algo) else algo, lp, old_lp, ref_lp, mask, adv)
_col2 = collect
def collect(task, policy, algo, n_prompts, group, rng):
    if not _is_lead(algo):
        return _col2(task, policy, algo, n_prompts, group, rng)
    cfg = _lead_cfg(algo)
    ro, info = _col2(task, policy, 'GRPO', n_prompts, group, rng)
    c = ro['correct'].float().view(-1, group); L = ro['length'].float().view(-1, group)
    r = torch.full_like(c, -1.0)
    for g in range(c.shape[0]):
        ok = c[g] > 0
        if ok.any():
            l = L[g][ok]
            z = (l - l.mean()) / (l.std(unbiased=False) + 1e-6) if ok.sum() > 1 else torch.zeros_like(l)
            r[g][ok] = torch.exp(-cfg['alpha'] * z)
    ro['reward'] = r.flatten(); STATE['lead_p'] = c.mean(1).numpy()
    return ro, info

name, methods, seeds = sys.argv[1], sys.argv[2].split(','), [int(s) for s in sys.argv[3].split(',')]
build = {'T1': lambda: FinQAOps(DATA / 'finqa_train.json', DATA / 'finqa_test.json'),
         'T3': lambda: ConvFinQAPrograms(DATA / 'convfinqa.zip'),
         'T4': lambda: ScreeningAgent(DATA / 'djia_2006_2017.csv')}
task = build[name](); cfg = dict(SETTINGS[name]); mode = cfg.pop('mode')
out = Path('jobs'); out.mkdir(exist_ok=True)
for seed in seeds:
    todo = [m for m in methods if not (out / f"{name}_{m.replace(' ', '_')}_{seed}.pkl").exists()]
    if not todo: continue
    task.ckpt[seed] = task.make_warm(seed)
    for m in todo:
        t0 = time.time(); STATE.clear()
        if m == 'CAdRPO':
            r = train_cadrpo(task, seed, **cfg)
        elif m.endswith(' (types)'):
            STATE.update(mode='typed', agent=CAdRPO(task))
            r = train_online(task, m[:-8], seed, **cfg); r['algo'] = m
        elif m == 'DAPO+GRESO':
            STATE.update(mode='greso', dead=np.zeros(task.cad_keys, dtype=int))
            r = train_online(task, 'DAPO', seed, **cfg); r['algo'] = m
        else:
            r = train_online(task, m, seed, **cfg)
        r.pop('policy', None)
        (out / f"{name}_{m.replace(' ', '_')}_{seed}.pkl").write_bytes(pickle.dumps(r))
        print(f"{name} {m} {seed} {r['final']['score']:.4f} {time.time()-t0:.0f}s", flush=True)
print('DONE', flush=True)
