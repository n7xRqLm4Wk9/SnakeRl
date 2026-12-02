#!/usr/bin/env python3
"""Run a small reproducible experiment and save 1000-game evaluations."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, os, shutil, time
import numpy as np
from snakerl.config import TrainConfig, EnvConfig
from snakerl.trainer import Trainer
from snakerl.evaluation import run_greedy_episodes, format_summary, save_results

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--steps', type=int, default=3_000_000)
    p.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    p.add_argument('--num-envs', type=int, default=128)
    p.add_argument('--eval-games', type=int, default=1000)
    p.add_argument('--output-dir', default='experiments')
    p.add_argument('--set', nargs='*', default=[], help='key=value overrides, JSON values')
    args=p.parse_args()
    overrides={}
    for item in args.set:
        k,v=item.split('=',1)
        try: overrides[k]=json.loads(v)
        except json.JSONDecodeError: overrides[k]=v
    runs=[]
    for seed in args.seeds:
        d=f'/tmp/exp_{args.name}_{seed}'; shutil.rmtree(d, ignore_errors=True)
        kw=dict(num_envs=args.num_envs, total_env_steps=args.steps, batch_size=256,
            buffer_capacity=300_000, warmup_transitions=10_000, train_every_transitions=96,
            hidden_size=128, eval_every_env_steps=max(500_000,args.steps//5), eval_games=200,
            log_every_seconds=1000, save_every_seconds=1000, checkpoint_dir=d,
            torch_threads=2, env=EnvConfig(reward_mode='potential'), seed=seed,
            eps_decay_steps=500_000, target_sync_updates=250)
        kw.update(overrides)
        if isinstance(kw.get('env'), dict): kw['env']=EnvConfig(**kw['env'])
        cfg=TrainConfig(**kw)
        t0=time.time(); tr=Trainer(cfg, verbose=False); tr.train(); dt=time.time()-t0
        ev=run_greedy_episodes(tr.agent, cfg.env, games=args.eval_games, seed_base=10_000_000)
        r={k: ev[k] for k in ('mean_score','median_score','max_score','min_score','std_score','mean_survival_steps','mean_food_per_game')}
        runs.append(r); print(args.name, seed, format_summary(ev), f'{dt:.1f}s', flush=True)
        save_results(ev, args.output_dir, f'{args.name}_seed{seed}')
    summary={k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    std={k: float(np.std([r[k] for r in runs])) for k in runs[0]}
    out={'name':args.name,'steps':args.steps,'overrides':overrides,'runs':runs,'mean':summary,'std':std}
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, f'{args.name}.json'),'w') as f: json.dump(out,f,indent=2)
    print('SUMMARY',args.name,json.dumps(summary),flush=True)
if __name__=='__main__': main()
