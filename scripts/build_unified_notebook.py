"""Create one Drive-backed training and disconnect-safe recovery notebook."""
import json, runpy
from pathlib import Path

# Generate both sources afresh before assembling the unified notebook.
runpy.run_path('scripts/build_finetune_notebook.py')
runpy.run_path('scripts/build_recovery_notebook.py')
original=json.loads(Path('SnakeRL_Finetune.ipynb').read_text())
recovery=json.loads(Path('SnakeRL_Recover_Package.ipynb').read_text())
def md(s): return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def code(s): return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(True)}
train=''.join(original['cells'][6]['source']).replace("num_envs=32,seed=SEED", "num_envs=TRAIN_ENVS,seed=SEED")
train='if DO_TRAIN:\n'+''.join('    '+line if line.strip() else line for line in train.splitlines(True))+'\nelse:\n    print("Saved checkpoints found: skipping training and going directly to packaging and comparison.")\n'
settings='''# AUTO starts training only if no fine-tuning checkpoint exists. On reconnect,
# it skips training and continues packaging/comparison. Set TRAIN_MORE=True
# only when you deliberately want another training session.
MAX_MINUTES=50
TRAIN_MORE=False
TRAIN_ENVS=32  # Tune only after measuring full-trainer throughput.
SEED=0
OLD_ROOT='/content/drive/MyDrive/SnakeRL/runs/conv/seed0'
OLD_WEIGHTS=os.path.join(OLD_ROOT,'best.pt')
ROOT=f'/content/drive/MyDrive/SnakeRL/runs/conv_finetune/seed{SEED}'
os.makedirs(ROOT,exist_ok=True)
DO_TRAIN=TRAIN_MORE or not os.path.isfile(os.path.join(ROOT,'latest.pt'))
if DO_TRAIN: assert os.path.isfile(OLD_WEIGHTS), 'Original best.pt not found: '+OLD_WEIGHTS
print('Mode:', 'training then compare' if DO_TRAIN else 'recovery and comparison only')
'''
comparison='''import hashlib, json, shutil, time
from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
from snakerl.evaluation import run_greedy_episodes

GAMES=1000
CHUNK=50
SEED_BASE=20_000_000
paths={'best':os.path.join(ROOT,'best.pt'),'latest':os.path.join(ROOT,'latest.pt')}
assert all(os.path.isfile(p) for p in paths.values()), 'Both best.pt and latest.pt are needed to compare.'
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
identity={'best':sha256(paths['best']),'latest':sha256(paths['latest']),
          'seed_base':SEED_BASE,'games':GAMES,'chunk':CHUNK}
progress_path=os.path.join(ROOT,'recovery_comparison_progress.json')
progress={'identity':identity,'scores':{'best':[],'latest':[]}}
if os.path.isfile(progress_path):
    with open(progress_path) as f: old=json.load(f)
    if old.get('identity')==identity:
        progress=old
        print('Resuming saved evaluation progress.')
    else:
        print('Checkpoints or settings changed; starting a new comparison.')
# Keep GPU results intact, but allow a CPU-only runtime to make independent
# progress. Never combine scores from different devices in one comparison.
if progress.get('eval_device')=='cuda' and not torch.cuda.is_available():
    print('GPU unavailable: preserving GPU progress and using a separate CPU comparison.')
    progress_path=os.path.join(ROOT,'recovery_comparison_progress_cpu.json')
    progress={'identity':identity,'scores':{'best':[],'latest':[]},'eval_device':'cpu'}
    if os.path.isfile(progress_path):
        with open(progress_path) as f: cpu_progress=json.load(f)
        if cpu_progress.get('identity')==identity and cpu_progress.get('eval_device')=='cpu':
            progress=cpu_progress
            print('Resuming separate CPU evaluation progress.')
# A checkpoint file must not be changed by a concurrent training runtime.
state=torch.load(paths['latest'],map_location='cpu',weights_only=False)
saved=state.get('config',{})
assert saved.get('model_type')=='conv_context' and saved.get('env',{}).get('board_size')==10
weights={'best':torch.load(paths['best'],map_location='cpu',weights_only=True),
         'latest':state['model']['online']}
# Persist the device choice with partial scores; changing devices mid-comparison
# could change actions at near-ties. Older progress was always evaluated on CPU.
if 'eval_device' not in progress:
    if any(progress['scores'].values()):
        progress['eval_device']='cpu'
        print('Continuing previous CPU evaluation without changing devices.')
    elif torch.cuda.is_available():
        print('Timing CPU and GPU on the same 25 games (plus warmup)...',flush=True)
        timings={}; trial_scores={}
        for device in ('cpu','cuda'):
            probe=DQNAgent(replace(cfg,device=device)); probe.load_weights(weights['best'])
            run_greedy_episodes(probe,cfg.env,games=5,seed_base=SEED_BASE,batch_size=5)
            if device=='cuda': torch.cuda.synchronize()
            start=time.perf_counter()
            trial=run_greedy_episodes(probe,cfg.env,games=25,seed_base=SEED_BASE,batch_size=25)
            if device=='cuda': torch.cuda.synchronize()
            timings[device]=time.perf_counter()-start
            trial_scores[device]=trial['scores']
            del probe
        # Stay on CPU if numeric differences changed any trial game outcomes.
        if np.array_equal(trial_scores['cpu'],trial_scores['cuda']):
            progress['eval_device']=min(timings,key=timings.get)
        else:
            progress['eval_device']='cpu'
            print('CPU/GPU trial results differ; using CPU for consistency.')
        print('Evaluation timing (seconds):',timings,'| chosen:',progress['eval_device'],flush=True)
    else:
        progress['eval_device']='cpu'
        print('GPU unavailable; using CPU.')
if progress['eval_device']=='cuda' and not torch.cuda.is_available():
    raise RuntimeError('Saved comparison uses GPU; reconnect with a GPU to resume consistently.')
eval_cfg=replace(cfg,device=progress['eval_device'])
agents={}
for name in ('best','latest'):
    agents[name]=DQNAgent(eval_cfg)
    agents[name].load_weights(weights[name])
fig,ax=plt.subplots(figsize=(8,4))
handle=display(fig,display_id=True)
plt.close(fig)
def draw():
    ax.clear()
    for name in ('best','latest'):
        scores=progress['scores'][name]
        if scores:
            x=np.arange(1,len(scores)+1)
            ax.plot(x,np.cumsum(scores)/x,label=name)
    ax.set(xlabel='Games evaluated on matching seeds',ylabel='Cumulative mean score',
           title='Recovery comparison (not an independent test)',xlim=(0,GAMES))
    if any(progress['scores'].values()): ax.legend()
    ax.grid(True,alpha=.3)
    fig.tight_layout()
    handle.update(fig)
def save_progress():
    tmp=progress_path+'.tmp'
    with open(tmp,'w') as f: json.dump(progress,f)
    os.replace(tmp,progress_path)
draw()
# Evaluate alternating batches. Persist after each completed model batch, so a
# disconnect loses at most one batch. Seeds are fixed and paired.
for start in range(0,GAMES,CHUNK):
    count=min(CHUNK,GAMES-start)
    for name in ('best','latest'):
        scores=progress['scores'][name]
        if len(scores)>start: continue
        assert len(scores)==start, 'Invalid saved evaluation progress'
        if sha256(paths[name])!=identity[name]: raise RuntimeError('Checkpoint changed during evaluation; stop other training and rerun.')
        result=run_greedy_episodes(agents[name],cfg.env,games=count,seed_base=SEED_BASE+start,batch_size=count)
        scores.extend(result['scores'].tolist())
        save_progress()
        print(f'{name}: {len(scores)}/{GAMES} games, mean {np.mean(scores):.3f}',flush=True)
        draw()
if any(sha256(paths[n])!=identity[n] for n in paths):
    raise RuntimeError('A checkpoint changed during evaluation; rerun the notebook.')
best_scores=np.asarray(progress['scores']['best']); latest_scores=np.asarray(progress['scores']['latest'])
chosen='latest' if latest_scores.mean()>best_scores.mean() else 'best'
report={'identity':identity,'selection_set':'Previously inspected seeds; not an independent holdout',
        'chosen':chosen,'evaluation_device':progress['eval_device'],'best_mean':float(best_scores.mean()),'latest_mean':float(latest_scores.mean()),
        'latest_minus_best_mean':float((latest_scores-best_scores).mean()),
        'scores':progress['scores']}
selected=os.path.join(ROOT,'recovered_selected.zip')
shutil.copy2(os.path.join(ROOT,'recovered_'+chosen+'.zip'),selected)
tmp=os.path.join(ROOT,'recovery_comparison.json.tmp')
with open(tmp,'w') as f: json.dump(report,f,indent=2)
os.replace(tmp,os.path.join(ROOT,'recovery_comparison.json'))
print('Selected:',chosen,'| best mean:',report['best_mean'],'| latest mean:',report['latest_mean'])
print('Saved:',selected,'and recovery_comparison.json')
print('These comparison seeds were previously inspected; results are not an independent final test.')
'''
nb={'cells':[md('''# SnakeRL: train, recover and compare in one place
Run all. On a fresh run this transfers and trains the original model. If a saved fine-tuning checkpoint exists, Run all **skips training** and goes directly to packaging and comparison; set `TRAIN_MORE=True` below only if you want more training.\n\nBoth packages are saved before evaluation. The graph shows cumulative mean scores for best and latest on matching games. Evaluation saves progress every 50 games per model and resumes after a disconnect if checkpoints are unchanged. It chooses the higher mean on previously inspected seeds, not an untouched final test. Drive authorization may be required. Training has a 50-minute limit plus setup and evaluation overhead.\n'''),original['cells'][1],code(settings),md('## Training (skipped automatically on recovery)\n'),code(train),md('## Package saved checkpoints first\n'),recovery['cells'][2],recovery['cells'][3],recovery['cells'][4],md('## Compare with a live graph and resume after disconnect\n'),code(comparison)],'metadata':original['metadata'],'nbformat':4,'nbformat_minor':0}
Path('SnakeRL_Finetune.ipynb').write_text(json.dumps(nb,indent=1))
