"""Generate a Drive-backed notebook to transfer and fine-tune the saved conv."""
import json
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.strip().splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.strip().splitlines(True)})
md('''# Fine-tune your saved Snake model

This copies your existing `conv/seed0/best.pt` into the new nonlinear context architecture. The transfer is designed to preserve its Q-values initially, and the notebook checks that on sampled states. It then fine-tunes with a fresh optimizer and replay buffer; it does **not** resume your previous optimizer or replay. Your old files are never overwritten. Improvement is not guaranteed.

Choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. Google may ask you to authorize Drive. Default training limit: 50 minutes per session, plus setup, evaluation and export time (which can take several minutes). Colab timeouts and disconnects can still interrupt it.''')
code('''from google.colab import drive
drive.mount('/content/drive')
import os, sys, zipfile, subprocess
ZIP='/content/drive/MyDrive/SnakeRL/finetune_project.zip'
REPO='/content/snakerl_finetune_project'
assert os.path.isfile(ZIP), f'Missing archive: {ZIP}'
os.makedirs(REPO,exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
    for entry in z.infolist():
        dest=os.path.realpath(os.path.join(REPO,entry.filename))
        if not dest.startswith(os.path.realpath(REPO)+os.sep): raise ValueError('unsafe archive')
    z.extractall(REPO)
os.chdir(REPO); sys.path.insert(0,REPO)
subprocess.run([sys.executable,'-m','pip','install','-q','numpy','pytest'],check=True)
import torch
print('Torch',torch.__version__,'| GPU available:',torch.cuda.is_available())''')
code('''# Change this only if you want a different per-session time limit.
MAX_MINUTES=50
SEED=0
OLD_ROOT='/content/drive/MyDrive/SnakeRL/runs/conv/seed0'
OLD_WEIGHTS=os.path.join(OLD_ROOT,'best.pt')
ROOT=f'/content/drive/MyDrive/SnakeRL/runs/conv_finetune/seed{SEED}'
assert os.path.isfile(OLD_WEIGHTS), 'Your old best.pt was not found; check OLD_ROOT.'
os.makedirs(ROOT,exist_ok=True)
print('Old model (read only):',OLD_WEIGHTS,'| New output:',ROOT)''')
md('## Run tests before training')
code('''subprocess.run([sys.executable,'-m','pytest','tests','-q'],cwd=REPO,check=True)''')
md('''## Transfer and fine-tune
On the first run, this tests Q-value and action agreement and evaluates the transferred model **before** training, so the best checkpoint can remain the starting model if fine-tuning does worse on the 100 selection games. On later runs it resumes `latest.pt` from the new folder. Replay and environment recovery are approximate, not bit-exact.''')
code('''import numpy as np
from snakerl.config import EnvConfig,TrainConfig
from snakerl.trainer import Trainer
from snakerl.agent import DQNAgent
from snakerl.board_observation import encode_board
from snakerl.env import SnakeEnv
from snakerl.transfer import convert_conv_weights

cfg=TrainConfig(model_type='conv_context',num_envs=32,seed=SEED,
    total_env_steps=3_000_000,max_minutes=MAX_MINUTES,
    buffer_capacity=10_000,checkpoint_dir=ROOT,env=EnvConfig(board_size=10),
    eval_games=100,eval_every_env_steps=500_000,save_every_seconds=60,
    replay_save_every_seconds=300,save_replay=True,
    lr=0.0001,epsilon_override=0.05)
resume=os.path.isfile(os.path.join(ROOT,'latest.pt'))
if resume:
    print('Resuming new fine-tuning run from latest.pt')
    trainer=Trainer(cfg,resume=True)
else:
    print('Starting fine-tuning from your old best conv weights')
    # Build both agents on CPU to compare before any optimization.
    old_cfg=TrainConfig(model_type='conv',device='cpu',env=cfg.env)
    old=DQNAgent(old_cfg)
    old_weights=torch.load(OLD_WEIGHTS,map_location='cpu',weights_only=True)
    old.load_weights(old_weights)
    transfer_path=os.path.join(ROOT,'transferred_initial.pt')
    torch.save(convert_conv_weights(old_weights),transfer_path)
    trainer=Trainer(cfg,init_weights=transfer_path)
    e=SnakeEnv(cfg.env,seed=42); e.reset(seed=42); states=[]
    for i in range(100):
        states.append(encode_board(e))
        if e.step(e.rng.randrange(3))[1]: e.reset()
    states=np.stack(states)
    old_q=old.q_values(states)
    new_q=trainer.agent.q_values(states)
    max_diff=float(np.max(np.abs(old_q-new_q)))
    np.testing.assert_allclose(old_q,new_q,rtol=1e-5,atol=2e-5)
    if not np.array_equal(old_q.argmax(1),new_q.argmax(1)):
        raise RuntimeError('Transfer changed an action on the verification states')
    print('Transfer verified on',len(states),'states; max masked Q difference:',max_diff)
    print('Saving starting model as a candidate best checkpoint...')
    trainer._evaluate_and_maybe_save()
trainer.train()''')
md('''## Evaluate and compare
The following 1,000 seeds are the same as the previous conv evaluation. They have already been inspected, so they are a comparison set, **not an untouched final test**. One run does not establish a statistically robust improvement. If training stops at the time limit, this evaluates the best checkpoint reached so far.''')
code('''import json
from snakerl.evaluation import run_greedy_episodes,save_results
best=DQNAgent(cfg)
best.load_weights(torch.load(os.path.join(ROOT,'best.pt'),map_location='cpu',weights_only=True))
result=run_greedy_episodes(best,cfg.env,games=1000,seed_base=20_000_000)
save_results(result,ROOT,'comparison_20000000')
print('Fine-tuned best:',{k:result[k] for k in ('games','mean_score','median_score','std_score','p10_score','games_under_50','completion_rate','mean_survival_steps')})
old_result=os.path.join(OLD_ROOT,'holdout_20000000.json')
if os.path.isfile(old_result):
    with open(old_result) as f: previous=json.load(f)
    if previous['games']==result['games'] and previous['seed_base']==result['seed_base']:
        difference=np.asarray(result['scores'])-np.asarray(previous['scores'])
        print('Old mean:',previous['mean_score'],'| new mean:',result['mean_score'],
              '| paired mean difference:',float(difference.mean()))''')
md('## Export')
code('''import shutil,tempfile
from snakerl.numpy_conv import export_numpy,NumpyConv
pkg=tempfile.mkdtemp(prefix='snake_finetuned_')
shutil.copytree('snakerl',os.path.join(pkg,'snakerl'),ignore=shutil.ignore_patterns('__pycache__'))
for name in ('MODEL_CARD.md','LICENSE','pyproject.toml'): shutil.copy2(name,pkg)
os.makedirs(os.path.join(pkg,'artifacts'))
torch.save(best.online.state_dict(),os.path.join(pkg,'artifacts','model.pt'))
export_numpy(best.online,os.path.join(pkg,'artifacts','model.npz'))
with open(os.path.join(pkg,'artifacts','model_config.json'),'w') as f:
    json.dump({'model_type':'conv_context','board_size':10,'weights':'model.pt'},f,indent=2)
e=SnakeEnv(cfg.env,seed=42); e.reset(seed=42); obs=encode_board(e)
np.testing.assert_allclose(best.q_values(obs[None]),NumpyConv(os.path.join(pkg,'artifacts','model.npz')).q_values(obs),rtol=1e-5,atol=1e-4)
archive=shutil.make_archive(os.path.join(ROOT,'shareable'),'zip',pkg)
clean=tempfile.mkdtemp(prefix='snake_finetuned_clean_')
with zipfile.ZipFile(archive) as z: z.extractall(clean)
check="""from snakerl import load_pretrained
from snakerl.env import SnakeEnv
p=load_pretrained('artifacts/model.pt',model_type='conv_context',device='cpu')
e=SnakeEnv();e.reset()
for i in range(10000):
    if e.step(p.act(e))[1]: break
else: raise RuntimeError('Game did not terminate')
print('Verified clean-package game, score:',e.score)
"""
clean_env=os.environ.copy(); clean_env.pop('PYTHONPATH',None)
subprocess.run([sys.executable,'-c',check],cwd=clean,env=clean_env,check=True)
print('Saved:',archive)''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},'colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':0}
with open('SnakeRL_Finetune.ipynb','w') as f:json.dump(nb,f,indent=1)
