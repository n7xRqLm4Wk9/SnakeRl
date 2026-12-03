"""Build an isolated, Drive-backed nonlinear-head experiment notebook."""
import json
cells=[]
def md(text): cells.append({'cell_type':'markdown','metadata':{},'source':text.strip().splitlines(True)})
def code(text): cells.append({'cell_type':'code','metadata':{},'source':text.strip().splitlines(True),'execution_count':None,'outputs':[]})
md('''# SnakeRL: nonlinear context-head experiment

A separate experiment: the old conv used a linear head, so its global and scalar context could not change which action had the highest Q-value. This variant changes **only the action head** to a 1×1 convolution, ReLU, then a 1×1 convolution. Everything else matches the previous conv notebook settings. A separate folder protects the previous model.

Select a T4 GPU if available and choose **Runtime → Run all**. The Drive mount may ask for authorization. Training starts from scratch unless this experiment already has a `latest.pt`, then it resumes. Training is capped at 480 minutes per session; evaluation and export take extra time. Results are not guaranteed to improve. The saved 20,000,000 seed set has been seen during model development and is a comparison set, not a fresh final holdout.''')
code('''from google.colab import drive
drive.mount('/content/drive')
import os, sys, zipfile, subprocess
ZIP='/content/drive/MyDrive/SnakeRL/context_experiment_project.zip'
REPO='/content/snakerl_context_experiment'
assert os.path.exists(ZIP), f'Missing project archive: {ZIP}'
os.makedirs(REPO, exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
    for entry in z.infolist():
        dest=os.path.realpath(os.path.join(REPO, entry.filename))
        if not dest.startswith(os.path.realpath(REPO)+os.sep): raise ValueError('unsafe archive')
    z.extractall(REPO)
os.chdir(REPO); sys.path.insert(0, REPO)
subprocess.run([sys.executable,'-m','pip','install','-q','numpy','pytest'],check=True)
import torch
print('Torch:',torch.__version__,'CUDA:',torch.cuda.is_available())''')
code('''# Change SEED to 1 and then 2 for independent runs after seed 0.
SEED=0
TOTAL_ENV_STEPS=3_000_000
MAX_MINUTES=480
ROOT=f'/content/drive/MyDrive/SnakeRL/runs/conv_context/seed{SEED}'
BASELINE='/content/drive/MyDrive/SnakeRL/runs/conv/seed0/holdout_20000000.json'
os.makedirs(ROOT,exist_ok=True)
print('Experiment folder:',ROOT)''')
md('## 1. Tests: stop if anything fails')
code('''subprocess.run([sys.executable,'-m','pytest','tests','-q'],cwd=REPO,check=True)''')
md('''## 2. Train or resume
The network architecture differs, so this experiment does **not** load the old conv weights. Do not point ROOT at the previous conv folder.''')
code('''from snakerl.config import EnvConfig,TrainConfig
from snakerl.trainer import Trainer
from snakerl.agent import DQNAgent
from snakerl.evaluation import run_greedy_episodes,save_results
cfg=TrainConfig(model_type='conv_context', num_envs=32, seed=SEED,
    total_env_steps=TOTAL_ENV_STEPS, max_minutes=MAX_MINUTES,
    buffer_capacity=10_000, checkpoint_dir=ROOT, env=EnvConfig(board_size=10),
    eval_games=100, eval_every_env_steps=500_000,
    save_every_seconds=60, replay_save_every_seconds=300, save_replay=True)
resume=os.path.isfile(os.path.join(ROOT,'latest.pt'))
print('Resume:',resume,'| device:',cfg.device,'| path:',ROOT)
trainer=Trainer(cfg,resume=resume)
trainer.train()''')
md('''## 3. Evaluate on the same 1,000 seeds as the prior conv
The model saved as `best.pt` is selected using separate training-evaluation seeds. The comparison set is useful for a paired comparison, but is no longer untouched after inspecting results and tuning.''')
code('''import json
best=DQNAgent(cfg)
best.load_weights(torch.load(os.path.join(ROOT,'best.pt'),map_location='cpu',weights_only=True))
result=run_greedy_episodes(best,cfg.env,games=1000,seed_base=20_000_000)
print('Context head:',{k:result[k] for k in ('games','mean_score','median_score','std_score','p10_score','games_under_50','completion_rate','mean_survival_steps')})
save_results(result,ROOT,'comparison_20000000')
if os.path.exists(BASELINE):
    with open(BASELINE) as f: baseline=json.load(f)
    if baseline['games']==result['games'] and baseline['seed_base']==result['seed_base']:
        import numpy as np
        differences=np.asarray(result['scores'])-np.asarray(baseline['scores'])
        print('Old conv mean:',baseline['mean_score'],'| context mean:',result['mean_score'],
              '| paired mean difference:',float(differences.mean()))
        print('One seed per architecture only; do not infer a reliable improvement from this alone.')''')
md('## 4. Export and verify')
code('''import shutil,tempfile
import numpy as np
from snakerl.numpy_conv import export_numpy,NumpyConv
from snakerl.board_observation import encode_board
from snakerl.env import SnakeEnv
pkg=tempfile.mkdtemp(prefix='context_release_')
shutil.copytree('snakerl',os.path.join(pkg,'snakerl'),ignore=shutil.ignore_patterns('__pycache__'))
for name in ('MODEL_CARD.md','LICENSE','pyproject.toml'):
    shutil.copy2(name,pkg)
os.makedirs(os.path.join(pkg,'artifacts'))
torch.save(best.online.state_dict(),os.path.join(pkg,'artifacts','model.pt'))
export_numpy(best.online,os.path.join(pkg,'artifacts','model.npz'))
with open(os.path.join(pkg,'artifacts','model_config.json'),'w') as f:
    json.dump({'model_type':'conv_context','board_size':10,'weights':'model.pt'},f,indent=2)
e=SnakeEnv(cfg.env,seed=42); e.reset(seed=42); obs=encode_board(e)
np.testing.assert_allclose(best.q_values(obs[None]),NumpyConv(os.path.join(pkg,'artifacts','model.npz')).q_values(obs),atol=1e-4)
archive=shutil.make_archive(os.path.join(ROOT,'shareable'),'zip',pkg)
clean=tempfile.mkdtemp(prefix='context_clean_')
with zipfile.ZipFile(archive) as z: z.extractall(clean)
check="""from snakerl import load_pretrained
from snakerl.env import SnakeEnv
p=load_pretrained('artifacts/model.pt',model_type='conv_context',device='cpu')
e=SnakeEnv(); e.reset()
for i in range(10000):
    if e.step(p.act(e))[1]: break
else: raise RuntimeError('Game did not terminate')
print('Verified clean-package game, score:',e.score)
"""
clean_env=os.environ.copy(); clean_env.pop('PYTHONPATH',None)
subprocess.run([sys.executable,'-c',check],cwd=clean,env=clean_env,check=True)
print('Saved:',archive)''')
notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},'colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':0}
with open('SnakeRL_Context_Experiment.ipynb','w') as f:json.dump(notebook,f,indent=1)
