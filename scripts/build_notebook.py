"""Generate the unattended Drive-zip Colab notebook."""
import json
cells=[]
def md(x): cells.append({'cell_type':'markdown','metadata':{},'source':x.strip().splitlines(True)})
def code(x): cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':x.strip().splitlines(True)})
md('''# SnakeRL — Drive-backed training

**Before Run All:** put a zip of the project in `MyDrive/SnakeRL/project.zip`, containing this repository at the zip root (or within one top-level folder). No Git branch is needed. Run All mounts Drive, loads that zip, runs tests, resumes if possible, trains and exports. First-time Drive authorization can require a Google prompt; Colab disconnection or a lost mount cannot be prevented by this notebook. Runtime choice and Google Drive access are controlled by Colab.

Each model and training seed uses a separate persistent directory. Change the settings below before running if needed. The default is a bounded experimental conv run, not a pretrained or validated conv model.''')
code('''from google.colab import drive
drive.mount('/content/drive')
import os, sys, zipfile, glob, subprocess
ZIP = '/content/drive/MyDrive/SnakeRL/project.zip'
assert os.path.isfile(ZIP), f'Put the project zip at {ZIP} before Run All'
PROJECT = '/content/snakerl_project'
os.makedirs(PROJECT, exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
    # Refuse zip path traversal.
    for entry in z.infolist():
        target = os.path.realpath(os.path.join(PROJECT, entry.filename))
        if not target.startswith(os.path.realpath(PROJECT) + os.sep):
            raise ValueError('unsafe zip member: ' + entry.filename)
    z.extractall(PROJECT)
roots = [PROJECT] + glob.glob(PROJECT + '/*')
REPO = next((x for x in roots if os.path.isfile(os.path.join(x,'pyproject.toml')) and os.path.isdir(os.path.join(x,'snakerl'))), None)
assert REPO, 'zip must contain the project, not only the notebook'
os.chdir(REPO); sys.path.insert(0, REPO)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pytest', 'numpy'], check=True)
import torch
print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available())''')
code('''# User settings. Output and resume are isolated by model and training seed.
MODEL_TYPE = 'conv'  # 'mlp' or experimental 'conv'
SEED = 0
NUM_ENVS = 32 if MODEL_TYPE == 'conv' else 128
TOTAL_ENV_STEPS = 3_000_000
MAX_MINUTES = 480  # training wall-time guard; final evaluation/export take extra time
BUFFER_CAPACITY = 10_000 if MODEL_TYPE == 'conv' else 200_000
ROOT = f'/content/drive/MyDrive/SnakeRL/runs/{MODEL_TYPE}/seed{SEED}'
os.makedirs(ROOT, exist_ok=True)
assert MODEL_TYPE in ('mlp','conv') and MAX_MINUTES > 0''')
md('''## Test before training
Test failures abort the notebook.''')
code('''subprocess.run([sys.executable, '-m', 'pytest', 'tests', '-q'], cwd=REPO, check=True)''')
code('''from snakerl.config import EnvConfig, TrainConfig
from snakerl.trainer import Trainer
from snakerl.evaluation import run_greedy_episodes, save_results
from snakerl.agent import DQNAgent
cfg = TrainConfig(model_type=MODEL_TYPE, num_envs=NUM_ENVS, seed=SEED,
    total_env_steps=TOTAL_ENV_STEPS, max_minutes=MAX_MINUTES,
    buffer_capacity=BUFFER_CAPACITY, checkpoint_dir=ROOT,
    env=EnvConfig(board_size=10), eval_games=100, eval_every_env_steps=500_000,
    save_every_seconds=60, replay_save_every_seconds=300, save_replay=True)
resume = os.path.isfile(os.path.join(ROOT,'latest.pt'))
print('Resume:', resume, 'Output:', ROOT)
trainer = Trainer(cfg, resume=resume)
trainer.train()''')
md('''## Fixed-seed holdout evaluation
These 1,000 seeds are separate from the training checkpoint-selection evaluation. Repeat three independently seeded runs for *each* model before comparing. No conv strength is assumed.''')
code('''best = DQNAgent(cfg)
best.load_weights(torch.load(os.path.join(ROOT,'best.pt'), map_location='cpu', weights_only=True))
result = run_greedy_episodes(best, cfg.env, games=1000, seed_base=20_000_000)
print('games',result['games'],'mean',result['mean_score'],'median',result['median_score'],
      'completion rate',result['completion_rate'],'p10',result['p10_score'],
      'games under 50',result['games_under_50'])
save_results(result, ROOT, 'holdout_20000000')''')
md('''## Export and verify a clean copy
The MLP JSON works with dependency-free `play.py`; conv uses NumPy or PyTorch and is not Android pure-Python compatible. The copied model card contains prior MLP results and does not claim the new run's results.''')
code('''import shutil, tempfile, json
from pathlib import Path
from snakerl.export import export_model
from snakerl.numpy_conv import export_numpy, NumpyConv
from snakerl.env import SnakeEnv
from snakerl.board_observation import encode_board
pkg = tempfile.mkdtemp(prefix='snakerl_release_')
shutil.copytree('snakerl', os.path.join(pkg,'snakerl'), ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree('android', os.path.join(pkg,'android'), ignore=shutil.ignore_patterns('__pycache__'))
for filename in ['play.py','MODEL_CARD.md','LICENSE','pyproject.toml']:
    shutil.copy2(filename, pkg)
os.makedirs(os.path.join(pkg,'artifacts'))
weights=os.path.join(pkg,'artifacts','model.pt')
torch.save(best.online.state_dict(), weights)
if MODEL_TYPE == 'mlp':
    export_model(best, os.path.join(pkg,'artifacts'), prefix='snake_final')
else:
    export_numpy(best.online, os.path.join(pkg,'artifacts','model.npz'))
    env=SnakeEnv(cfg.env,seed=42); env.reset(); obs=encode_board(env)
    import numpy as np
    np.testing.assert_allclose(best.q_values(obs[None]), NumpyConv(os.path.join(pkg,'artifacts','model.npz')).q_values(obs), atol=1e-4)
with open(os.path.join(pkg,'artifacts','model_config.json'),'w') as f:
    json.dump({'model_type':MODEL_TYPE, 'board_size':10, 'weights':'model.pt'},f,indent=2)
archive=shutil.make_archive(os.path.join(ROOT,'shareable'), 'zip', pkg)
clean=tempfile.mkdtemp(prefix='snakerl_clean_')
with zipfile.ZipFile(archive) as z: z.extractall(clean)
# A subprocess sees only the extracted project, not the notebook's imports.
check = """from snakerl import load_pretrained
from snakerl.env import SnakeEnv
p=load_pretrained('artifacts/model.pt', model_type=%r, device='cpu')
e=SnakeEnv(); e.reset()
for i in range(10000):
    if e.step(p.act(e))[1]: break
else: raise RuntimeError('game did not terminate')
print('verified complete game, score',e.score)
""" % MODEL_TYPE
clean_env=os.environ.copy(); clean_env.pop('PYTHONPATH',None)
subprocess.run([sys.executable,'-c',check], cwd=clean, env=clean_env, check=True)
if MODEL_TYPE == 'mlp':
    subprocess.run([sys.executable,'-S','play.py'], cwd=clean, env=clean_env, check=True)
print('Saved:', archive)''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':0}
with open('SnakeRL_v2_Parallel.ipynb','w') as f: json.dump(nb,f,indent=1)
