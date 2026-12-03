"""Build an overnight variant without changing the saved fine-tuning run."""
import json, runpy
from pathlib import Path
runpy.run_path('scripts/build_unified_notebook.py')
nb=json.loads(Path('SnakeRL_Finetune.ipynb').read_text())
nb['cells'][0]['source'] = '''# SnakeRL overnight fine-tuning, packaging and comparison
Run all with a T4 runtime. The first run makes an isolated copy of your existing checkpoints and trains that copy for up to 8 hours. The original run remains untouched. Later Run all resumes the overnight copy for another session. Training checkpoints save periodically; Colab can disconnect or stop before 8 hours, and a restart begins a new up-to-8-hour session.\n\nWhen training finishes normally, it packages and compares best and latest with a live graph. Setup, evaluation and export are extra time. Recovery is approximate, not bit-exact. Comparison seeds have been inspected and are not an independent final test.\n'''.splitlines(True)
settings='''# Overnight run: each Run all can train for up to 8 hours.
MAX_MINUTES=480
TRAIN_ENVS=32
SEED=0
OLD_ROOT='/content/drive/MyDrive/SnakeRL/runs/conv/seed0'
OLD_WEIGHTS=os.path.join(OLD_ROOT,'best.pt')
SOURCE='/content/drive/MyDrive/SnakeRL/runs/conv_finetune/seed0'
ROOT='/content/drive/MyDrive/SnakeRL/runs/conv_finetune_overnight/seed0'
import shutil, tempfile
if not torch.cuda.is_available():
    raise RuntimeError('No GPU available. Select T4 GPU in Runtime > Change runtime type and reconnect; no training started.')
print('GPU:',torch.cuda.get_device_name(0),flush=True)
# Copy the saved run into a separate folder exactly once. Stop all other
# training notebooks first, so these files are not being updated during copy.
if not os.path.exists(ROOT):
    for name in ('latest.pt','best.pt','best.json'):
        if not os.path.isfile(os.path.join(SOURCE,name)):
            raise FileNotFoundError('Required source checkpoint missing: '+name)
    os.makedirs(os.path.dirname(ROOT),exist_ok=True)
    tmp=tempfile.mkdtemp(prefix='seed0_copy_',dir=os.path.dirname(ROOT))
    try:
        for name in ('latest.pt','best.pt','best.json','replay.npz','transferred_initial.pt'):
            src=os.path.join(SOURCE,name)
            if os.path.isfile(src): shutil.copy2(src,os.path.join(tmp,name))
        os.rename(tmp,ROOT)
    finally:
        if os.path.exists(tmp): shutil.rmtree(tmp)
    print('Copied starting checkpoints to separate overnight folder:',ROOT,flush=True)
else:
    print('Resuming existing overnight folder:',ROOT,flush=True)
assert os.path.isfile(os.path.join(ROOT,'latest.pt')), 'Overnight latest.pt missing; refusing to restart from scratch.'
DO_TRAIN=True
'''
nb['cells'][2]['source']=settings.splitlines(True)
train=''.join(nb['cells'][4]['source'])
train=train.replace('total_env_steps=3_000_000,max_minutes=MAX_MINUTES,','total_env_steps=100_000_000,max_minutes=MAX_MINUTES,')
assert 'total_env_steps=100_000_000' in train
nb['cells'][4]['source']=train.splitlines(True)
# The recovery initialization originally hardcoded the old folder.
load=''.join(nb['cells'][6]['source'])
load=load.replace("ROOT='/content/drive/MyDrive/SnakeRL/runs/conv_finetune/seed0'\n",'')
nb['cells'][6]['source']=load.splitlines(True)
Path('SnakeRL_Overnight.ipynb').write_text(json.dumps(nb,indent=1))
