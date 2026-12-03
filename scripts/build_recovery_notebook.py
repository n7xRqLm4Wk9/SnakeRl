"""Build a packaging-only recovery notebook using the fine-tuning project archive."""
import json
from pathlib import Path

original = json.loads(Path('SnakeRL_Finetune.ipynb').read_text())
setup = original['cells'][1]
# Export code is shared with the training notebook; generate separate, named ZIPs.
export = ''.join(original['cells'][-1]['source'])
export = export.replace("os.path.join(ROOT,'shareable')", "os.path.join(ROOT,'recovered_'+label)")
# Start the embedded script on a new line so all lines acquire equal indentation
# when the export code is nested in the latest-checkpoint if block.
export = export.replace('check="""from snakerl', 'check="""\nfrom snakerl')
# The latest cell nests export in an if-block; dedent the embedded subprocess script.
export = export.replace("[sys.executable,'-c',check]", "[sys.executable,'-c',__import__('textwrap').dedent(check)]")
def md(text):
    return {'cell_type':'markdown','metadata':{},'source':text.splitlines(True)}
def code(text):
    return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(True)}
load = '''import json, numpy as np
from snakerl.config import EnvConfig, TrainConfig
from snakerl.agent import DQNAgent
from snakerl.env import SnakeEnv
from snakerl.board_observation import encode_board
ROOT='/content/drive/MyDrive/SnakeRL/runs/conv_finetune/seed0'
cfg=TrainConfig(model_type='conv_context',device='cpu',env=EnvConfig(board_size=10))
best_path=os.path.join(ROOT,'best.pt')
assert os.path.isfile(best_path), 'No best.pt found in '+ROOT
best=DQNAgent(cfg)
best.load_weights(torch.load(best_path,map_location='cpu',weights_only=True))
label='best'
meta=os.path.join(ROOT,'best.json')
if os.path.exists(meta):
    with open(meta) as f: print('Best selection record:',json.load(f))
print('Packaging best evaluated checkpoint; no training will run.')
'''
latest = '''latest_path=os.path.join(ROOT,'latest.pt')
if not os.path.isfile(latest_path):
    print('No latest.pt found; skipping latest package.')
else:
    # Only load checkpoints created by this notebook: full checkpoints use pickle.
    state=torch.load(latest_path,map_location='cpu',weights_only=False)
    saved=state.get('config',{})
    assert saved.get('model_type')=='conv_context' and saved.get('env',{}).get('board_size')==10, 'Unexpected checkpoint type or board size'
    best=DQNAgent(cfg)
    best.load_weights(state['model']['online'])
    label='latest'
    print('Packaging latest checkpoint at',state.get('global_env_steps'),'steps; this model has not necessarily been evaluated.')
''' + '\n'.join('    '+line if line else '' for line in export.splitlines())+'\n'
nb={'cells':[md('# Recover your saved Snake models — no training\n\nRun all. This packages the best evaluated model first, then the latest saved training model separately. It does not modify checkpoints or run the 1,000-game evaluation. The latest model may be worse than the best. Drive authorization may be required.\n'), setup, code(load), code(export), code(latest)], 'metadata':original['metadata'],'nbformat':4,'nbformat_minor':0}
Path('SnakeRL_Recover_Package.ipynb').write_text(json.dumps(nb,indent=1))
