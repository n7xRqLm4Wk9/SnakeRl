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

comparison = '''# Compare both checkpoints on the same 1,000 games, then select by mean score.
# This set has been inspected before: it is for selection, not an untouched test.
from snakerl.evaluation import run_greedy_episodes, summary_dict
import shutil, json
latest_path=os.path.join(ROOT,'latest.pt')
assert os.path.isfile(latest_path), 'Latest checkpoint missing; cannot compare.'
state=torch.load(latest_path,map_location='cpu',weights_only=False)
saved=state.get('config',{})
assert saved.get('model_type')=='conv_context' and saved.get('env',{}).get('board_size')==10
candidates={}
for name,weights in [('best',torch.load(best_path,map_location='cpu',weights_only=True)),
                     ('latest',state['model']['online'])]:
    agent=DQNAgent(cfg)
    agent.load_weights(weights)
    print('Evaluating',name,'on 1,000 matching games. This may take several minutes...',flush=True)
    result=run_greedy_episodes(agent,cfg.env,games=1000,seed_base=20_000_000)
    candidates[name]=result
    print(name, 'mean:',result['mean_score'],'median:',result['median_score'],flush=True)
difference=np.asarray(candidates['latest']['scores'])-np.asarray(candidates['best']['scores'])
chosen='latest' if candidates['latest']['mean_score']>candidates['best']['mean_score'] else 'best'
report={'selection_set':'Previously inspected comparison seeds; not an independent holdout',
        'seed_base':20_000_000,'games':1000,'chosen':chosen,
        'latest_minus_best_mean':float(difference.mean()),
        'best':summary_dict(candidates['best']), 'latest':summary_dict(candidates['latest'])}
report_path=os.path.join(ROOT,'recovery_comparison.json')
with open(report_path,'w') as f: json.dump(report,f,indent=2)
selected_path=os.path.join(ROOT,'recovered_selected.zip')
shutil.copy2(os.path.join(ROOT,'recovered_'+chosen+'.zip'),selected_path)
print('Selected:',chosen,'| latest minus best mean:',float(difference.mean()))
print('Saved selected package:',selected_path,'| comparison:',report_path)
print('Selection uses a previously inspected set; it does not establish generalization.')
'''
nb['cells'].append(md('## Compare and select\nPackages are saved first so they survive interruptions. This compares both on 1,000 matching, previously inspected seeds and saves the higher-mean model as recovered_selected.zip. It does not change training checkpoints or replace an independent final evaluation.\n'))
nb['cells'].append(code(comparison))
Path('SnakeRL_Recover_Package.ipynb').write_text(json.dumps(nb,indent=1))
