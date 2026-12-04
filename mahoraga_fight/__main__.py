import argparse
from .env import FightEnv, render
from .opponents import TRAIN_STYLES,HELD_OUT,choose,mahoraga_bot
p=argparse.ArgumentParser(description='Mahoraga fighting prototype')
p.add_argument('command',choices=['render','play','train','eval'])
p.add_argument('--style',choices=TRAIN_STYLES+HELD_OUT,default='rotator')
p.add_argument('--seed',type=int,default=0)
a=p.parse_args()
if a.command in ('train','eval'):
 p.error('RL and formal evaluation are not implemented yet; this is the environment/PWA milestone.')
e=FightEnv();s,_=e.reset(a.seed)
if a.command=='play':
 print('Actions: 0 wait 1 left 2 right 3 jump 4 slash 5 cleave 6 ranged 7 block 8 dodge 9 grab 10 domain')
 while not s['done']:
  print(render(s)); action=int(input('Sukuna action: '));s,*_=e.step((mahoraga_bot(s),action))
else:
 while not s['done']:s,*_=e.step((mahoraga_bot(s),choose(a.style,s)))
print(render(s))
