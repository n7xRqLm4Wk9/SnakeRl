"""Deterministic, integer-frame fighting simulator. No third-party dependencies."""
from dataclasses import dataclass, asdict
import json

ACTIONS = ('wait','left','right','jump','light','heavy','ranged','block','dodge','grab','domain')
TYPES = ('slash','cleave','ranged','grab','domain')
@dataclass
class Config:
    max_frames: int = 1800
    max_hp: int = 1000
    max_energy: int = 100
    threshold: int = 3
    domain_threshold: int = 8
    resistance_percent: int = 50
    decay_frames: int = 0
    domain_windup: int = 24
    domain_range: int = 20
    domain_hits: int = 5
    domain_interval: int = 5
    domain_damage: int = 35
    domain_cooldown: int = 360
    domain_recovery: int = 30
    interrupt_recovery: int = 24


def fighter(x):
    return dict(x=x,y=0,hp=1000,energy=0,stun=0,cooldown=0,dodge=0,blocking=False,facing=1)

def initial(seed=0, config=None, domain_ready=False):
    c=config or Config(); m=fighter(28); s=fighter(72)
    m['hp']=s['hp']=c.max_hp
    s['energy']=c.max_energy if domain_ready else 0
    return dict(seed=int(seed),frame=0,mahoraga=m,sukuna=s,adapt=[0]*5,wheel=[False]*5,
                domain_windup=0,domain_active=0,domain_cooldown=0,domain_phase=0,
                domain_hits_landed=0,domain_interrupted=0,domain_avoided_hits=0,
                history=[],done=False,result=None)

# Moves deal damage immediately on the action frame; cooldowns prevent rapid attacks.
MOVES={4:(0,60,9,10,8),5:(1,110,11,22,14),6:(2,70,45,24,9),9:(3,85,7,25,14)}

def step(state, mahoraga_action, sukuna_action, config=None):
    c=config or Config(); s=state
    if s['done']: raise ValueError('episode finished; reset first')
    if not isinstance(mahoraga_action,int) or not isinstance(sukuna_action,int) or not 0<=mahoraga_action<len(ACTIONS) or not 0<=sukuna_action<len(ACTIONS): raise ValueError('invalid action')
    m=s['mahoraga']; k=s['sukuna']; s['frame']+=1
    for f in (m,k):
        for key in ('stun','cooldown','dodge'): f[key]=max(0,f[key]-1)
        f['blocking']=False
        f['y']=max(0,f['y']-1)
    s['domain_cooldown']=max(0,s['domain_cooldown']-1)
    m['facing']=1 if m['x']<=k['x'] else -1; k['facing']=-m['facing']
    if c.decay_frames and s['frame']%c.decay_frames==0:
        for i in range(5):
            s['adapt'][i]=max(0,s['adapt'][i]-1)
            s['wheel'][i]=s['adapt'][i]>=(c.domain_threshold if i==4 else c.threshold)
    s['history']=(s['history']+[sukuna_action])[-8:]
    def hurt(target,attacker,typ,damage,stun,unblockable=False):
        if not unblockable and target['dodge']>0: return False
        if not unblockable and target['blocking'] and typ != 3: damage=damage//4
        if target is m:
            if s['wheel'][typ]: damage=damage*(100-c.resistance_percent)//100
            s['adapt'][typ]+=1
            s['wheel'][typ]=s['adapt'][typ]>=(c.domain_threshold if typ==4 else c.threshold)
        target['hp']=max(0,target['hp']-damage); target['stun']=max(target['stun'],stun)
        attacker['energy']=min(c.max_energy,attacker['energy']+5)
        if target is k and s['domain_windup']>0:
            s['domain_windup']=0; k['stun']=max(k['stun'],c.interrupt_recovery); s['domain_interrupted']+=1
        return True
    # Defensive stances apply before attacks regardless of actor order.
    for f,action in ((m,mahoraga_action),(k,sukuna_action)):
        if not f['stun'] and action==7: f['blocking']=True
        if not f['stun'] and action==8 and not f['cooldown']:
            f['dodge']=6; f['cooldown']=16
    # Simultaneous commands are resolved Mahoraga first. An interruption cancels the domain.
    for f,op,action,is_sukuna in ((m,k,mahoraga_action,False),(k,m,sukuna_action,True)):
        if f['stun'] or (is_sukuna and (s['domain_windup'] or s['domain_active'])): continue
        if action==1: f['x']=max(0,f['x']-2)
        elif action==2: f['x']=min(100,f['x']+2)
        elif action==3 and f['y']==0: f['y']=12
        elif action==7: f['blocking']=True
        elif action==8 and not f['cooldown']: f['dodge']=6; f['cooldown']=16
        elif action==10 and is_sukuna and not f['cooldown'] and not s['domain_cooldown'] and f['energy']>=c.max_energy:
            f['energy']=0; s['domain_windup']=c.domain_windup; s['domain_cooldown']=c.domain_cooldown
        elif action in MOVES and not f['cooldown']:
            typ,dmg,reach,cd,stun=MOVES[action]; f['cooldown']=cd
            if abs(f['x']-op['x'])<=reach and abs(f['y']-op['y'])<=6:
                hurt(op,f,typ,dmg,stun)
    # The activation frame is the first burst frame; active burst is undodgeable.
    if s['domain_windup']:
        s['domain_windup']-=1
        if s['domain_windup']==0: s['domain_active']=c.domain_hits; s['domain_phase']=0
    if s['domain_active']:
        if s['domain_phase']==0:
            if abs(m['x']-k['x'])<=c.domain_range:
                hurt(m,k,4,c.domain_damage,2,True); s['domain_hits_landed']+=1
            else: s['domain_avoided_hits']+=1
            s['domain_active']-=1
            if not s['domain_active']: k['stun']=max(k['stun'],c.domain_recovery)
        s['domain_phase']=(s['domain_phase']+1)%max(1,c.domain_interval)
    if m['hp']<=0 or k['hp']<=0 or s['frame']>=c.max_frames:
        s['done']=True
        s['result']='mahoraga' if m['hp']>k['hp'] else 'sukuna' if k['hp']>m['hp'] else 'draw'
    return s

def render(s):
    board=['.']*51
    board[min(50,s['mahoraga']['x']//2)]='M'; board[min(50,s['sukuna']['x']//2)]='S'
    return f"{''.join(board)}\nframe={s['frame']} M HP={s['mahoraga']['hp']} S HP={s['sukuna']['hp']} energy={s['sukuna']['energy']} domain={s['domain_windup']}/{s['domain_active']} wheel={s['adapt']} result={s['result']}"

class FightEnv:
    def __init__(self, config=None): self.config=config or Config(); self.state=None
    def reset(self, seed=0, options=None):
        self.state=initial(seed,self.config,(options or {}).get('domain_ready',False)); return self.state, {}
    def step(self, action):
        if not isinstance(action,(list,tuple)) or len(action)!=2: raise ValueError('action must be (mahoraga, sukuna)')
        step(self.state,*action,self.config)
        return self.state,0.0,self.state['done'],False,{}
    def render(self): return render(self.state)
