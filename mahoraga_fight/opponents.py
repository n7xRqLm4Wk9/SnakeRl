"""Deterministic baseline styles. Two styles are evaluation-only."""
TRAIN_STYLES=('spammer','rotator','rushdown','zoner','turtle','domain_heavy','adaptive')
HELD_OUT=('feint','switcher')
def choose(style,s):
    m=s['mahoraga']; k=s['sukuna']; d=abs(m['x']-k['x']); frame=s['frame']
    toward=1 if k['x']>m['x'] else 2
    away=2 if k['x']>m['x'] else 1
    if style=='spammer': return toward if d>9 else 4
    if style=='rotator': return toward if d>9 else (4,5,6,9)[(frame//30)%4]
    if style=='rushdown': return toward if d>9 else 5
    if style=='zoner': return away if d<20 else 6
    if style=='turtle': return 7 if d<15 and frame%40<20 else 6
    if style=='domain_heavy': return 10 if k['energy']>=100 and not s['domain_cooldown'] else (toward if d>12 else 4)
    if style=='adaptive':
        moves=(4,5,6,9); i=min(range(4),key=lambda j:s['adapt'][j]); return toward if d>9 and i!=2 else moves[i]
    if style=='feint': return 8 if frame%45<4 else (toward if d>10 else 9)
    if style=='switcher': return away if d<8 else (6 if frame%70<35 else 5)
    raise ValueError(style)
def mahoraga_bot(s):
    m=s['mahoraga']; k=s['sukuna']; d=abs(m['x']-k['x'])
    if s['domain_windup'] and d<=11: return 4
    if s['domain_windup'] and d<=22: return 1 if m['x']<k['x'] else 2
    if d>9: return 2 if m['x']<k['x'] else 1
    return 4
