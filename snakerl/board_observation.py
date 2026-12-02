"""Head-centred full-board observations for the convolutional policy."""
from collections import deque
import numpy as np

CHANNELS = ('head', 'body_age', 'tail', 'food', 'wall', 'free',
            'reachable', 'food_distance', 'tail_distance')

def observation_size(n):
    return len(CHANNELS) * (2*n+1)**2 + 3

def encode_board(env):
    n, head = env.n, env.body[0]
    side, centre = 2*n+1, n
    grid = np.zeros((len(CHANNELS), side, side), dtype=np.float32)
    grid[4] = 1.0  # outside the actual board is wall
    hx, hy = head % n, head // n
    # forward in world coordinates; right is a 90-degree clockwise turn
    from .env import DX, DY
    fx, fy = DX[env.dir], DY[env.dir]
    rx, ry = DX[(env.dir+1)%4], DY[(env.dir+1)%4]
    def pos(cell):
        dx, dy = cell % n - hx, cell // n - hy
        return centre - (dx*fx + dy*fy), centre + dx*rx + dy*ry
    for cell in range(n*n):
        y,x = pos(cell); grid[4,y,x] = 0
    body = list(env.body); occupied = set(body)
    for i,cell in enumerate(body):
        y,x = pos(cell)
        if i == 0: grid[0,y,x] = 1
        else: grid[1,y,x] = (len(body)-i) / len(body)
    y,x = pos(body[-1]); grid[2,y,x] = 1
    if env.food >= 0:
        y,x = pos(env.food); grid[3,y,x] = 1
    for cell in range(n*n):
        if cell not in occupied:
            y,x = pos(cell); grid[5,y,x] = 1
    # Graph distances treat the tail as vacated, but never reveal future food.
    blocked = occupied - {head, body[-1]}
    def bfs(start):
        if start < 0: return {}
        distances = {start:0}; queue = deque([start])
        while queue:
            c = queue.popleft()
            for nxt in env.board.neighbours[c]:
                if nxt not in blocked and nxt not in distances:
                    distances[nxt] = distances[c]+1; queue.append(nxt)
        return distances
    reachable = bfs(head)
    for c in reachable:
        y,x=pos(c); grid[6,y,x]=1
    for channel,dist in ((7,bfs(env.food)),(8,bfs(body[-1]))):
        grid[channel] = 1.0
        for c,d in dist.items():
            y,x=pos(c); grid[channel,y,x]=min(d/(n*n),1.0)
    free = n*n-len(body)
    scalars=np.array([len(body)/max(1,free), len(reachable)/(n*n),
                      env.steps_since_food/max(1,env.starve_limit)], dtype=np.float32)
    return np.concatenate((grid.ravel(),scalars))

def fatal_mask(states, n):
    """Return legal immediate relative moves; all-fatal states remain all False."""
    s=2*n+1; a=np.asarray(states); g=a[..., :9*s*s].reshape(-1,9,s,s)
    c=n; coords=((c-1,c),(c,c+1),(c,c-1))
    return np.stack([(g[:,4,y,x] < .5) & ((g[:,1,y,x] == 0) | (g[:,2,y,x] > .5)) for y,x in coords],axis=1)
