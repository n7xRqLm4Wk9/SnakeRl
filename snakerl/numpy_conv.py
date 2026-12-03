"""NumPy-only inference for exported conv weights; no torch dependency."""
import numpy as np
from .board_observation import fatal_mask

class NumpyConv:
    def __init__(self, path, board_size=10):
        with np.load(path, allow_pickle=False) as f:
            self.w={k:f[k] for k in f.files}
        self.n=board_size
    def _conv(self, x, name, padding=0):
        w=self.w[name+'.weight']; b=self.w[name+'.bias']
        if padding: x=np.pad(x,((0,0),(0,0),(padding,padding),(padding,padding)))
        k=w.shape[-1]
        windows=np.lib.stride_tricks.sliding_window_view(x,(k,k),axis=(2,3))
        return np.einsum('bihwkl,oikl->bohw',windows,w,optimize=True)+b[None,:,None,None]
    def q_values(self, states):
        x=np.asarray(states,dtype=np.float32)
        if x.ndim==1: x=x[None,:]
        n=self.n; s=2*n+1
        grid=x[:,:9*s*s].reshape(-1,9,s,s); scalars=x[:,9*s*s:]
        h=np.maximum(self._conv(grid,'stem',1),0)
        h=np.maximum(h+self._conv(np.maximum(self._conv(h,'block.c1',1),0),'block.c2',1),0)
        pooled=np.broadcast_to(h.mean(axis=(2,3),keepdims=True),h.shape)
        extra=np.broadcast_to(scalars[:,:,None,None],(len(x),3,s,s))
        features=np.concatenate((h,pooled,extra),axis=1)
        if 'head_hidden.weight' in self.w:
            features=np.maximum(self._conv(features,'head_hidden'),0)
        out=self._conv(features,'head')[:,0]
        q=np.stack((out[:,n-1,n],out[:,n,n+1],out[:,n,n-1]),axis=1)
        mask=fatal_mask(x,n); mask[~mask.any(axis=1)]=True
        return np.where(mask,q,-1e9)
    def act(self, state): return int(self.q_values(state)[0].argmax())

def export_numpy(model,path):
    np.savez(path, **{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
