"""Parallel transport cross-sections with the same first normal across all poses."""
import numpy as np
from phase import functions, curves, TMP
def vertices(path):
    tangent=np.gradient(path,axis=0)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    norm=np.zeros_like(path)
    v=np.array([1.,0,0])
    for i,t in enumerate(tangent):
        v=v-(t@v)*t
        v=v/np.linalg.norm(v)
        norm[i]=v
    th=2*np.pi*np.arange(16)/16
    section=norm[:,None,:]*np.cos(th)[None,:,None]+np.cross(tangent,norm)[:,None,:]*np.sin(th)[None,:,None]
    return (path[:,None,:]+1.42*section).reshape(-1,3)
if __name__=='__main__':
    f=functions()
    table=np.array([[vertices(p) for p in curves(f(d),d)[::-1]] for d in range(-90,91,5)],dtype=np.float32)
    np.save(TMP/'flex.npy',table)
