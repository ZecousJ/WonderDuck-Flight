"""Conforming longest-edge bisection of linear tetrahedra."""
import gmsh
import numpy as np
from numba import njit

@njit
def split(p,t,limit):
    xyz=[(q[0],q[1],q[2]) for q in p]
    mids={(0,0):0}
    cells=[(r[0],r[1],r[2],r[3]) for r in t]
    index=0
    while index<len(cells):
        row=cells[index]
        best=(limit**2,-1,-1)
        i0=j0=0
        for i in range(4):
            for j in range(i):
                lo,hi=min(row[i],row[j]),max(row[i],row[j])
                a,b=xyz[lo],xyz[hi]
                d=(a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2
                if (d,lo,hi)>best:
                    best=(d,lo,hi)
                    i0,j0=i,j
        if best[0]<=limit**2:
            index+=1
            continue
        _,u,v=best
        if (u,v) not in mids:
            a,b=xyz[u],xyz[v]
            mids[u,v]=len(xyz)
            xyz.append(((a[0]+b[0])/2,(a[1]+b[1])/2,(a[2]+b[2])/2))
        m=mids[u,v]
        left=list(row)
        left[i0]=m
        right=list(row)
        right[j0]=m
        cells[index]=(left[0],left[1],left[2],left[3])
        cells.append((right[0],right[1],right[2],right[3]))
    return np.array(xyz),np.array(cells)

def refine(p,t,h):
    p,t=split(p,t.astype(np.int64),h)
    gmsh.clear()
    model=gmsh.model
    tag=model.addDiscreteEntity(3)
    model.mesh.addNodes(3,tag,np.arange(1,len(p)+1),p.ravel())
    model.mesh.addElementsByType(tag,4,[],t.ravel()+1)
    labels,order=model.mesh.computeRenumbering('Metis')
    idx=np.empty(len(p),np.int32)
    idx[labels-1]=order-1
    return p[np.argsort(idx)],idx[t]
