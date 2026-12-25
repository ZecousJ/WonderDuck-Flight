"""Static unit-load screening in N, mm, MPa. Fixed clamp faces, isotropic PETG."""
import json,sys
import gmsh,numpy as np
from scipy.sparse.linalg import splu
from skfem import MeshTet, Basis, ElementTetP1, ElementVector, asm
from skfem.helpers import sym_grad
from skfem.models.elasticity import lame_parameters,linear_elasticity
from threadpoolctl import threadpool_limits
from structure import POISSON,weighted_percentile
from layout import D,Y,HUB,R
from dimensions import X
OUT=D/"petg_v3_21700"
E=1500.
def mesh(path,h):
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',0)
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        assert len(gmsh.model.getEntities(3))==1
        gmsh.option.setNumber('Mesh.MeshSizeMax',h)
        gmsh.option.setNumber('Mesh.MeshSizeMin',h*.5)
        gmsh.model.mesh.generate(3)
        tags,v,_=gmsh.model.mesh.getNodes()
        _,tet=gmsh.model.mesh.getElementsByType(4)
        lookup=np.empty(tags.max()+1,dtype=int)
        lookup[tags]=np.arange(tags.size)
        return MeshTet((v.reshape(-1,3)-[X,Y,HUB]).T.copy(),lookup[tet].reshape(-1,4).T.copy())
    finally:gmsh.finalize()
def run(path,h):
    m=mesh(path,h)
    print(path.name,h,m.nvertices,flush=True)
    b=Basis(m,ElementVector(ElementTetP1()),intorder=1)
    lam,mu=lame_parameters(E,POISSON)
    k=asm(linear_elasticity(lam,mu),b).tocsr()
    p=m.p.T
    r=np.linalg.norm(p[:,:2],axis=1)
    fixed=(r<=16.5)&((abs(p[:,2]+27.95)<1e-4)|(abs(p[:,2]+25.45)<1e-4))
    free=b.nodal_dofs[:,~fixed].T.ravel()
    solve=splu(k[free][:,free].tocsc(),permc_spec='COLAMD',diag_pivot_thresh=0.)
    face=m.facets[:,m.boundary_facets()].T
    tri=p[face]
    ctr=tri.mean(1)
    phi=np.degrees(np.arctan2(ctr[:,0],ctr[:,1]))
    rad=np.linalg.norm(ctr[:,:2],axis=1)
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
    out=dict(h_mm=h,volume_mm3=b.dx.sum(),nodes=int(m.nvertices),cases={})
    for name,angle,axial in [('centre',0,False),('end',52,False),('axial_end',52,True)]:
        a=np.radians(angle)
        select=(abs(phi-angle)<3)&((ctr[:,2]>2.5) if axial else ((rad>98.8)&(abs(ctr[:,2])<2.1)))
        w=np.bincount(face[select].ravel(),weights=area[select].repeat(3),minlength=len(p))
        force=[0.,0.,-1.] if axial else [-np.sin(a),-np.cos(a),0.]
        rhs=np.outer(w/w.sum(),force).ravel()
        u=np.zeros(b.N)
        u[free]=solve.solve(rhs[free])
        strain=sym_grad(b.interpolate(u)).mean(-1)
        dev=strain-np.eye(3)[:,:,None]*np.trace(strain)/3
        stress=2*mu*np.sqrt(1.5*(dev**2).sum((0,1)))
        deflect=u.reshape(-1,3)
        q=p+deflect
        gap=np.hypot(np.maximum(np.linalg.norm(q[:,:2],axis=1)-R,0),np.maximum(abs(q[:,2])-6,0))
        result=dict(max_mm=np.linalg.norm(deflect,axis=1).max(),work_mm=u@rhs,
                    radial_loss_mm=(r-np.linalg.norm(q[:,:2],axis=1))[r>95.45].max(),
                    node_gap_mm=gap.min(),peak_MPa=stress.max(),p99_MPa=weighted_percentile(stress,b.dx.sum(1),.99))
        out['cases'][name]={k:round(float(v),4) for k,v in result.items()}
        print(name,out['cases'][name],flush=True)
    return out

if __name__=='__main__':
    from layout import TMP
    from link import cq,cylinder
    gap=cq.importers.importStep(str(OUT/'cad/Guard-L.step')).val().distance(cylinder(X,Y,HUB-6,R,12))
    with threadpool_limits(limits=1):
        data=[run(OUT/'cad/Guard-L.step',h) for h in (1.12,.77,.56)]
    (OUT/'checks/guard.json').write_text(json.dumps(dict(clearance_mm=gap,meshes=data),indent=2,allow_nan=False))
