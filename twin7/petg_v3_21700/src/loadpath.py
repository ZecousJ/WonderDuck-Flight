"""Static condensation at rigid connector lands, mm, N, MPa."""
import gmsh, json, sys
import numpy as np
import ctypes
from scipy.sparse import tril
from scipy.sparse import coo_matrix
from skfem import MeshTet,Basis,ElementTetP1,ElementVector,asm
from skfem.models.elasticity import lame_parameters,linear_elasticity
from skfem.helpers import sym_grad
from structure import weighted_percentile
from threadpoolctl import threadpool_limits
from layout import D,TMP,Z
from dimensions import X, BASE_X, NECK, NECK_SEAT, NECK_ANCHOR
from dimensions import CLAMPS,BOLTS,CX,CZ,ANCHORS
PRELOAD=15.
OUT=D/'petg_v3_21700'
MATERIALS=dict(PETG=(1500,.35),steel=(200000,.30),carbon=(110000,.28))
CASES=dict(hover_vertical=(13,0,0),full_thrust_vertical=(25,0,0),full_thrust_fwd45=(25,45,150),full_thrust_aft45=(25,-45,-150),shock_2p5g=(32.5,0,600),landing_2p5g=(-32.5,0,-600))

def frame_bores(x,y,z,half=False):
    for cy in ([22.61] if half else [22.61,-22.62]):
        mask=(abs(np.hypot(y-cy,z-34.85)-1.65)<.01)&(x>=-41.851)&(x<=-35.279)
        yield 'ground',f'frame_rear_{cy:+.2f}',mask
    mask=(abs(np.hypot(x+32.67,y+.02)-1.7)<.01)&(z>=-41.501)&(z<=-35.019)
    yield 'ground','frame_bottom',mask

def pad_load(name,m):
    face=m.facets[:,m.boundary_facets()].T
    tri=m.p.T[face]
    keep=np.all(abs(tri[:,:,2]-49.57)<1e-5,axis=1)
    a,b,c=tri[keep].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    assert area.sum()>130
    load=np.zeros((3*m.nvertices,1))
    np.add.at(load[:,0],3*face[keep].ravel()+2,np.repeat(area/(3*area.sum()),3))
    return load

def grid(name,h,shape):
    model=gmsh.model
    gmsh.clear()
    occ=model.occ
    if isinstance(shape,tuple):
        if len(shape)==3:
            a,b,r=shape
            occ.addCylinder(*a,*(np.subtract(b,a)),r)
        elif len(shape)==4:
            x,y,z,z1=shape
            occ.addCylinder(x,y,z,0,0,z1-z,1.5)
        else:
            x,z,w,thick,lo,hi=shape
            def sq(d):return (3,occ.addBox(x-d/2,lo,z-d/2,d,hi-lo,d))
            occ.cut([sq(w)],[sq(w-2*thick)])
    else:
        v=occ.importShapes(str(shape))
        if name=='neck_ear_R':occ.mirror(v,0,1,0,0)
        if name in ('01','11','02'):
            occ.intersect(v,[(3,occ.addBox(-110,0,-60,140,100,180))])
    occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax',h)
    gmsh.option.setNumber('Mesh.MeshSizeMin',h*.35)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',0)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',12)
    if name in ('shoe','arm','ear','02'):
        for _,tag in model.getEntities(0):
            x,y,z=model.getValue(0,tag,[])
            if (name=='shoe' and (z<110 or z>140)) or (name=='arm' and (y>157 or y<85)) or name=='ear' or (name=='02' and y>55):
                model.mesh.setSize([(0,tag)],.57*h)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',0)
    model.mesh.generate(3)
    ids,xyz,_=model.mesh.getNodes()
    tags,order=model.mesh.computeRenumbering('Metis')
    lookup=np.empty(ids.max()+1,dtype=np.int32)
    lookup[tags]=order-1
    p=np.empty((len(ids),3))
    p[lookup[ids]]=xyz.reshape(-1,3)
    e=lookup[model.mesh.getElementsByType(4)[1]].reshape(-1,4)
    return MeshTet(p.T.copy(),e.T.copy())

def skew(p):
    x,y,z=p.T
    o=x*0
    return np.array([[o,z,-y],[-z,o,x],[y,-x,o]]).transpose(2,0,1)

def component(name,shape,mat,h,ports,distributed=None):
    if h=='bounded':
        from refine import refine
        cached=np.load(TMP/('new_'+name+'.npz'))
        p,t=refine(cached['p'],cached['t'].T,1.5)
        m=MeshTet(p.T.copy(),t.T.copy())
    else:
        m=grid(name,h,shape)
    p=m.p.T
    print(name,len(p),len(m.t.T),flush=True)
    basis=Basis(m,ElementVector(ElementTetP1()),intorder=1)
    lam,mu=lame_parameters(*MATERIALS[mat])
    K=asm(linear_elasticity(lam,mu),basis).tocsr()
    dofs=basis.nodal_dofs.T
    fixed=np.zeros(basis.N,bool)
    if name in ('01','11','02','tube'):
        fixed[dofs[abs(p[:,1])<1e-5,1]]=True
    restraints={}
    links=[];blocks=[];idx=[];widths=[]
    surface=np.zeros(len(p),bool)
    surface[m.boundary_nodes()]=True
    for label,c,mask in ports(*p.T):
        if label.startswith('face'):
            a=c
            nodes=surface & mask & ~fixed[dofs[:,a]]
            if nodes.sum()<3:raise ValueError((name,label,nodes.sum()))
            labels=dofs[nodes,a]
            fixed[labels]=True
            links.append(label)
            idx.append(labels)
            widths.append(1)
            blocks.append(np.ones((len(labels),1)))
            continue
        nodes=surface & mask & ~fixed[dofs].any(1)
        if nodes.sum()<3:raise ValueError((name,label,nodes.sum()))
        fixed[dofs[nodes]]=True
        if label=='ground':
            restraints[c]=int(nodes.sum())
            continue
        links.append(label)
        idx.append(dofs[nodes].ravel())
        widths.append(6)
        blocks.append(np.concatenate([np.tile(np.eye(3),(nodes.sum(),1,1)),skew(p[nodes]-c)],axis=2).reshape(-1,6))
    rows=[];cols=[];values=[]
    start=0
    for ids,width,block in zip(idx,widths,blocks):
        rows.append(np.repeat(ids,width))
        cols.append(np.tile(start+np.arange(width),len(ids)))
        values.append(block.ravel())
        start+=width
    r=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(basis.N,start)).tocsr()
    free=np.where(~fixed)[0]
    matrix=tril(K[free][:,free],format='csc')
    matrix.sort_indices()
    offsets=matrix.indptr.astype(np.int64)
    rhs=np.asfortranarray(-(K@r)[free].toarray())
    if distributed:
        loads=distributed(name,m)
        rhs=np.asfortranarray(np.column_stack((rhs,loads[free])))
    solve=ctypes.CDLL(str(TMP/'condense.dylib')).solve_free
    solve.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    status=solve(len(free),offsets.ctypes.data,matrix.indices.ctypes.data,matrix.data.ctypes.data,rhs.shape[1],rhs.ctypes.data)
    if status:raise RuntimeError((name,status))
    u=r.toarray()
    u[free]=rhs[:,:start]
    forces=None
    flexibility=None
    if distributed:
        forces=u.T@loads
        extra=np.zeros_like(loads)
        extra[free]=rhs[:,start:]
        flexibility=loads.T@extra
        u=np.column_stack((u,extra))
    reduced=(r.T@K)@u[:,:start]
    np.savez(TMP/(('fine_' if h=='bounded' else '')+'new_'+name+'.npz'),p=p,t=m.t,u=u)
    edge_max=max(np.linalg.norm(p[m.t[i]]-p[m.t[j]],axis=1).max() for i in range(4) for j in range(i))
    return dict(name=name,mat=mat,labels=links,widths=widths,K=reduced,forces=forces,flexibility=flexibility,restraints=restraints,volume=basis.dx.sum(),nodes=len(p),tets=m.nelements,longest_edge_mm=edge_max)

def model(h):
    root=OUT/'cad'
    outer=207
    def ports(k):
        def masks(x,y,z):
            rad=np.hypot(x-X,z-Z)

            for cy,half in [(12,9),(39,10),(63,7.6),(94,7.6),(126,7.6),(153,9)]:
                body='02' if cy<81 else 'arm'
                top=f'cap{CLAMPS.index(cy)}' if cy in CLAMPS else body
                for axis,coord,other in [(2,z-CZ,x-CX),(0,x-CX,z-CZ)]:
                    for sign in [-1,1]:
                        support=top if axis==2 and sign==1 else body
                        if k not in ('tube',support):continue
                        offset=0 if k=='tube' else (.15 if axis==0 else .30 if sign>0 and cy not in CLAMPS else 0)
                        area=(abs(coord-(5+offset)*sign)<.001)&(abs(y-cy)<half)&(abs(other)<4.99)
                        if axis==0:
                            yield f'face{cy}_X_{sign}',axis,area&(abs(other)<4.3)
                        else:
                            for j in (-1,1):
                                yield f'face{cy}_Z{j}_{sign}',axis,area&(other*j>=0)
            for i,(bx,by,h0,_,z0) in enumerate(ANCHORS):
                if k in ('02',['01','11'][i]):
                    upper=int(k=='02')
                    radius=np.hypot(x-bx,y-by)
                    height=[z0,h0][upper]
                    contact=[55.5,53.1][i]
                    yield f'back{i}_{upper}',[bx,by,height],((radius<3.3)&(abs(z-height)<.001))|((radius<5.3)&(abs(z-contact)<.001))
            for i,cy in enumerate(CLAMPS):
                body='02' if i==0 else 'arm'
                cap=f'cap{i}'
                if k in (body,cap):
                    upper=int(k==cap)
                    height=69.25 if upper else 55.75
                    for j,bx in enumerate(BOLTS):
                        yield f'M3_{i}{j}_{upper}',[bx,cy,height],(abs(z-height)<.001)&(np.hypot(x-bx,y-cy)<=2.82)
            if k in ('01','11'):
                for j in (0,1):
                    area=(abs(z-52.65)<.001)&(x>=-52.001)&(x<=-46)&(y>j*11)&(y<=(j+1)*11)
                    yield f'faceTongue{j}_1',2,area
                upper=int(k!='11')
                h=55.95 if upper else 50.6
                radius=np.hypot(x+50,y-40.5)
                yield 'saddle'+str(upper),[-50,40.5,h],(radius<4.3)&((abs(z-h)<.001)|(abs(z-53)<.001))
            if k=='01' or k.startswith('neck_ear'):
                a,b=NECK_ANCHOR
                face=28 if k=='01' else 37.5
                yield 'anchor'+str(int(k!='01')),[a,face,b],(abs(y-face)<.001)&(np.hypot(x-a,z-b)<3.4)
            if k.startswith('neck_ear'):
                seat=NECK_SEAT
                for label,(a,b) in NECK.items():
                    radius=np.hypot(x-a,z-b)
                    yield 'neck_'+label,[a,seat,b],(abs(y-seat)<.001)&(radius<2.05)
            if k=='01':
                yield 'slide0',[BASE_X,17,53],(np.hypot(x-BASE_X,y-17)<5.9)&((abs(z-55.5)<.01)|(abs(z-52.3)<.01))
            if k=='11':
                yield from frame_bores(x,y,z,half=True)
            if k=='02':
                yield 'slide1',[BASE_X,17,58],(np.hypot(x-BASE_X,y-17)<5.9)&((abs(z-55.5)<.01)|(abs(z-57.9)<.01))
            if k in ('02','arm'):
                for i,c in enumerate([X-10.5,X+10.5]):
                    yield 'root'+str(i)+str(int(k=='arm')),[c,75,58 if k=='arm' else 54],(np.hypot(x-c,y-75)<5)&(z<62)&(z>51)
            if k in ('ear','arm'):
                for i,c in enumerate([X-14,X+14]):
                    yield 'foot'+str(i)+str(int(k=='ear')),[c,210,75 if k=='ear' else 65],(np.hypot(x-c,y-210)<5)
            if k in ('arm','ear'):
                for i,c in enumerate([162.9,outer]):
                    if (k=='ear')!=(i==1):continue
                    yield 'race'+str(i),[X,c,Z],(abs(y-c)<2.1)&(abs(rad-4.59)<.015)
                if k=='arm':
                    yield 'servo',[X,154.92,Z],(abs(y-141.17)<.1)&(z>72)&(z<82)
            if k=='pin':
                for i,c in enumerate([162.9,outer]):
                    yield 'journal'+str(i),[X,c,Z],abs(y-c)<1.6
                yield 'drive',[X,154.92,Z],abs(y-154.92)<3.8
            if k in ('shoe','pin'):
                yield 'hub',[X,186,Z],(y>175)&(y<194)&(rad<2.1)
            if k=='shoe':
                yield 'motor',[X,190,150.5],abs(z-150.5)<.01
        return masks
    result=[]
    def add(k,shape,mat='PETG',fn=None):
        result.append(component(k,shape,mat,h,fn or ports(k),pad_load if k=='01' else None))
    for n in ['01_saddle','11_frame_bridge','02_short_beam','04_arm_esc_L','05_shoe_L'] + ['04d_outer_ear_L']:
        k={'04':'arm','05':'shoe','04d':'ear'}.get(n.split('_')[0],n[:2])
        add(k,root/(n+'.step'))
    for side in 'LR':
        add('neck_ear_'+side,root/f'neck_ear_{side}.step')
    a,b=NECK_ANCHOR
    add('anchor',((a,28,b),(a,37.5,b),1.5),'steel',
        lambda x,y,z:[('anchor'+str(i),[a,f,b],abs(y-f)<.01) for i,f in enumerate([28,37.5])])
    add('pin',root/'pin_L.step','steel')
    add('tube',(CX,CZ,10,1.5,0,164),'carbon')
    bolts=[(f'back{i}_',x,y,a,b) for i,(x,y,b,_,a) in enumerate(ANCHORS)]
    for i,y in enumerate(CLAMPS):
        add(f'cap{i}',root/f'cap{i}_L.step')
        for j,x in enumerate(BOLTS):
            bolts.append((f'M3_{i}{j}_',x,y,55.75,69.25))
    for key,c,y,a,b in bolts+[('saddle',-50,40.5,50.6,55.95),('slide',BASE_X,17,53,58),('root0',X-10.5,75,54,58),('root1',X+10.5,75,54,58),('foot0',X-14,210,65,75),('foot1',X+14,210,65,75)]:
        add(key,(c,y,a,b),'steel',lambda x,yv,z:[(key+str(i),[c,y,f],abs(z-f)<.01) for i,f in enumerate([a,b])])
    return result

def solve(components,load,padded=False):
    force,angle,moment=load
    a=np.radians(angle)
    R=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    keys={}
    def index(k,i,part=None):
        if k.startswith('face'):k+=('tube' if part in ('tube','01') else 'seat')
        if k.startswith('journal') and (i in [0,2] or i==1 and k=='journal0'):k='race'+k[-1]
        if k=='drive' and i==4:k='servo'
        return keys.setdefault((k,i),len(keys))
    for c in components:
        c['idx']=[index(k,i,c['name']) for k,w in zip(c['labels'],c['widths']) for i in range(w)]
    K=np.zeros((len(keys),)*2)
    f=np.zeros(len(keys))
    for c in components:
        T=np.eye(len(c['idx']))
        if c['name']=='shoe':
            for i in range(0,len(T),3):T[i:i+3,i:i+3]=R.T
        c['T']=T
        K[np.ix_(c['idx'],c['idx'])]+=T.T@c['K']@T
    # Introduce an axial closure DOF at each screw head. Hold the fitted
    # closures fixed for the subsequent external load increment.
    screws=[c for c in components if c['name'].startswith('M3_')]
    aug=np.zeros((len(keys)+len(screws),)*2)
    aug[:len(keys),:len(keys)]=K
    for j,c in enumerate(screws,len(keys)):
        aug[j,c['idx']]=aug[c['idx'],j]=c['K'][8]
        aug[j,j]=c['K'][8,8]
        c['closure']=j
    faces=[key[:-4] for key,i in keys if key.startswith('face') and key.endswith('tube')]
    gap=np.zeros((len(faces),len(aug)))
    for row,key in zip(gap,faces):
        sign=int(key.split('_')[-1])
        row[keys[key+'seat',0]]=sign
        row[keys[key+'tube',0]]=-sign

    saddle=next(c for c in components if c['name']=='01')
    if padded:
        direction=np.zeros(len(aug))
        direction[saddle['idx']]=saddle['forces'][:,0]
        gap=np.vstack([gap,direction])
        faces.append('pad')
    compliance=np.zeros(len(faces))
    if padded:compliance[-1]=saddle['flexibility'][0,0]

    initial=np.zeros(len(faces))
    for i,key in enumerate(faces):
        if '_X_' in key:initial[i]=.15
        if '_Z' in key and key.endswith('_1') and int(key.split('_')[0][4:]) not in CLAMPS:initial[i]=.3
    locked=[i for (name,axis),i in keys.items() if name.startswith('neck_') and axis<3]

    def contact(A,rhs):
        if locked:
            A=A.copy()
            A[locked,:]=0
            A[:,locked]=0
            A[locked,locked]=1
            rhs[locked]=0
        g=gap[:,:len(A)]
        active=initial==0
        # With both tube sidewalls open its rigid X translation is free.
        side=np.array(['_X_' in key for key in faces])
        for _ in range(2*len(g)):
            C=g[active]
            system=np.block([[A,-C.T],[C,np.diag(compliance[active])]])
            if not any(active&side):
                i=keys[faces[np.flatnonzero(side)[0]]+'tube',0]
                system[i,i]+=1
            state=np.linalg.solve(system,np.r_[rhs,-initial[active]])
            q=state[:len(A)]
            reaction=np.zeros(len(g))
            reaction[active]=state[len(A):]
            clearance=initial+g@q+compliance*reaction
            if clearance.min() < -1e-8:active[clearance.argmin()]=True
            elif reaction.min() < -1e-7:active[reaction.argmin()]=False
            else:return q,dict(zip(faces,reaction.tolist()))
        raise ValueError('clamp contact did not equilibrate')
    pre,_=contact(aug,np.r_[f,np.full(len(screws),PRELOAD)])
    f[index('motor',0)]=force*np.sin(a)
    f[index('motor',2)]=force*np.cos(a)
    f[index('motor',4)]=moment
    q,pressure=contact(K,f-aug[:len(K),len(K):]@pre[len(K):])
    for c in components:
        u=c['T']@q[c['idx']]
        if 'closure' in c:u[8]+=pre[c['closure']]
        if c is saddle:u=np.r_[u,pressure.get('pad',0.)]
        c.setdefault('states',[]).append(u)
    shaft=next(c for c in components if c['name']=='pin')
    rx=(shaft['K']@shaft['states'][-1]).reshape(-1,6)
    opening=float(saddle['forces'][:,0]@q[saddle['idx']]+saddle['flexibility'][0,0]*pressure.get('pad',0.))
    residual=K@q-f+aug[:len(K),len(K):]@pre[len(K):]
    shear={label:float(np.linalg.norm([residual[keys['neck_'+label,i]] for i in (0,2)])) for label in NECK} if locked else {}
    return dict(m2_shear_N_per_side=shear,pad_opening_mm=opening,contact_compression_N=pressure,bearing_N=np.linalg.norm(rx[:2,:3],axis=1).tolist(),bearing_xyz_N=rx[:2,:3].tolist(),work_Nmm=f@q)

def run(h):
    components=model(h)
    cases={}
    active_cases={c['name']:[] for c in components}
    for prefix in ('','pad_','neck_L_','neck_R_'):
        active=[c for c in components if c['name'] not in ('anchor','neck_ear_L','neck_ear_R') or
                (prefix.startswith('neck_') and c['name'] in ('anchor','neck_ear_'+prefix[-2]))]
        for key,load in CASES.items():
            cases[prefix+key]=solve(active,load,prefix=='pad_')
            for c in active:active_cases[c['name']].append(prefix+key)
    stresses={k:[] for k in cases}
    weights={k:[] for k in cases}
    for c in components:
        k=c['name']
        print('stress',k,flush=True)
        data=np.load(TMP/(('fine_' if h=='bounded' else '')+'new_'+k+'.npz'))
        m=MeshTet(data['p'].T.copy(),data['t'])
        b=Basis(m,ElementVector(ElementTetP1()),intorder=1)
        lam,mu=lame_parameters(*MATERIALS[c['mat']])
        displacements=data['u']@np.array(c['states']).T
        selected=active_cases[k]
        for key,u in zip(selected,displacements.T,strict=True):
            if c['mat']=='PETG':weights[key].append(b.dx.ravel())
            row=cases[key]
            row['max_displacement_mm']=max(row.get('max_displacement_mm',0),np.linalg.norm(u.reshape(-1,3),axis=1).max())
            strain=sym_grad(b.interpolate(u)).mean(-1)
            tr=np.trace(strain)
            dev=strain-np.eye(3)[:,:,None]*tr/3
            stress=2*mu*np.sqrt(1.5*(dev**2).sum((0,1)))
            if c['mat']=='PETG':stresses[key].append(stress)
            axis={'arm':0,'shoe':1,'ear':1,'neck_ear_L':1,'neck_ear_R':1}.get(k,2)
            row.setdefault('parts',{})[k]=dict(peak_MPa=stress.max(),p99_MPa=weighted_percentile(stress,b.dx.ravel(),.99),
                normal_tension_MPa=max(0.,(lam*tr+2*mu*strain[axis,axis]).max()),peak_xyz=m.p[:,m.t[:,stress.argmax()]].mean(1).tolist())
            if k=='shoe':
                face=abs(m.p[2]-150.5)<.01
                row['motor_mm']=np.linalg.norm(u.reshape(-1,3)[face],axis=1).max()
    for key,row in cases.items():
        s=np.concatenate(stresses[key])
        row['peak_MPa']=s.max()
        row['p99_MPa']=weighted_percentile(s,np.concatenate(weights[key]),.99)
        row['layer_MPa']=max(row['parts'][c['name']]['normal_tension_MPa'] for c in components if c['mat']=='PETG' and c['name'] in row['parts'])
        row['XY_SF']=42.8/s.max()
        row['Z_SF']=16/row['layer_MPa']
        print(key,row['motor_mm'],s.max(),row['p99_MPa'],row['bearing_N'],flush=True)
    if h=='bounded':assert max(c['longest_edge_mm'] for c in components)<=1.500001
    padded={k:cases.pop('pad_'+k) for k in CASES}
    sides={t:{k:cases.pop('neck_'+t+'_'+k) for k in CASES} for t in 'LR'}
    worst={k:max((sides[t][k] for t in 'LR'),key=lambda c:c['layer_MPa']) for k in CASES}
    return dict(with_neck=worst,installed_sides=sides,with_pad=padded,mesh_size_max_mm=1.5 if h=='bounded' else h,longest_edge_bisection=h=='bounded',domains=[{k:v for k,v in c.items() if k in ('name','mat','restraints','volume','nodes','tets','longest_edge_mm')} for c in components],cases=cases)

if __name__=='__main__':
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal',0)
    gmsh.option.setNumber('General.NumThreads',1)
    with threadpool_limits(limits=1):
        for h in (2.2,1.5,'bounded'):
            name='v2'+str(h)
            if len(sys.argv)>1 and name not in sys.argv[1:]:continue
            result=run(h)
            (TMP/(name+'.json')).write_text(json.dumps(result,indent=2))
    gmsh.finalize()
