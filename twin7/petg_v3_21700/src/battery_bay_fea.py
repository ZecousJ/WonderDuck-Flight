"""Full-width TET4 analysis with distributed face loads and elastic bolt shanks."""
from loadpath import (frame_bores,OUT,TMP,gmsh,component,MATERIALS,np,json,MeshTet,Basis,ElementVector,
                      ElementTetP1,lame_parameters,sym_grad,weighted_percentile,threadpool_limits)

parts={'B01':'01_saddle','B11':'11_frame_bridge','B03':'03_battery_shelf',
       'B10':'10_battery_cowl','B13':'13_rear_shell'}
cases={'drop_3g_down':('B03',2,-32.,-13.7),'braking_3g_aft':('B13',0,-121.,-13.7),
       'pitch_3g_fwd':('B03',0,-71.,13.7)}
bolts=[]
for s in (-1,1):
    bolts.extend([('B03','B01',[-50.5,32*s,49.5],[-50.5,32*s,54.9],1.25),
                  ('B11','B01',[-50,40.5*s,50.6],[-50,40.5*s,55.95],1.5),
                  ('B13','B03',[-126,45*s,18],[-113,45*s,18],1.5)])
    for z in (-18,13):bolts.append(('B03','B11',[-69.5,11*s,z],[-64.,11*s,z],1.5))
    for x in (-85,-111):bolts.append(('B03','B10',[x,s*45,33],[x,s*45,41.5],1.5))

def ports(k):
    def lands(x,y,z):
        if k=='B11':yield from frame_bores(x,y,z)
        p=np.column_stack((x,y,z))
        for i,(a,b,c,d,r) in enumerate(bolts):
            for j,point in enumerate((c,d)):
                dim=np.argmax(np.abs(np.subtract(c,d)))
                dx=p-point
                dist=np.linalg.norm(np.delete(dx,dim,axis=1),axis=1)
                if k==(a,b)[j]:
                    mask=(dist<3.15)&(abs(dx[:,dim])<1.7)
                elif k==f'rod{i}':mask=abs(dx[:,dim])<1e-5
                else:continue
                yield f'{i}_{j}',point,mask
    return lands

def run(h):
    result={key:{} for key in cases}
    def loads(k,m):
        p=m.p.T
        out=np.zeros((3*len(p),len(cases)))
        for i,(key,(name,dim,val,F)) in enumerate(cases.items()):
            if name!=k:continue
            face=m.facets[:,m.boundary_facets()].T
            tri=p[face]
            x,y,z=tri.mean(1).T
            keep=(abs(tri[:,:,dim]-val)<1e-5).all(1)&(abs(y)<38)
            keep&=((x>=-117)&(x<=-71)) if dim==2 else ((z>=-32)&(z<=36))
            a,b,c=tri[keep].transpose(1,0,2)
            area=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
            weights=np.bincount(face[keep].ravel(),weights=area.repeat(3),minlength=len(p))
            out[dim::3,i]=F*weights/weights.sum()
            result[key].update(loaded_part=parts[k],area_mm2=area.sum(),force_N=out[:,i].reshape(-1,3).sum(0).tolist())
        return out
    domains=[component(k,OUT/'cad'/(name+'.step'),'PETG',h,ports(k),loads) for k,name in parts.items()]
    for i,(_,_,a,b,r) in enumerate(bolts):
        name=f'rod{i}'
        domains.append(component(name,(a,b,r),'steel',.85,ports(name),loads))
    n=12*len(bolts)
    K=np.zeros((n,n))
    F=np.zeros((n,3))
    for c in domains:
        ids=np.concatenate([np.arange(6)+6*(2*int(a)+int(b)) for a,b in (key.split('_') for key in c['labels'])])
        c['ids']=ids
        K[np.ix_(ids,ids)]+=c['K']
        F[ids]+=c['forces']
    q=np.linalg.solve(K,F)
    stresses={k:[] for k in cases}
    volumes=[]
    for c in domains:
        name=c['name']
        data=np.load(TMP/f'new_{name}.npz')
        m=MeshTet(data['p'].T.copy(),data['t'])
        basis=Basis(m,ElementVector(ElementTetP1()),intorder=1)
        lam,mu=lame_parameters(*MATERIALS[c['mat']])
        u=data['u']@np.vstack([q[c['ids']],np.eye(3)])
        if name in parts:volumes.append(basis.dx.ravel())
        for key,v in zip(cases,u.T):
            e=sym_grad(basis.interpolate(v)).mean(-1)
            tr=np.trace(e)
            dev=e-np.eye(3)[:,:,None]*tr/3
            vm=2*mu*np.sqrt(1.5*(dev**2).sum((0,1)))
            row=result[key]
            if name in parts:stresses[key].append(vm)
            row.setdefault('parts',{})[parts.get(name,name)]=dict(peak_MPa=vm.max(),z_tension_MPa=max(0.,(lam*tr+2*mu*e[2,2]).max()),
                max_displacement_mm=np.linalg.norm(v.reshape(-1,3),axis=1).max(),peak_xyz_mm=m.p[:,m.t[:,vm.argmax()]].mean(1).tolist())
    for key,row in result.items():
        stress=np.concatenate(stresses[key])
        row.update(peak_MPa=stress.max(),p99_MPa=weighted_percentile(stress,np.concatenate(volumes),.99),
            z_tension_MPa=max(row['parts'][n]['z_tension_MPa'] for n in parts.values()),
            max_displacement_mm=max(r['max_displacement_mm'] for r in row['parts'].values()))
        row['passed']=bool(row['peak_MPa']<20 and row['p99_MPa']<10 and row['z_tension_MPa']<12 and row['max_displacement_mm']<1.5)
        print(key,row['peak_MPa'],row['max_displacement_mm'],row['z_tension_MPa'],flush=True)
    return dict(mesh_target_mm=h,domains=[{k:c[k] for k in ('name','mat','nodes','restraints','tets','longest_edge_mm','volume')} for c in domains],cases=result)

if __name__=='__main__':
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal',0)
    gmsh.option.setNumber('General.NumThreads',1)
    with threadpool_limits(limits=1):
        levels=[run(h) for h in (1.8,1.15)]
    gmsh.finalize()
    report=dict(battery_g=465,materials_E_nu={k:MATERIALS[k] for k in ('steel','PETG')},bolts=bolts,
        formulation='Full TET4, 11 only: two rear and one bottom OEM bore, free saddle cheeks, rigid bearing patches with elastic shanks. Area-weighted nodal pressure. PETG volume P99. All nodes for displacement.',
        coarse=levels[0],**levels[1])
    (OUT/'checks/battery_fea.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    assert all(r['passed'] for r in report['cases'].values())
