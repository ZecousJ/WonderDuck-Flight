"""Check the installed 221-413 channels, moving lever envelopes and socket access."""
from audit import solid
from scene import Scene,FILE,OUT,tm,np,json,part
from dimensions import WAGO,WAGO_POST_X,WAGO_GRAMS
from trimesh.collision import CollisionManager
from parts import cq

def stop(shape,p,d):
    ray=cq.Edge.makeLine(p,np.add(p,np.multiply(d,4)).tolist())
    return min(v.Center().sub(cq.Vector(p)).Length for v in shape.intersect(ray).Vertices() if v.Center().sub(cq.Vector(p)).Length>1e-6)

def fit(tray,bar,body):
    lo,hi=body.bounds
    x,y,z=body.bounds.mean(0)
    gaps={'-X':stop(tray,(lo[0],y,z),(-1,0,0)),
          '+X':stop(tray,(hi[0],y,z),(1,0,0)),
          '+Y':stop(tray,(x+3,hi[1],z),(0,1,0)),
          '-Y':stop(bar,(x,lo[1],lo[2]+1),(0,-1,0)),
          '-Z':stop(tray,(x,y-4,lo[2]+.1),(0,0,-1))-.1}
    lips=[stop(tray,(u,y,hi[2]),(0,0,1)) for u in (lo[0]+.175,hi[0]-.175)]
    gaps['+Z']=min(lips)
    assert abs(gaps['-Z'])<.001 and all(.25<=v<=.35 for k,v in gaps.items() if k!='-Z') and max(lips)<=.35,gaps
    return dict(body_bounds_mm=body.bounds.round(4).tolist(),stop_clearance_mm={k:round(abs(v),4) for k,v in gaps.items()},
                shoulder_clearances_mm=np.round(lips,4).tolist())

def capture(printed,body):
    def contacts(offset):
        transform=tm.transformations.translation_matrix(offset)
        return printed.in_collision_single(body,transform=transform,return_names=True)[1]
    assert not contacts([0,0,.01])
    stops={}
    for axis,vector in zip('XYZ',np.eye(3)):
        for sign,d in [('-',-1),('+',1)]:
            direction=sign+axis
            target='wago_retainer' if direction=='-Y' else '03_battery_shelf'
            hits=contacts(vector*d*.6+[0,0,.01])
            assert target in hits,(direction,hits)
            stops[direction]=target
    return stops

def sweep(lever,obstacles):
    lo,hi=lever.bounds
    pivot=[0,hi[1]-.82,lo[2]+.78]
    box=tm.creation.box(hi-lo+[.6,0,0]).apply_translation((hi+lo)/2)
    radius=np.linalg.norm(box.vertices[:,1:]-pivot[1:],axis=1).max()
    chord=2*radius*np.sin(np.deg2rad(.03125))
    def check(deg,offset):
        transform=tm.transformations.rotation_matrix(-np.deg2rad(deg),[1,0,0],pivot)
        transform[1:3,3]+=offset
        return (*obstacles.min_distance_single(box,transform,return_name=True),deg)
    best=min(check(deg,offset) for deg in np.arange(0,90.01,.125) for offset in (0,.3))
    gap,name,deg=best
    open_gap=check(90,.3)[0]
    assert gap-chord>=.35,(lo,hi,best)
    return dict(x_mm=round(float(lo[0]+hi[0])/2,3),axis_yz_mm=np.round(pivot[1:],3).tolist(),
                float_yz_open_gap_mm=round(open_gap,4),nearest=name,angle_deg=deg,sample_gap_mm=round(gap,4),continuous_lower_bound_mm=round(gap-chord,4))

def run():
    s=Scene(FILE)
    tray,bar=map(solid,('03_battery_shelf','wago_retainer'))
    printed=CollisionManager()
    for name in ('03_battery_shelf','wago_retainer'):
        printed.add_object(name,tm.load_mesh(OUT/'stl'/(name+'.stl')))
    obstacles=CollisionManager()
    hardware=CollisionManager()
    access=CollisionManager()
    wires=[]
    units={k:{} for k in WAGO}
    for n,g in s.objects():
        if not s.value(s.mesh(n),'Mesh','totpoly','i'):continue
        v,f=s.geometry(n)
        if (v.max(0)<[-134,-173,-16]).any() or (v.min(0)>[-80,-46,40]).any():continue
        mesh=tm.Trimesh(v,f,process=False)
        if g.startswith('Harness • WAGO'):
            units[g[-1]][n]=mesh
        else:
            obstacles.add_object(n,mesh)
        if n in ('03_battery_shelf','wago_retainer','fixing_bay_group_R','nut_bay_group_R'):
            hardware.add_object(n,mesh)
            if n in ('03_battery_shelf','wago_retainer'):
                assert np.allclose(mesh.bounds,part(n).bounds,atol=.0001)
        if n!='fixing_bay_group_R':access.add_object(n,mesh)
        if g.startswith(('Wire • Distribution','Wire • FC supply','Wire • PWM return')):
            wires.append((n,mesh))
    for name in json.loads((OUT/'checks/assembly.json').read_text())['updated']:
        if name.startswith(('fixing_battery_cap_R','fixing_skid_R','fixing_bay_-11_')):
            access.add_object(name,part(name))
    wire_gaps={n:round(hardware.min_distance_single(m),4) for n,m in wires}
    assert len(wires)==10 and min(wire_gaps.values())>0,wire_gaps
    drivers=[]
    for i in range(2):
        screw=solid(f'fixing_wago_{i}').BoundingBox()
        x,z=screw.center.x,screw.center.z
        end=screw.ymin-.01
        tool=tm.creation.cylinder(radius=3.05,segment=[[x,end,z],[x,end-95,z]],sections=64)
        gap,nearest=access.min_distance_single(tool,return_name=True)
        assert gap>0 and abs(x-WAGO_POST_X)<.001
        drivers.append(dict(axis_xz_mm=[round(x,3),round(z,3)],clearance_mm=round(gap,4),nearest=nearest))
    cells={}
    for key,items in units.items():
        body,=[m for n,m in items.items() if n.startswith('221 • body')]
        cell=cells[key]=fit(tray,bar,body)
        cell["stl_stops"]=capture(printed,body)
        others=[]
        for k,group in units.items():
            if k!=key:
                for n,m in group.items():
                    obstacles.add_object(n,m)
                    others.append(n)
        levers=[]
        entries=[]
        for n,m in items.items():
            if n.startswith('221 • lever'):
                ribs=[q for r,q in items.items() if r.startswith('lever • rib') and abs(q.bounds.mean(0)[0]-m.bounds.mean(0)[0])<.1]
                assert len(ribs)==4
                levers.append(sweep(tm.util.concatenate([m,*ribs]),obstacles))
            if n.startswith('221 • wire entry'):
                x,y,z=m.bounds.mean(0)
                gauge=tm.creation.cylinder(radius=m.extents[0]/2,segment=[[x,y,z],[x,-80,z]],sections=64)
                gap=hardware.min_distance_single(gauge)
                assert gap>0,(key,n)
                entries.append(round(gap,4))
        for n in others:obstacles.remove_object(n)
        assert len(levers)==len(entries)==3
        cell.update(levers=levers,port_to_holder_mm=entries)
    # One rail carries both terminals and the entire bar mass at its free end.
    force=(2*WAGO_GRAMS+bar.Volume()*.00127)*.001*3*9.81
    span=bar.BoundingBox().xmax-WAGO_POST_X
    depth=bar.BoundingBox().ylen
    inertia=3.45*depth**3/12
    stress=force*span*depth/(2*inertia)
    tip=force*span**3/(3*1500*inertia)
    assert stress<18 and tip<.3
    webs=[]
    for height in (-8,16):
        x=-102.6
        webs.append(sum(stop(tray,(x,-58,height),(sign,0,0)) for sign in (-1,1)))
    installed=json.loads((OUT/'checks/installation.json').read_text())
    nuts={k:v['intersection_mm3'] for k,v in installed['nuts'].items() if k.startswith('nut_wago_')}
    assert min(webs)>=1.8 and len(nuts)==2 and not any(nuts.values())
    result=dict(web_mm=webs,nut_install_mm3=nuts,cells=cells,wire_gap_mm=wire_gaps,stl_probe_mm=dict(seat_lift=.01,translation=.6),lock={'-Z':'tray','+Z':'two shoulder lips','-X/+X':'side walls','+Y':'back wall','-Y':'bolted lower edge'},
        sweep=dict(range_deg=[0,90],step_deg=.125,lateral_travel_mm=[-.3,.3],yz_offsets_mm=[[0,0],[.3,.3]],samples=24*721,hits=[],
            method='Blender lever and four ribs enclosed together, expanded along X over the entire lateral float. X axis through rear round end. Subtract maximum half-step travel from FCL distance.'),
        driver=dict(from_side='-Y',diameter_mm=6.1,length_mm=95,tools=drivers,hits=[]),
        retainer_3g=dict(model='Fixed cantilever, two connectors plus entire retainer as end load toward -Y',span_mm=span,
            end_load_N=force,section_mm=[3.45,round(depth,3)],E_MPa=1500,bending_MPa=stress,tip_mm=tip,passed=True))
    (OUT/'checks/wago_holder.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print('WAGO',min(l['continuous_lower_bound_mm'] for c in cells.values() for l in c['levers']),drivers,flush=True)

if __name__=='__main__':run()
