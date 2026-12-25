"""Triangle clearance in the installed HOME frame, in mm."""
from scene import Scene,FILE,OEM,TRUNK,OUT,tm,np,json
from head import frames,src,body,CollisionManager,Rotation
from itertools import product
from electrical import LEAD,FC_PLUG,RK_PLUG

def hips(s,obstacles,oem):
    results={}
    for side in ('left','right'):
        chain=[b for b in src['bodies'] if b['name'].startswith(side+'_hip_')]
        assert [b['name'].split('_')[-1] for b in chain]==['yaw','roll','pitch']
        moving=CollisionManager()
        grid=[]
        envelope={}
        ancestors=[]
        for b in chain:
            n=b['name']
            meshes=[tm.Trimesh(*s.geometry(k),process=False) for k,g in s.objects()
                    if k.startswith(('p_'+n+'_','visual_'+n+'_'))]
            m=tm.util.concatenate(meshes)
            distance,nearest=obstacles.min_distance_single(m,return_name=True)
            ancestors.append((frames[n][:3,3],frames[n][:3,:3]@b['joint']['axis']))
            # Bound a sequence of rigid rotations by the sum of their chord lengths.
            radii=[np.linalg.norm(np.cross(m.vertices-p,axis),axis=1).max() for p,axis in ancestors]
            angle=2*np.degrees(np.arcsin(min(1,max(distance-.6,0)/(2*sum(radii)))))
            envelope[n]=dict(home_gap_mm=distance,nearest=nearest,radii_mm=radii,delta_deg=np.floor(10*angle)/10)
            moving.add_object(n,m.apply_transform(np.linalg.inv(frames[n])))
            lo,hi=np.degrees(b['joint']['range'])
            grid.append(np.unique(np.r_[np.arange(np.ceil(lo/10)*10,hi,10),round(lo,5),round(hi,5)]))
        hits={}
        blocked=[]
        wire_hits={}
        all_hv_hits={}
        for b in chain:moving.set_transform(b['name'],frames[b['name']])
        home=sorted(moving.in_collision_other(obstacles,return_names=True)[1])
        for angles in product(*grid):
            T=np.eye(4)
            for b,a in zip(chain,angles):
                delta=np.eye(4)
                delta[:3,3]=np.array(b['pos'])*1000
                delta[:3,:3]=Rotation.from_rotvec(np.radians(a)*np.array(b['joint']['axis'])).as_matrix()
                T=T@delta
                moving.set_transform(b['name'],T)
            pairs=moving.in_collision_other(obstacles,return_names=True)[1]
            if not pairs:continue
            for a,b in pairs:
                if b.split()[0] in ('RaP','RaG','LaP','LaG','LbP','LbG','RbP','RbG'):
                    all_hv_hits.setdefault(a+' / '+b,[]).append(angles)
            interference=moving.in_collision_other(oem,return_names=True)[1]
            if any(a.endswith('_pitch') for a,b in interference):
                blocked.append(dict(angles=angles,pairs=sorted(pairs),stock=sorted(interference)))
                continue
            for pair in sorted(pairs):
                group=wire_hits if ' → ' in pair[1] else hits
                group.setdefault(' / '.join(pair),[]).append(angles)
        results[side]=dict(grid_deg=[g.tolist() for g in grid],poses=int(np.prod([len(g) for g in grid])),
            home_hits=home,hits=hits,wire_hits=wire_hits,all_hv_hits=all_hv_hits,also_intersects_stock=blocked,
            home_clearance=envelope,home_delta_deg=min(q['delta_deg'] for q in envelope.values()))
        print(side,home,{k:len(v) for k,v in hits.items()},len(blocked),flush=True)
    return results

def rear_envelope(scene):
    from walls import cast
    tray=tm.Trimesh(*scene.geometry('p_trunk_base_07'),process=False)
    results={}
    for label,sign,cy in [('L',1,22.61),('R',-1,22.62)]:
        z=34.85
        radius=1.65+2.4
        sections=[]
        for x in (-59,-58.5,-58,-57,-55,-50,-45,-41.84,-40,-38,-36,-35.3):
            cross=sorted(sign*h for _,h,_ in cast(tray,1,[[x,z]]) if 15<sign*h<cy)
            if cross:sections.append(dict(x_mm=x,edge_abs_y_mm=max(cross),available_inner_mm=cy-1.65-max(cross)))
        depth=sorted(h for _,h,_ in cast(tray,0,[[sign*(cy-radius+.01),z]]))
        ring=tm.creation.cylinder(radius=radius,segment=[[-41.85,sign*cy,z],[-35.28,sign*cy,z]],sections=180)
        gauge=CollisionManager()
        gauge.add_object('tray',tray)
        results[label]=dict(ring_radius_mm=radius,sections=sections,full_ring_hits_tray=bool(gauge.in_collision_single(ring)),
            tray_rear_x_mm=min(depth),stock_shank_mm=12,seat_x_mm=-41.85,thread_entry_x_mm=-35.28,
            reach_from_behind_tray_mm=-35.28-min(depth))
    return results

def run():
    s=Scene(FILE)
    original=Scene(OEM)
    names={k for k,g in original.objects() if k.startswith(TRUNK)}
    assert names=={k for k,g in s.objects() if k.startswith(TRUNK)}
    assert not any(k.startswith(('oem_','seat_','01_shoulder')) for k,g in s.objects())
    oem=CollisionManager()
    source={}
    for n in sorted(names):
        v,f=s.geometry(n)
        p,t=original.geometry(n)
        if n=='visual_trunk_base_15':
            from neck import stock_hardware
            retained=stock_hardware(p,t)[0]
            p,t=retained.vertices,retained.faces
        assert np.array_equal(t,f) and abs(p-v).max()<.0001
        source[n]=dict(vertices=len(v),triangles=len(f),bounds_mm=[v.min(0).tolist(),v.max(0).tolist()])
        oem.add_object(n,tm.Trimesh(v,f,process=False))
    del original
    insert=CollisionManager()
    robot=CollisionManager()
    for n,g in s.objects():
        if n.startswith(('p_','visual_')):
            robot.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
        if n.startswith(('01_saddle','02_short_beam','03_battery_shelf','10_battery_cowl','11_frame_bridge',
                         'fixing_shelf_','fixing_saddle_','fixing_beam_','nut_beam_','nut_shelf_','nut_saddle_','nut_front_')):
            insert.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
    usb={}
    for n in (LEAD,FC_PLUG,RK_PLUG):
        m=tm.Trimesh(*s.geometry(n),process=False)
        d,nearest=robot.min_distance_single(m,return_name=True)
        usb[n]=dict(home_gap_mm=d,nearest=nearest)
        assert d>0,(n,nearest)
    from test_fit import part
    for k in json.loads((OUT/'checks/assembly.json').read_text())['updated']:
        if k.startswith(('back_','fixing_bay_','nut_bay_','fixing_battery_cap_','nut_battery_cap_')):
            insert.add_object(k,part(k))
    obstacles=CollisionManager()
    tools=CollisionManager()
    for n,p,d in [('bottom',[-32.67,-.02,-43.6],[0,0,-1]),
                  ('rear_L',[-43.95,22.61,34.85],[-1,0,0]),('rear_R',[-43.95,-22.62,34.85],[-1,0,0])]:
        tool=tm.creation.cylinder(radius=2.5,segment=[p,p+95*np.array(d)],sections=64)
        tools.add_object(n,tool)
    tool_hits=sorted(tools.in_collision_other(insert,return_names=True)[1])
    insertion_hits={}
    for x in np.arange(0,90.01,.25):
        tr=np.eye(4)
        tr[0,3]=-x
        for n in insert._objs:insert.set_transform(n,tr)
        for pair in insert.in_collision_other(robot,return_names=True)[1]:
            insertion_hits.setdefault(' / '.join(pair),[]).append(x)
    for n in insert._objs:insert.set_transform(n,np.eye(4))
    print('rear insertion',list(insertion_hits),flush=True)
    hits={};threads={};gaps={};checked=0
    for n,g in s.objects():
        if n.startswith(('p_','visual_')) or body(n,g):continue
        if not s.value(s.mesh(n),'Mesh','totpoly','i'):continue
        v,f=s.geometry(n)
        m=tm.Trimesh(v,f,process=False)
        lo,hi=v.min(0),v.max(0)
        if lo[2]<100 and hi[0]>-140 and hi[1]>-140 and lo[1]<140:obstacles.add_object(n,m)
        checked+=1
        if (lo>[28,35,50]).any() or (hi<[-61,-35,-37]).any():
            if not n.startswith(('01_saddle','02_short','03_battery','11_frame')):continue
        d,nearest=oem.min_distance_single(m,return_name=True)
        gaps[n]=[d,nearest]
        if d>0:continue
        _,objects,contacts=oem.in_collision_single(m,return_names=True,return_data=True)
        for k in objects:
            pts=np.array([c.point for c in contacts if k in c.names])
            axis=2 if n.endswith('bottom') else 0
            key=n+' / '+k
            # The OEM ST3 thread engages its mating bore inside the metal frame.
            if n.startswith('fixing_frame_') and k.endswith(('_07','_09')) and pts[:,axis].min()>=(-35.02 if axis==2 else -35.28):
                threads[key]=[pts.min(0).tolist(),pts.max(0).tolist()]
            elif n.startswith('fixing_neck_') and k=='p_trunk_base_10':threads[key]=[pts.min(0).tolist(),pts.max(0).tolist()]
            else:hits[key]=[pts.min(0).tolist(),pts.max(0).tolist()]
    from audit import solid
    from parts import hole,mesh
    bridge=solid('11_frame_bridge')
    lands=[hole((-40.2,cy,34.85),(1,0,0),6,4.201) for cy in (22.61,-22.62)]
    lands.append(hole((-32.67,-.02,-37.35),(0,0,1),3,3.501))
    free=mesh(bridge.cut(*lands),'free_bridge')
    gaps['11_outside_mounting_lands']=oem.min_distance_single(free,return_name=True)
    tray='p_trunk_base_07'
    oem.remove_object(tray)
    gaps['11_other_oem']=oem.min_distance_single(free,return_name=True)
    oem.add_object(tray,tm.Trimesh(*s.geometry(tray),process=False))
    pads={}
    shell=CollisionManager()
    for n in ('p_trunk_base_02','p_trunk_base_03'):
        shell.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
    v,f=s.geometry('01_saddle')
    for side,sign in [('left',1),('right',-1)]:
        for key,axis,value in [('top',2,49.57),('side',1,34.17*sign)]:
            faces=f[(np.abs(v[f,axis]-value)<.0001).all(1)&(v[f,1].mean(1)*sign>0)]
            pads[side+'_'+key]=shell.min_distance_single(tm.Trimesh(v,faces,process=False))
    for n in names:
        for tool in tools.in_collision_single(tm.Trimesh(*s.geometry(n),process=False),return_names=True)[1]:tool_hits.append([tool,n])
    print('trunk',hits,threads,tool_hits,gaps,flush=True)
    hip=hips(s,obstacles,oem)
    from neck import evaluate
    report=dict(upper_ST3_envelope=rear_envelope(s),usb_c=usb,neck_study=evaluate(s,insert),source='edf-studio/WonderDuck-70.blend',trunk=source,checked=checked,hits=hits,
        method='Blender triangle readback and FCL. HOME plus independent hip yaw, roll, pitch grids in degrees. Stock intersections of the moving hip pitch link recorded separately. Wire hits use unflexed routing.',
        pad_clearance_mm=pads,thread_engagement_mm=threads,nearby_gaps_mm=gaps,hips=hip,
        insertion=dict(direction='+X',travel_mm=90,step_mm=.25,parts=sorted(insert._objs),hits=insertion_hits),
        tool_access=dict(stage='01 + 11 + 02 + empty 03 + 10, before battery insertion',driver_mm=[5,95],hits=tool_hits))
    (OUT/'checks/oem.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    assert not insertion_hits and not hits and not tool_hits and .6<=gaps['01_saddle'][0]<=1
    assert gaps['11_other_oem'][0]>=.6
    assert .22<=gaps['11_outside_mounting_lands'][0]<=.28 and gaps['11_outside_mounting_lands'][1]==tray
    assert all(.6<=d<=1 for d in pads.values())
    assert not any(r['home_hits'] or r['hits'] or r['all_hv_hits'] for r in hip.values())

if __name__=='__main__':run()
