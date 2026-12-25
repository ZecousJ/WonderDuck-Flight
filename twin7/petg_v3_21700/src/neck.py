"""Installed front constraints, measured in the original robot coordinates."""
from head import tm,body,kinematics,home_angles,CollisionManager
from dimensions import NECK
from walls import cast
import numpy as np

def stock_hardware(v,f):
    keep=[];removed=[];hub=None
    for m in tm.Trimesh(v,f).split(only_watertight=False):
        x,y,z=m.bounds.mean(0)
        if any(np.hypot(x-a,z-c)<.1 for a,c in NECK.values()):
            removed.append(m.bounds.round(4).tolist())
        else:
            if np.hypot(x-19.965,z-39.63)<.1:hub=m
            keep.append(m)
    assert len(removed)==4 and hub is not None
    return tm.util.concatenate(keep),removed,hub

def bore_sections(ear,sign):
    sections={}
    for label,(a,b) in NECK.items():
        rings=[]
        for depth in (.5,2.,4.2):
            y=sign*(min(ear.vertices[:,1]*sign)+depth)
            edges=tm.intersections.mesh_plane(ear,[0,1,0],[0,y,0])[:,:,[0,2]]
            rel=edges-[a,b]
            bore=(abs(np.linalg.norm(rel,axis=2)-1.15)<.003).all(1)
            cuts=rel[bore]
            angles=np.arctan2(cuts[:,:,1],cuts[:,:,0])
            sweep=np.angle(np.exp(1j*np.diff(angles,axis=1)))
            # Unordered triangles can reverse the cut. Count the total arc and both ends at each vertex.
            _,counts=np.unique(cuts.reshape(-1,2).round(4),axis=0,return_counts=True)
            closed=bool(np.all(counts==2) and abs(abs(sweep).sum()-2*np.pi)<.001)
            segments=rel[~bore]
            delta=segments[:,1]-segments[:,0]
            f=np.clip(-np.sum(segments[:,0]*delta,axis=1)/np.sum(delta*delta,axis=1),0,1)
            gap=np.linalg.norm(segments[:,0]+f[:,None]*delta,axis=1).min()-1.15
            rings.append(dict(y_mm=y,closed=closed,nearest_ligament_mm=round(gap,4)))
        sections[label]=rings
    return sections

def pitch_parts(scene):
    pieces=tm.Trimesh(*scene.geometry('p_head_pitch_01')).split(only_watertight=False)
    horn,=[a for a in pieces if a.bounds[1,1]<-15.3]
    return horn,tm.util.concatenate([a for a in pieces if a is not horn])

def evaluate(scene,installed):
    from scene import Scene,OEM
    original=Scene(OEM)
    _,removed,hub=stock_hardware(*original.geometry('visual_trunk_base_15'))
    bracket,boss=sorted(tm.Trimesh(*original.geometry('p_trunk_base_10')).split(only_watertight=False),key=lambda m:-m.extents[1])[:2]
    def envelope(m):
        return dict(axis_xz_mm=[20,39.62],bounds_mm=m.bounds.round(4).tolist(),
                    radius_mm=round(np.linalg.norm(m.vertices[:,[0,2]]-[20,39.62],axis=1).max(),4))
    del original
    robot,moving,addition,tools=[CollisionManager() for _ in range(4)]
    links={}
    shafts={}
    pitch=CollisionManager()
    for n,g in scene.objects():
        if not n.startswith(('p_','visual_')):continue
        m=tm.Trimesh(*scene.geometry(n),process=False)
        if n=='p_head_pitch_01':
            horn,m=pitch_parts(scene)
            robot.add_object('pitch_stationary_horn',horn)
            pitch.add_object(n,m)
        robot.add_object(n,m)
        if body(n,g):
            links[n]=body(n,g)
            moving.add_object(n,m)
    sections={}
    screws={};gaps={};holes={};collisions={}
    for t,sign in [('L',1),('R',-1)]:
        key='neck_ear_'+t
        ear=tm.Trimesh(*scene.geometry(key),process=False)
        sections[t]=bore_sections(ear,sign)
        addition.add_object(key,ear)
        inner=min(ear.vertices[:,1]*sign)
        gaps[t]=round(inner-max(sign*bracket.vertices[:,1]),4)
        for travel in np.arange(0,90.01,.25):
            tr=tm.transformations.translation_matrix([0,sign*travel,0])
            hits=robot.in_collision_single(ear,tr,return_names=True)[1]
            if travel:
                hits|=installed.in_collision_single(ear,tr,return_names=True)[1]
            for n in hits:collisions.setdefault(key+' / '+n,[]).append(travel)
        for name in ['nut_front_'+t,'fixing_front_'+t,*[f'fixing_neck_{t}_{k}' for k in NECK]]:
            m=tm.Trimesh(*scene.geometry(name),process=False)
            addition.add_object(name,m)
            if name.startswith('nut_'):continue
            x,_,z=m.bounds.mean(0)
            near,far=sorted(abs(m.bounds[:,1]))
            if name.startswith('fixing_neck'):
                shafts[name]=m
                inner_horn,outer=sorted(-h for _,h,_ in cast(horn,1,[[x,z]]))
                depth=max(0.,outer-max(near,inner_horn))
                screws[name]=dict(tip_abs_y_mm=round(near,4),length_mm=round(far-near-2,4),
                    entry_abs_y_mm=round(outer,4),engagement_mm=round(depth,4),reference='OEM right horn' if sign<0 else 'mirrored right horn estimate',
                    moving_case_gap_mm=float('inf'))
                holes[name]=round(np.hypot(x-19.965,z-39.63)-1.15-(2.15 if t=='L' else 0),4)
            tools.add_object(name,tm.creation.cylinder(radius=2.5,segment=[[x,sign*(far+.01),z],[x,sign*(far+95.01),z]],sections=64))
    hits=sorted(tools.in_collision_other(installed,return_names=True)[1]|
                tools.in_collision_other(robot,return_names=True)[1]|tools.in_collision_other(addition,return_names=True)[1])
    poses=[home_angles,[0]*5]+[[a,20,0,0,0] for a in range(46)]
    poses.extend([*home_angles[:2],yaw,roll,0] for yaw in range(-120,121,10) for roll in (-17,0,17))
    angles=[]
    for pose in poses:
        matrices=kinematics(pose)
        for n,link in links.items():moving.set_transform(n,matrices[link])
        pitch.set_transform('p_head_pitch_01',matrices[links['p_head_pitch_01']])
        for name,m in shafts.items():
            row=screws[name]
            row['moving_case_gap_mm']=min(row['moving_case_gap_mm'],round(pitch.min_distance_single(m),5))
        angles.append(dict(deg=list(pose),hits=sorted(addition.in_collision_other(moving,return_names=True)[1])))
    contacts=sorted(addition.in_collision_other(robot,return_names=True)[1])
    def mating(pair):
        name,part=pair
        if name not in shafts:return False
        if part=='pitch_stationary_horn':
            if not name.startswith('fixing_neck_R_'):return False
        elif part!='p_trunk_base_10':return False
        a,b=NECK[name.split('_')[-1]]
        v=shafts[name].vertices
        shank=v[abs(v[:,1])<=max(abs(horn.bounds[:,1]))]
        return bool(len(shank) and np.linalg.norm(shank[:,[0,2]]-[a,b],axis=1).max()<=1.001)
    unexpected=[q for q in contacts if not mating(q)]
    pose_hits=[a for a in angles if a['hits']]
    passed=not (collisions or hits or unexpected or any(a['hits'] for a in angles) or
                any(not .15<=v<=.25 for v in gaps.values()) or min(holes.values())<=0)
    passed &= all(q["closed"] and q["nearest_ligament_mm"]>0 for side in sections.values() for bore in side.values() for q in bore)
    passed &= all(r['length_mm']==8 and r['engagement_mm']>=1.7 and r['moving_case_gap_mm']>.5
                  and r['tip_abs_y_mm']>=14.94 for r in screws.values())
    return dict(passed=bool(passed),pose_hits=pose_hits,right_boss=envelope(boss),stationary_horn=envelope(horn),bore_sections=sections,installed=True,source='cad/T7-PETG-v3-21700.step',screws=screws,
                removed_stock_bounds_mm=removed,hub_bounds_mm=hub.bounds.round(4).tolist(),
                hub_radius_mm=float(np.linalg.norm(hub.vertices[:,[0,2]]-[19.965,39.63],axis=1).max()),
                plate_gap_mm=gaps,ligament_to_center_mm=holes,home_hits=unexpected,
                home_contacts_including_thread_bores=contacts,insertion=dict(travel_mm=90,step_mm=.25,hits=collisions),
                driver=dict(size_mm=[5,95],hits=hits),head=angles)
