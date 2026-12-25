"""Rigid motion of the swept propeller and drive relative to the studio assembly."""
from layout import *
import trimesh as tm
from trimesh.collision import CollisionManager
def part(name):
    data=np.load(TMP/(name+'.npz'))
    return tm.Trimesh(data['v'],data['f'],process=False)
def disk(t):
    return tm.creation.cylinder(radius=R/math.cos(math.pi/256),height=12,sections=256).apply_translation([X,sign(t)*Y,HUB])
def motor(t):
    return tm.creation.cylinder(radius=BELL_R/math.cos(math.pi/96),height=21.7,sections=96).apply_translation([X,sign(t)*Y,MOUNT+10.85])
def angle_matrix(deg):
    return tm.transformations.rotation_matrix(math.radians(deg),[0,1,0],[X,0,Z])
def bodies(t):
    fixed=CollisionManager();spinning=CollisionManager()
    for key,group,role,v,f in original(include_body=False):
        if v[:,2].max()<Z-R-25 or (sign(t)*v[:,1]).max()<25:continue
        cm=spinning if role in 'LR' else fixed
        cm.add_object(key,tm.Trimesh(v,f,process=False))
    fixed.add_object('arm',part('04_arm_'+t))
    systems={'sweep':disk(t),'motor':motor(t),'shoe':part('05_shoe_'+t),'shaft':part('pin_'+t),'boot':part('boot_'+t)}
    for j in range(4):systems['bolt'+str(j)]=part('screw_'+t+str(j))
    for k,v in systems.items():spinning.add_object(k,v)
    return fixed,spinning,systems
def check_lines(t,fixed,spinning):
    leads=CollisionManager();servo=CollisionManager()
    for j in range(3):
        m=part('lead_'+t+str(j));m.update_faces(np.min(m.faces,axis=1)>15);m.update_faces(np.max(m.faces,axis=1)<len(m.vertices)-16);leads.add_object('phase '+str(j),m)
        cable=part('servo_'+t+str(j));cable.update_faces(np.max(cable.faces,axis=1)<len(cable.vertices)-12);servo.add_object('servo '+str(j),cable)
    pairs=leads.in_collision_internal(return_names=True)[1]|servo.in_collision_internal(return_names=True)[1]|servo.in_collision_other(leads,return_names=True)[1]
    for other in [fixed,spinning]:
        ok,names,contacts=servo.in_collision_other(other,return_names=True,return_data=True)
        for pair in names:
            pp=[z.point for z in contacts if set(z.names)==set(pair)]
            print('servo',pair,np.min(pp,0).round(2),np.max(pp,0).round(2),flush=True)
        pairs |= names
    guard=CollisionManager()
    for key in json.loads((TMP/'guard.json').read_text()):
        guard.add_object(key,part('guard_'+t+'_'+key))
    guard_hits=guard.in_collision_other(leads,return_names=True)[1]
    guard_hits |= guard.in_collision_other(servo,return_names=True)[1]
    print('guard vs cables',t,guard_hits,flush=True)
    for name in ['servo','lead']:
        for j in range(3):
            key=name+str(j);m=part(name+'_'+t+str(j))
            if name=='servo':fixed.add_object(key,m)
    p=leads.in_collision_other(fixed,return_names=True,return_data=True)
    q=leads.in_collision_other(spinning,return_names=True,return_data=True)
    for h in [p,q]:
        for names in sorted(h[1]):
            pts=np.vstack([c.point for c in h[2] if set(c.names)==set(names)])
            print('phase',t,names,pts.min(0).round(2),pts.max(0).round(2),flush=True)
    print('cross',t,pairs,flush=True)
    return dict(guard_pairs=sorted(guard_hits),phase_pairs=sorted(p[1]|q[1]),wire_pairs=sorted(pairs))
def run(t):
    fixed,spinning,systems=bodies(t)
    print(t,'neutral',sorted(spinning.in_collision_other(fixed,return_names=True)[1]),flush=True)
    report=check_lines(t,fixed,spinning)
    envelope=tm.creation.cylinder(radius=102.65/math.cos(math.pi/256),height=70,sections=256).apply_translation([X,sign(t)*Y,HUB])
    spinning.add_object('cage_envelope',envelope)
    result={};gaps={};housing={};moving_names=list(spinning._objs)
    for a in range(-90,91):
        m=angle_matrix(a)
        for k in moving_names:
            spinning.set_transform(k,m)
        pairs=spinning.in_collision_other(fixed,return_names=True)[1]
        if pairs:result[a]=sorted(pairs)
        if a in (-90,-60,-45,0,45,60,90):
            gap,name=fixed.min_distance_single(systems['sweep'],transform=m,return_name=True)
            clearance,near=fixed.min_distance_single(envelope,transform=m,return_name=True)
            housing[a]=[round(float(clearance),3),near]
            gaps[a]=[round(float(gap),3),name]
    report.update(cage_envelope_clearance_mm=housing,hits=result,prop_clearance_mm=gaps)
    print('sweep',t,len(result),list(result.items())[:1],gaps,flush=True)
    return report
if __name__=='__main__':
    result={t:run(t) for t in 'LR'}
    (D/'checks/fit.json').write_text(json.dumps(result,indent=1))
