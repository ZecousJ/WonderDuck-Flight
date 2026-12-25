"""Head motion in mm, with the exact HOME frames and project joint conventions."""
from layout import *
import trimesh as tm
from test_fit import part
from trimesh.collision import CollisionManager
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from collections import defaultdict
frames={k:np.array(q).reshape(4,4).T.copy() for k,q in json.load(open(ROOT/'design/home-frames.json')).items()}
for T0 in frames.values():T0[:3,3]*=1000.
parts=['head_pitch','neck_pitch','head_yaw','head_roll','mouth']
axes={'head_pitch':(0,-1,0),'neck_pitch':(0,1,0),'head_yaw':(0,0,1),'head_roll':(-1,0,0),'mouth':(0,1,0)}
home_angles=np.array([23.5546875,20.0390625,0,0,0])
src=json.load(open(ROOT/'web/arena-wide/robot/wonderduck/kinematics.json'))
def body(k,g):
    for n in parts:
        if k.startswith(('p_'+n+'_','visual_'+n+'_')):return n
    if g.startswith(('04 • Head','04b • Head','WonderDuck • glass','Harness • head')):return 'head_roll'
    return ''
def kinematics(angles):
    out={};parent='trunk_base';m=frames[parent].copy()
    for n,degrees in zip(parts,np.asarray(angles)-home_angles):
        m=m@np.linalg.inv(frames[parent])@frames[n]
        m[:3,:3]=m[:3,:3]@Rotation.from_rotvec(math.radians(degrees)*np.array(axes[n])).as_matrix()
        out[n]=m@np.linalg.inv(frames[n]);parent=n
    return out
def hullpts():
    import origin
    src=origin.Original(os.environ['O'])
    sets=defaultdict(list)
    for i,(_,n,_,_) in src.nodes.items():
        if n in parts:
            v,_=src.raw(i)
            v=tm.transform_points(v,frames[n])
            sets[n].append(v)
    for k,g,r,v,f in original(False):
        n=body(k,g)
        if n:sets[n].append(v)
    out={}
    for n,p in sets.items():
        v=np.vstack(p)
        out[n]=tm.transform_points(v[ConvexHull(v).vertices],np.linalg.inv(frames[n]))
    np.savez(TMP/'head.npz',**out)
    return out
def obstacles():
    for k,g,r,v,f in original(False):
        if body(k,g) or g.startswith('Wire • Head') or k.startswith(('p_','visual_')):continue
        if np.abs(v[:,1]).min()<77:yield k,v,f
    for t in 'LR':
        for name in ['04_arm_'+t]+[k+t+str(j) for k in ('servo_','lead_') for j in range(3)]:
            m=part(name)
            yield name,m.vertices,m.faces

def side_bound(q,a):
    x,y,z=q['head_roll'].T
    r=np.hypot(x,abs(y)+np.sin(a)*abs(z)).max()
    offset=np.linalg.norm((np.linalg.inv(frames['head_roll'])@frames['mouth'])[:3,3])
    mouth=offset+np.linalg.norm(q['mouth'],axis=1).max()
    other=max(np.linalg.norm(q[k],axis=1).max() for k in parts[:3])
    bound=math.ceil(max(r,mouth,other))
    for tag in 'LR':
        for mat in json.loads((TMP/'guard.json').read_text()):
            v=part('guard_'+tag+'_'+mat).vertices
            assert np.hypot(v[:,0]-X,v[:,1]-sign(tag)*Y).max()<102.65
            assert abs(v[:,2]-HUB).max()<=35.0001
    return dict(head_half_width_bound_mm=bound,max_cage_radius_bound_mm=102.65,
                lateral_cage_gap_mm=round(Y-102.65-bound,2),lateral_prop_gap_mm=round(Y-R-bound,2))

def upright(q,a):
    # At zero pitch, yaw leaves radius and height invariant. For every slope
    # m >= 0 the concave function z - m*rho has a minimum on a hull vertex.
    p=np.vstack([tm.transform_points(q[k],np.linalg.inv(frames['head_roll'])@frames[k])
                 for k in ('head_roll','mouth')])
    x,y,z=p.T
    h=z*np.cos(a)-np.abs(y)*np.sin(a)
    h=np.where((z<0)&(abs(y)<-z*np.tan(a)),-np.hypot(y,z),h)
    norm=np.linalg.norm(p,axis=1)
    r=np.sqrt(np.maximum(0,norm*norm-h*h))
    slopes=np.arange(0,.6,.02)
    b=np.array([np.where((h<0)&(r<-m*h),-np.hypot(1,m)*norm,h-m*r).min() for m in slopes])
    tr=kinematics([0]*5)['head_roll']@frames['head_roll']
    x0,y0,z0=tr[:3,3]
    assert np.allclose(tr[:3,:3],np.eye(3),atol=1.e-6)
    worst=[]
    for k,v,f in obstacles():
        if v[:,2].max()<90:continue
        triangles=v[f]
        high=triangles[triangles[:,:,2].max(1)>90]
        if not len(high):continue
        lo=high.min(1);hi=high.max(1)
        rho=np.hypot(np.maximum(0,np.maximum(lo[:,0]-x0,x0-hi[:,0])),np.maximum(0,np.maximum(lo[:,1]-y0,y0-hi[:,1])))
        dist=np.max((z0+b[None,:]+rho[:,None]*slopes-hi[:,2,None])/np.hypot(1,slopes),axis=1)
        worst.append((float(dist.min()),k))
    assert min(worst)[0]>0
    return dict(neck_pitch_deg=0,head_pitch_deg=0,mouth_deg=0,roll_abs_deg=round(math.degrees(a),4),
        shell_and_closed_mouth_lower_bound_mm=math.floor(min(worst)[0]*100)/100,nearest=sorted(worst)[:6])

def conflict():
    head=CollisionManager();other=CollisionManager()
    names=[]
    for k,g,r,v,f in original(False):
        link=body(k,g)
        if link and k.startswith(('p_','visual_')):
            head.add_object(k,tm.Trimesh(v,f,process=False))
            names.append((k,link))
    for k,v,f in obstacles():other.add_object(k,tm.Trimesh(v,f,process=False))
    examples=[]
    for a in [home_angles,[0]*5,[*home_angles[:2],120,17,0],[*home_angles[:2],-120,-17,0],[45,20,0,0,0]]:
        poses=kinematics(a)
        for k,n in names:head.set_transform(k,poses[n])
        h,c=head.in_collision_other(other,return_names=True)
        examples.append(dict(angles_deg=list(a),hits=sorted(set(b for a,b in c))))
    return examples

if __name__=='__main__':
    hull=hullpts()
    angle=next(b['joint']['range'][1] for b in src['bodies'] if b['name']=='head_roll')
    result=dict(side=side_bound(hull,angle),upright=upright(hull,angle),
                order=['neck_pitch','head_pitch','head_yaw','head_roll','mouth'],examples=conflict())
    (D/'checks/head.json').write_text(json.dumps(result,indent=1,ensure_ascii=False))
    print(result)
