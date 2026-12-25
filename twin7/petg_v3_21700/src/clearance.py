"""Head in project joint coordinates, measured against the installed meshes."""
from scene import Scene,FILE,OUT
from electrical import LEAD,RK_PLUG,LEAD_LENGTH,LEAD_BEND,LEAD_R
from head import parts,body,frames,kinematics,home_angles,tm,CollisionManager,math,np,json,D

PITCH_LIMIT=27.5   # firmware stop with neck pitch at 20 deg

def obstacles(s,split_pitch=False):
    head=CollisionManager()
    links={}
    groups={k:CollisionManager() for k in ['pod','arm','wire','mount']}
    for n,g in s.objects():
        if g.startswith(("Wire • Head","Harness • head")):continue
        link=body(n,g)
        if n==RK_PLUG:link='head_roll'
        if n==LEAD:
            # Only the elbow strain relief is fixed to the pod.
            v,f=s.geometry(n)
            groups['wire'].add_object(n,tm.Trimesh(v,f[(f<120).all(1)],process=False))
            continue
        if link and (n.startswith(('p_','visual_')) or n==RK_PLUG):
            if split_pitch and n=='p_head_pitch_01':
                from neck import pitch_parts
                horn,case=pitch_parts(s)
                groups['mount'].add_object('pitch_stationary_horn',horn)
                head.add_object(n,case)
            else:
                head.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
            links[n]=link
        elif n.startswith(('01_saddle','neck_ear_','01_shoulder','11_frame','03_battery','nut_','fixing_','seat_')) and not n.startswith(('fixing_lid','nut_lid')):key='mount'
        elif n.startswith(('07_controller','08_controller','fixing_lid','nut_lid')):key='pod'
        elif n.startswith(('04_arm_esc','02_short','04b_servo','CF328','09_servo','tilt_servo_')):key='arm'
        elif g.startswith(('Wire','Harness')) or ' → ' in n or n.startswith(('lead_','servo_')):key='wire'
        else:continue
        if not link:
            v,f=s.geometry(n)
            if key=='mount' or v[:,2].max()>55:groups[key].add_object(n,tm.Trimesh(v,f,process=False))
    return head,links,groups

def upright_bound(scene,links):
    # For any yaw use a family of coaxial cones tangent to the closed head hull.
    from scipy.spatial import ConvexHull
    points=np.vstack([scene.world(k) for k,link in links.items() if link in ('head_roll','mouth')])
    local=tm.transform_points(points[ConvexHull(points).vertices],np.linalg.inv(frames['head_roll']))
    x,y,z=local.T
    a=np.radians(17)
    h=z*np.cos(a)-abs(y)*np.sin(a)
    h=np.where((z<0)&(abs(y)<-z*np.tan(a)),-np.hypot(y,z),h)
    norm=np.linalg.norm(local,axis=1)
    rho=np.sqrt(np.maximum(0,norm**2-h**2))
    slope=np.arange(0,.6,.02)
    bound=np.array([np.where((h<0)&(rho<-m*h),-np.hypot(1,m)*norm,h-m*rho).min() for m in slope])
    x0,y0,z0=(kinematics([0]*5)['head_roll']@frames['head_roll'])[:3,3]
    out={}
    for n in ('07_controller_lower','08_controller_lid'):
        v,f=scene.geometry(n)
        lo=v[f].min(1);hi=v[f].max(1)
        r=np.hypot(np.maximum(0,np.maximum(lo[:,0]-x0,x0-hi[:,0])),np.maximum(0,np.maximum(lo[:,1]-y0,y0-hi[:,1])))
        gap=(z0+bound[None,:]+r[:,None]*slope-hi[:,2,None])/np.hypot(1,slope)
        out[n]=float(gap.max(1).min())
    return out

def run(path,split_pitch=False):
    s=Scene(path)
    head,links,groups=obstacles(s,split_pitch)
    def pose(a):
        poses=kinematics(a)
        for n,k in links.items():head.set_transform(n,poses[k])
    def gap(other):
        d,names=head.min_distance_other(other,return_names=True)
        return [round(float(max(0,d)),4),names[1]]
    def sample(a):
        pose(a)
        data={k:gap(g) for k,g in groups.items()}
        hits=[]
        for k,ob in groups.items():
            if data[k][0]==0:hits.extend(sorted({n for _,n in head.in_collision_other(ob,return_names=True)[1]}))
        return dict(angles=list(a),clearances_mm=data,hits=hits)
    examples=[sample(a) for a in [home_angles,[0]*5,[0,0,0,17,0],[0,0,0,-17,0],[*home_angles[:2],120,17,0],[*home_angles[:2],-120,-17,0],[45,20,0,0,0],[PITCH_LIMIT,20,0,0,0]]]
    print(path,examples,flush=True)
    def limit(start,end,fn):
        def safe(x):
            pose(fn(x))
            return not any(head.in_collision_other(g) for g in groups.values())
        if not safe(start):return None
        prev=start
        for value in np.arange(start+2,end+2,2):
            value=min(end,value)
            if not safe(value):
                while value-prev>.01:
                    mid=(value+prev)/2
                    if safe(mid):prev=mid
                    else:value=mid
                break
            prev=value
        return math.floor(prev*10)/10
    limits={}
    for direction in [-1,1]:
        for roll in [-17,0,17]:
            limits[f'home_yaw_{direction:+d}_roll_{roll}']=limit(0,120,lambda a:[*home_angles[:2],a*direction,roll,0])
    limits['head_pitch_neck20_yaw0_roll0']=limit(0,45,lambda a:[a,20,0,0,0])
    for direction in [-1,1]:
        for roll in [-17,0,17]:
            limits[f'pitch_limit_yaw_{direction:+d}_roll_{roll}']=limit(0,120,lambda a:[PITCH_LIMIT,20,a*direction,roll,0])
    limits['home_abs_roll_yaw120']=limit(0,17,lambda a:[*home_angles[:2],120,a,0])
    limits['home_abs_roll_yaw_minus120']=limit(0,17,lambda a:[*home_angles[:2],-120,-a,0])
    return dict(samples=examples,limits_deg=limits,upright_all_yaw_roll17_lower_bounds_mm=upright_bound(s,links))

GROUPS=dict(upright=(0,0),home=tuple(home_angles[:2]),pitch_limit=(PITCH_LIMIT,20),beyond_limit=(45,20))
SHARED={}

def prepare():
    import lead
    s=Scene(FILE)
    parts=lead.meshes(s)
    head,links,groups=obstacles(s,True)
    SHARED.update(parts=parts,trees=lead.field(parts),head=head,links=links,groups=groups)

def branch(job):
    """One yaw direction at fixed pitch and roll, followed continuously from HOME."""
    import lead
    from fit import bend
    group,roll,direction=job
    static,moving=CollisionManager(),CollisionManager()
    carried={}
    for n,(link,v,f) in SHARED['parts'].items():
        m=tm.Trimesh(v,f,process=False)
        if link=='static':static.add_object(n,m)
        else:
            moving.add_object(n,m)
            carried[n]=link
    head,links,groups=(SHARED[k] for k in ('head','links','groups'))
    a,b=GROUPS[group]
    q=None
    if group!='beyond_limit':
        # Coarser joint steps can jump the lead into the gap below the head shell.
        q=lead.Lead(SHARED['trees'])
        q.solve(q.pose,1500)
        q.go([a,b,0,0,0],1. if group=='pitch_limit' else 2.5).go([a,b,0,roll,0],2.5)
    rows=[]
    for yaw in range(0 if direction>0 else -10,direction*121,10*direction):
        pose=[a,b,yaw,roll,0]
        mat=kinematics(pose)
        for n,k in links.items():head.set_transform(n,mat[k])
        body_hits=set()
        for ob in groups.values():body_hits|={n for _,n in head.in_collision_other(ob,return_names=True)[1]}
        if q is None:
            rows.append(dict(group=group,deg=pose,head_hits=sorted(body_hits)))
            continue
        q.go(pose,2.5)
        for n,k in carried.items():moving.set_transform(n,mat[k])
        mesh=q.mesh()
        rings=mesh.vertices.reshape(-1,lead.SIDES,3)
        centers=rings.mean(1)
        skin=lead.inner(mesh)
        hits=static.in_collision_single(skin,return_names=True)[1]|moving.in_collision_single(skin,return_names=True)[1]
        gap=min(static.min_distance_single(skin),moving.min_distance_single(skin))
        rows.append(dict(group=group,deg=pose,length_mm=float(np.linalg.norm(np.diff(centers,axis=0),axis=1).sum()),
            radius_mm=bend(rings,centers)['min_bend_radius_mm'],gap_mm=round(float(max(0,gap)),4),
            hits=sorted(hits),head_hits=sorted(body_hits),
            chord_reserve_mm=float(LEAD_LENGTH-np.linalg.norm(centers[-1]-centers[0]))))
    return rows

def service_loop():
    from multiprocessing import get_context
    prepare()
    jobs=[(g,r,d) for g in GROUPS for r in (-17,0,17) for d in (1,-1)]
    with get_context('fork').Pool(5) as pool:
        rows=[q for part in pool.imap(branch,jobs,1) for q in part]
    # A pose is usable when the head itself is clear of the kit and pitch is inside the limit.
    usable=[q for q in rows if q['group']!='beyond_limit' and not q['head_hits']]
    bad=lambda q:bool(q['hits']) or q['radius_mm']<LEAD_BEND or abs(q['length_mm']-LEAD_LENGTH)>.2
    result=dict(samples=rows,poses=len(rows),usable_poses=len(usable),stock_mm=LEAD_LENGTH,diameter_mm=2*LEAD_R,
        pitch_limit_deg=PITCH_LIMIT,
        min_chord_reserve_mm=min(q['chord_reserve_mm'] for q in usable),
        min_bend_mm=min(q['radius_mm'] for q in usable),min_gap_mm=min(q['gap_mm'] for q in usable),
        colliding_poses=sum(bool(q['hits']) for q in usable),
        max_length_error_mm=max(abs(q['length_mm']-LEAD_LENGTH) for q in usable),
        head_blocked={g:sum(bool(q['head_hits']) for q in rows if q['group']==g) for g in GROUPS},
        failures=[dict(deg=q['deg'],hits=q['hits'],radius_mm=q['radius_mm'],length_mm=q['length_mm']) for q in usable if bad(q)],
        not_covered='Twist, friction, cable set and fatigue are not simulated.')
    result['passed']=not result['failures']
    return result

if __name__=='__main__':
    result={k:run(f) for k,f in [('inboard',D/'inboard/WonderDuck-T7-Inboard.blend'),('merged_pitch_mesh',FILE)]}
    result['petg_v3_21700']=run(FILE,split_pitch=True)
    result['petg_v3_21700']['usb_c']=service_loop()
    result['neck_study']=json.loads((OUT/'checks/oem.json').read_text())['neck_study']['head']
    lim=result['petg_v3_21700']['limits_deg']
    def stop(end,*keys):
        """Smallest contact angle less 2 deg, or the joint range when nothing touches."""
        found=[lim[k] for k in keys]
        if None in found:return None
        return end if min(found)>=end else round(min(found)-2,1)
    sides=[(d,r) for d in ('-1','+1') for r in ('-17','17')]
    result['firmware_deg']=dict(home_abs_yaw_at_roll17=stop(120,*(f'home_yaw_{d}_roll_{r}' for d,r in sides)),
        home_abs_roll_at_yaw120=stop(17,'home_abs_roll_yaw120','home_abs_roll_yaw_minus120'),
        head_pitch_neck20_yaw0_roll0=stop(45,'head_pitch_neck20_yaw0_roll0'),
        pitch_limit=PITCH_LIMIT,
        pitch_limit_abs_yaw_at_roll0=stop(120,'pitch_limit_yaw_-1_roll_0','pitch_limit_yaw_+1_roll_0'),
        pitch_limit_abs_yaw_at_roll17=stop(120,*(f'pitch_limit_yaw_{d}_roll_{r}' for d,r in sides)))
    result.update(order=parts,margin_deg=2,method='first mesh contact on indicated joint slice, 2 deg sampling, bisection to 0.01 deg, round down 0.1 deg',side=json.loads((D/'checks/head.json').read_text())['side'])
    (OUT/'checks/head.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
