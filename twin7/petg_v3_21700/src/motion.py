from route import *
import json,sys
from wires import tube
from dimensions import DX,X,wing
from source import read,mesh
from test_fit import CollisionManager,tm,angle_matrix,disk,part
from layout import sign
from movement import vertices

def rotation(d):
    return tm.transformations.rotation_matrix(np.radians(d),[0,1,0],[X,0,Z])

def feed(j):
    points=[[[-43.0, 173.5, 49.5], [-43.87296, 179.67524, 51.00281], [-46.52544, 182.9896, 54.40103], [-50.15654, 183.26889, 58.39669], [-53.10395, 180.40404, 61.96477], [-54.22804, 174.97617, 64.35368], [-53.76851, 168.14337, 65.81822], [-52.88929, 161.34664, 67.50328], [-52.25317, 156.1637, 70.89213], [-52.0, 154.0, 77.2]],
            [[-35.0, 173.5, 49.5], [-36.81559, 181.43501, 49.55547], [-41.44001, 185.81211, 49.91041], [-47.11541, 186.49998, 50.86551], [-51.98661, 183.61077, 53.02018], [-54.91266, 177.52876, 56.62518], [-56.48592, 169.78393, 60.58876], [-57.35169, 162.09885, 64.81574], [-58.16457, 156.23175, 69.93252], [-58.6, 154.0, 77.2]],
            [[-27.0, 173.5, 49.5], [-28.9032, 182.64216, 48.75335], [-33.99901, 187.62918, 47.14825], [-40.84949, 188.95538, 45.88698], [-48.08455, 186.97296, 46.18457], [-54.46632, 181.99612, 48.83579], [-58.99982, 174.44372, 53.56528], [-61.23866, 165.30704, 59.99964], [-62.97884, 157.39702, 67.82204], [-65.2, 154.0, 77.2]]]
    length=(72,86,101)[j]
    for i,fraction in enumerate((.05,.34,.72,.95,1.),5):
        points[j][i][0]+=(A[j,0]-(-52-6.6*j))*fraction
    return [DX,0,0]+CubicSpline(np.linspace(0,1,10),points[j],bc_type=((1,[0,length,0]),(1,[0,0,length])))(np.linspace(0,1,241))

def data():
    paths3d=[(d,p+[DX,0,0]) for d,p in paths()]
    table=np.array([[vertices(p) for p in ps] for d,ps in paths3d],np.float32)
    np.save(TMP/'flex.npy',table)
    for side in 'LR':
        for j in range(3):
            for k,p,r in [('long',paths3d[90][1][j],1.42),('short',feed(j),1.59)]:
                m=tube(p,r,16)
                if side=='R':m.apply_scale([1,-1,1])
                np.savez(TMP/f'{k}_{side}{j}.npz',v=m.vertices,f=m.faces)
    rows=[]
    for d,p in paths3d:
        space,bend,err,gap,tied,_,free=metrics(d,p-[DX,0,0])
        rows.append([p[:,::5,[0,2]].round(2).tolist(),round(bend,2),round(gap,2),round(tied,2),round(free,2)])
    feeds=[feed(i)[::3,[0,2]].round(2).tolist() for i in range(3)]
    from pathlib import Path
    page=Path(__file__).with_name('motion.html').read_text()
    (OUT/'tilt.html').write_text(page.replace('/*AXIS*/',str(X)).replace('/*SHIFT*/',str(DX)).replace('/*DATA*/',json.dumps([rows,feeds],separators=(',',':'))))

def neutral(t):
    s=sign(t)
    from scene import Scene,FILE
    for k,b in json.loads((TMP/'installed.json').read_text()).items():
        if k.startswith('prop_'):continue
        if max(s*q[1] for q in b['box'])<0:continue
        if not (TMP/(k+'.npz')).exists():continue
        moving=k.startswith(('06_horn','donor_horn','fixing_horn','fixing_hub','nut_hub','washer_hub','05_shoe','pin_','motor_','Arc_','lock','d_nut','tie','T7_mount')) or k=='nut_'+t
        yield k,part(k),moving
    yield 'disk',disk(t).apply_translation([DX,0,0]),True
    scene=Scene(FILE)
    for n,g in scene.objects():
        if not (n.startswith(('servo_','p_trunk_base_','visual_trunk_base_')) or g.startswith(('Harness','Wire','HX • ')) or ' → ' in n):continue
        if n.startswith(('Labc','Rabc','lead_')):continue
        v,f=scene.geometry(n)
        if (s*v[:,1]).max()<0:continue
        yield n,tm.Trimesh(v,f,process=False),False

def check(t):
    s=sign(t)
    fixed,rot,leads=[CollisionManager() for _ in range(3)]
    for k,m,moving in neutral(t):
        (rot if moving else fixed).add_object(k,m)
    for j in range(3):
        leads.add_object('feed'+str(j),tube(feed(j)[1:-1]*[1,s,1],1.59,16))
    hits={}
    def record(pairs,d):
        for pair in pairs:hits.setdefault(' / '.join(pair),[]).append(d)
    record(leads.in_collision_other(fixed,return_names=True)[1],0)
    record(leads.in_collision_internal(return_names=True)[1],0)
    for j in range(3):fixed.add_object("feed"+str(j),tube(feed(j)[1:-1]*[1,s,1],1.59,16))
    print(t,hits,flush=True)
    rows=[]
    for d,p in paths():
        tr=rotation(d)
        for k in rot._objs:rot.set_transform(k,tr)
        record(rot.in_collision_other(fixed,return_names=True)[1],d)
        rows.append(metrics(d,p))
        for j,q in enumerate(p):
            wire=tube(q[1:-1:2]*[1,s,1]+[DX,0,0],1.42/np.cos(np.pi/16)+.01,16)
            for group in (rot,fixed):
                record([('wire'+str(j),n) for n in group.in_collision_single(wire,return_names=True)[1]],d)
        if d%45==0:print(t,d,list(hits),flush=True)
    m=np.array(rows)
    fixed_paths=np.stack([feed(i) for i in range(3)])
    v=np.diff(fixed_paths,axis=1)
    ds=np.linalg.norm(v,axis=2)
    bend=((ds[:,1:]+ds[:,:-1])*.5/np.linalg.norm(np.diff(v/ds[:,:,None],axis=1),axis=2)).min()
    spacing=min(cdist(fixed_paths[i],fixed_paths[j]).min() for i,j in [(0,1),(1,2),(0,2)])-3.18
    return dict(poses=len(m),hits=hits,min_wire_separation_mm=min(m[:,0].min(),spacing),min_bend_radius_mm=min(m[:,1].min(),bend),fixed_bend_radius_mm=bend,fixed_wire_separation_mm=spacing,fixed_lengths_mm=ds.sum(1).tolist(),max_length_error_mm=m[:,2].max(),minimum_disc_plane_clearance_mm=m[:,3].min(),free_clearance_mm=m[:,3].min(),tied_clearance_mm=m[:,4].min(),max_tied_center_z_local_mm=m[:,5].max(),min_free_bend_radius_mm=m[:,6].min(),free_lengths_mm=L.tolist(),lead_lengths_mm=(L+TIED).tolist(),rigid_moving=list(rot._objs),fixed=list(fixed._objs))

if __name__=='__main__':
    report={t:check(t) for t in 'LR'}
    (OUT/'checks/sweep.json').write_text(json.dumps(report,indent=2))
