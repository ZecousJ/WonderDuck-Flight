"""Solid extraction, rear service access, impact support and the optical keep-out."""
import json
import numpy as np
from scene import Scene,FILE,OUT,TMP,D,tm,part
from dimensions import PACK,FRONT,BAY
from test_fit import CollisionManager
from source import read,mesh
from electrical import block

def in_view(m):
    v,f=m.vertices,m.faces
    if v[:,2].min()>=-43.50001:return False
    slope=np.tan(np.radians(21))
    planes=[([0,0,-1],[0,0,-43.50001]),([1,0,-slope],[-93.6,0,-43.5]),
            ([-1,0,-slope],[-77.6,0,-43.5]),([0,1,-slope],[0,-10.8,-43.5]),([0,-1,-slope],[0,10.8,-43.5])]
    for n,p in planes:
        v,f,_=tm.intersections.slice_faces_plane(v,f,np.array(n),np.array(p))
        if len(f)==0:return False
    return True

def run():
    installed=json.load(open(TMP/'installed.json'))
    scene=Scene(FILE)
    stat=CollisionManager()
    optics=[]
    keep={}
    inside=[]
    shell=part('13_rear_shell')
    balance=[]
    power=[]
    def add(n,m):
        if in_view(m):optics.append(n)
        if m.bounds[0,0]<-65 and m.bounds[0,2]<45 and m.bounds[1,2]>-45:
            stat.add_object(n,m)
            if ((np.abs(m.vertices-[-140,0,3])<[68.99,39.99,34.99]).all(axis=1)).any():inside.append(n)
    removed=(PACK,'13_rear_shell','fixing_rear_shell','battery_rear_strap')
    for n,b in installed.items():
        if n.startswith(removed):continue
        if b['box'][0][2]>45:continue
        m=part(n) if (TMP/(n+'.npz')).exists() else mesh(read(n),n)
        add(n,m)
    for path in (D.parent/'sim/mesh').glob('home_visual_*.stl'):
        add(path.stem,tm.load_mesh(path).apply_scale(1000))
    for n,g in scene.objects():
        if not (g.startswith(('Wire','Harness')) or ' → ' in n):continue
        v,f=scene.geometry(n)
        if g=='Harness • balance':balance.append(v)
        if g=='Wire • Battery':power.append(v)
        if g in ('Wire • Battery','Wire • Balance','Harness • balance'):continue
        if g=='Harness • XT60 main':
            keep[n]=v
        add(n,tm.Trimesh(v,f,process=False))
    # The plug halves can be aligned with the two upper openings before withdrawing the door.
    openings=CollisionManager()
    openings.add_object('door',shell)
    windows={}
    for name,v,y in [('XH',np.vstack(balance),-21),('XT60',np.vstack(list(keep.values())),21)]:
        width,height=np.ptp(v,axis=0)[1:]
        gauge=block([-124,y,21],[45,width,height])
        windows[name]=dict(width_mm=width,height_mm=height,clearance_mm=openings.min_distance_single(gauge))
        assert not openings.in_collision_single(gauge)
    hits=[];door=[]
    # Inset the nominal sliding faces by 0.01 mm for coplanar triangle contact.
    for i in range(91):
        m=block([FRONT-BAY[0]/2-i,0,3],np.array(BAY)-.02)
        for name in stat.in_collision_single(m,return_names=True)[1]:hits.append([i,name])
        if i:
            shift=tm.transformations.translation_matrix([-i,0,0])
            for name in stat.in_collision_single(shell,transform=shift,return_names=True)[1]:door.append([i,name])
    for n in (PACK,'13_rear_shell','battery_rear_strap'):
        if in_view(part(n)):optics.append(n)
    assert keep
    obstacles={PACK:part(PACK).vertices,'shell':part('13_rear_shell').vertices,'XT60':np.vstack(list(keep.values())),'power_leads':np.vstack(power)}
    skid=part('skid_rear_L').vertices
    margin={}
    for name,v in obstacles.items():
        margin[name]={}
        for a in range(45,91):
            normal=np.array([-np.sin(np.radians(a)),0,-np.cos(np.radians(a))])
            margin[name][a]=float((skid@normal).max()-(v@normal).max())
    data=dict(pack=PACK,nominal_mm=part(PACK).extents.tolist(),cavity_mm=BAY,battery_axes='Y, 2X x 3Z',
              extraction_axis='-X',travel_mm=90,step_mm=1,samples=91,hits=hits,shell_hits=door,
              sequence='Unplug XT60. Pass battery leads and XH through shell windows. Remove two rear screws and shell. Unthread strap.',
              optical_flow_ToF=dict(full_angle_deg=42,sensor_bounds_mm=installed['MicoAir_MTF02P']['box'],hits=optics,
                method='Project keep-out, rectangular frustum from full module footprint. HOME meshes, harness and low STEP solids.'),
              connector_windows=windows,inside_swept_volume=inside,rear_support_mm=margin,checked=list(stat._objs))
    (OUT/'checks/battery_swap.json').write_text(json.dumps(data,indent=2))
    print('swap',hits[:5],door[:5],optics,{k:min(v.values()) for k,v in margin.items()})
    assert not (hits or optics or door or inside),inside
    assert all(min(q.values())>0 for q in margin.values())

if __name__=='__main__':run()
