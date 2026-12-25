"""Check the installed wiring, including low-lying side bays."""
from scene import Scene,FILE,OUT
from test_fit import CollisionManager,tm
from electrical import wire_sides,LEAD,FC_PLUG,RK_PLUG,FC_FACE,RK_FACE,RK_ROT,FC_EXIT,RK_EXIT,LEAD_R,LEAD_BEND,LEAD_LENGTH
from lead import SIDES,inner
from dimensions import PACK
import numpy as np
import json,re

def bend(rings,centers):
    r=float(np.linalg.norm(rings-centers[:,None],axis=2).mean())
    a=np.diff(centers,axis=0)
    ds=np.linalg.norm(a,axis=1)
    # Circumcircle through each consecutive triple, including unequal chords.
    chord_product=ds[:-1]*ds[1:]*np.linalg.norm(a[:-1]+a[1:],axis=1)
    curvature=2*np.linalg.norm(np.cross(a[:-1],a[1:]),axis=1)/chord_product
    i=curvature.argmax()
    return dict(wire_radius_mm=round(r,4),required_mm=8. if r>=1.5 else 4.,
                min_bend_radius_mm=float(1/curvature[i]),center_mm=centers[i+1].round(4).tolist(),
                samples=len(centers))

SOCKETS={
    '2P • housing':('becout',),'cage • mouth':('becout',),'3-way • boot':('qOut','dist','La','Ra'),
    'DuPont 3P':('TTL_',),'Hardware':('Labc','Rabc','Lb','Rb','Lesc','Resc'),
    'UBEC_Hobbywing_5A_body':('becin','becout'),FC_PLUG:(LEAD,),RK_PLUG:(LEAD,),'MX1.25 • plug':('mx',),
    'UART2 • plug':('flow',),'UART4 • plug':('TTL_',),'VBAT • S1–S4 • plug':('fc','s1','s2'),
    'XH • balance':('bal',),'Y • overmold':('mx','servo_'),
    PACK:('bal','batt'),'silver jacket':('bal','batt'),'hazard stripe':('batt',)}

def terminal_contact(n,body,contacts,faces,arc):
    if not n.startswith(SOCKETS.get(re.sub(r'\.\d{3}$','',body),())):return False
    # FCL can return the far corner of a coplanar terminal face. Measure on the wire.
    triangles=[c.index('__external') for c in contacts if body in c.names]
    distance=arc[faces[triangles]//wire_sides(n)]
    return distance.max()<=3 or arc[-1]-distance.min()<=3

def usb_fit(s):
    legacy=[k for k in s.names if k[2:].startswith(('i2c →','i2d →','i2g →','I²C • plug',
            'Wire • Head','Harness • I²C','PH plug'))]
    assert not legacy,legacy
    def mesh(n):return tm.Trimesh(*s.geometry(n),process=False)
    fc,rk,cable=map(mesh,(FC_PLUG,RK_PLUG,LEAD))
    rings=cable.vertices.reshape(-1,SIDES,3)
    centers=rings.mean(1)
    assert np.allclose(centers[[0,-1]],[FC_EXIT,RK_EXIT],atol=.001)
    assert np.allclose(np.linalg.norm(rings-centers[:,None],axis=2),LEAD_R,atol=.001)
    length=np.linalg.norm(np.diff(centers,axis=0),axis=1).sum()
    assert abs(length-LEAD_LENGTH)<=.2,length
    assert cable.is_volume
    # Opening and tongue are solid detail meshes. Locate the plug at the external face.
    opening=mesh('USB-C • opening').bounds
    face=opening.mean(0)
    face[0]=opening[0,0]
    assert np.allclose(face,FC_FACE,atol=.001) and mesh('USB-C • shell').centroid[0]>face[0]
    shell=mesh('OEM 856').vertices@RK_ROT
    rim=shell[shell[:,0]<shell[:,0].min()+.002]
    host=(rim.min(0)+rim.max(0))/2@RK_ROT.T
    assert np.allclose(host,RK_FACE,atol=.01),host
    assert abs(fc.bounds[1,0]-mesh('USB-C • tongue').bounds[0,0])<.01
    assert abs(((rk.vertices-host)@RK_ROT[:,0]).max())<.02
    travel=10.
    def sweep(v):return tm.convex.convex_hull(np.vstack([v,v-[travel,0,0]]))
    plug=sweep(fc.vertices)
    large=sweep(tm.creation.box(bounds=[[fc.bounds[0,0],face[1]-6.3,face[2]-3.3],
                                        [face[0],face[1]+6.3,face[2]+3.3]]).vertices)
    exit_sweep=sweep(rings[:41].reshape(-1,3))
    assert fc.bounds[1,0]-travel<mesh('08_controller_lid').bounds[0,0]
    clearances={}
    obstacles=CollisionManager()
    for n,g in s.objects():
        if n in (FC_PLUG,RK_PLUG,LEAD) or not s.value(s.mesh(n),'Mesh','totpoly','i'):continue
        v=s.world(n)
        if (v.min(0)>[-10,32,150]).any() or (v.max(0)<[-100,-24,64]).any():continue
        m=mesh(n)
        if n in ('07_controller_lower','08_controller_lid'):
            wall=CollisionManager()
            wall.add_object(n,m)
            clearances[n]=dict(plug_sweep=wall.min_distance_single(plug),
                               cy_12p6x6p6_sweep=wall.min_distance_single(large),
                               lead_exit_sweep=wall.min_distance_single(exit_sweep),
                               installed_lead=wall.min_distance_single(cable))
        obstacles.add_object(n,m)
    gaps={}
    for key,m in [('plug_sweep',plug),('exit_sweep',exit_sweep),('host',rk),('lead',cable)]:
        d,name=obstacles.min_distance_single(m,return_name=True)
        assert d>0,(key,name)
        gaps[key]=dict(gap_mm=d,nearest=name)
    # Only the end rings may seat on the strain reliefs.
    boots=CollisionManager()
    for n,m in [(FC_PLUG,fc),(RK_PLUG,rk)]:boots.add_object(n,m)
    assert boots.min_distance_single(inner(cable))>0
    from source import cq,read
    lower=cq.importers.importStep(str(OUT/'cad/07_controller_lower.step')).val()
    nut=read('nut_fc_1_-1')
    x,y,_=nut.Center().toTuple()
    restraint={str(a):lower.intersect(nut.rotate((x,y,0),(x,y,1),a)).Volume() for a in (-5,5)}
    assert min(restraint.values())>.001
    return dict(nut_fc_rotation_intersection_mm3=restraint,cy_width_height_mm=[12.6,6.6],fc_face_mm=face.tolist(),host_face_mm=host.tolist(),insertion_axis='+X',
                travel_mm=travel,plug_extent_mm=fc.extents.tolist(),lead_diameter_mm=2*LEAD_R,
                length_mm=length,
                window_clearances_mm=clearances,nearest=gaps,legacy_objects=legacy,
                method='HOME meshes. Continuous convex sweeps of external elbow and first 40 lead segments. Socket tongues are mating surfaces. Full cable checked against installed obstacles.')


def seat_lid(s):
    lid=tm.Trimesh(*s.geometry('08_controller_lid'),process=False)
    static=CollisionManager()
    for n,g in s.objects():
        if n in (LEAD,FC_PLUG,RK_PLUG,'08_controller_lid') or n.startswith(('fixing_lid_','p_','visual_','lead_','servo_')):continue
        if g.startswith(('Wire • XT60','Wire • Battery','Wire • Balance','Harness • head','Harness • XT60')) or n.startswith(('Lb','Rb','Lesc','Resc')):continue
        if not s.value(s.mesh(n),'Mesh','totpoly','i'):continue
        v,f=s.geometry(n)
        if (v.max(0)<[-81,-51,72.001]).any() or (v.min(0)>[-24,51,130]).any():continue
        static.add_object(n,tm.Trimesh(v,f,process=False))
    hits={}
    for lift in np.arange(.25,35.01,.25):
        tr=tm.transformations.translation_matrix([0,0,lift])
        for n in static.in_collision_single(lid,tr,return_names=True)[1]:
            hits.setdefault(n,[]).append(lift)
    return hits

def test():
    s=Scene(FILE)
    usb=usb_fit(s)
    stat=CollisionManager()
    for n in ['02_short_beam','CF328','07_controller_lower','08_controller_lid','04_arm_esc_L','04_arm_esc_R',
              '03_battery_shelf','10_battery_cowl','13_rear_shell','skid_rear_L','skid_rear_R','battery_rear_strap',
              'wago_retainer','nut_bay_group_R','UBEC_tie_1','UBEC_tie_-1','fixing_bay_group_L','fixing_bay_group_R','fixing_rear_shell_-1','fixing_rear_shell_1']:
        stat.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
    electronics=CollisionManager()
    for n,g in s.objects():
        if g.startswith(('Harness','HX','01','02','05 •')) or n.startswith((
                'Hardware','UBEC_Hobbywing','01_saddle','11_frame_bridge','p_trunk_base_','visual_trunk_base_','fixing_bus','fixing_fc','fixing_lid')):
            if not s.value(s.mesh(n),'Mesh','totpoly','i'):continue
            electronics.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
    wires=CollisionManager()
    bends={}
    hits={};lands={}
    for n,g in s.objects():
        if not (g.startswith(('Wire','Harness','HX','01','02')) or n.startswith(('servo_','Labc','Rabc')) or ' → ' in n):continue
        v,f=s.geometry(n)
        if g.startswith('Wire') or n.startswith('servo_') or ' → ' in n:
            rings=v.reshape(-1,wire_sides(n),3)
            centers=rings.mean(1)
            bends[n]=bend(rings,centers)
            if n==LEAD:
                bends[n]['required_mm']=LEAD_BEND
                usb['min_bend_radius_mm']=bends[n]['min_bend_radius_mm']
            mesh=tm.Trimesh(v,f,process=False)
            wires.add_object(n,mesh)
            arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(centers,axis=0),axis=1))]
            _,bodies,contacts=electronics.in_collision_single(mesh,return_names=True,return_data=True)
            for body in sorted(bodies):
                if terminal_contact(n,body,contacts,f,arc):
                    lands.setdefault(n,[]).append(body)
                else:
                    hits.setdefault(n,[]).append(body)
        if n.startswith(('Labc','Rabc')):f=f[(f.min(1)>15)&(f.max(1)<len(v)-16)]
        h,names,data=stat.in_collision_single(tm.Trimesh(v,f,process=False),return_names=True,return_data=True)
        if h:
            if (n.startswith('ENIG • mounting land') and names=={'07_controller_lower'}) or (n.startswith('221 • body') and names=={'03_battery_shelf'} and all(abs(c.point[2]-v[:,2].min())<1e-4 for c in data)):
                lands[n]=sorted(names)
            else:
                hits.setdefault(n,[]).extend(sorted(names))
                for k in names:
                    pts=np.array([c.point for c in data if k in c.names])
                    print(n,k,pts.min(0).round(2),pts.max(0).round(2),flush=True)
    fc=CollisionManager()
    for n in bends:
        if n.startswith(('fcG ','fcV ')):fc.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
    supply_gap=fc.min_distance_internal()
    pairs=sorted(wires.in_collision_internal(return_names=True)[1])
    minima={kind:min(b['min_bend_radius_mm'] for n,b in bends.items() if n!=LEAD and b['required_mm']==limit)
            for kind,limit in [('thin',4),('power',8)]}
    driver=tm.creation.cylinder(radius=2.5,segment=[[-129.01,45,18],[-224.01,45,18]],sections=96)
    gaps={}
    for n in ('battP → qInP','battG → qInG'):
        leads=CollisionManager()
        leads.add_object(n,tm.Trimesh(*s.geometry(n),process=False))
        gaps[n]=leads.min_distance_single(driver)
    assert min(gaps.values())>0,gaps
    result=dict(usb_c=usb,lid_seating_hits=seat_lid(s),lid_lift_step_mm=.25,fc_supply_gap_mm=supply_gap,rear_driver_gap_mm=gaps,hits=hits,seat_contacts=lands,wire_to_wire_hits=pairs,
                wire_count=len(bends),wire_pair_count=len(bends)*(len(bends)-1)//2,
                wire_bend_radius_mm=bends,min_bend_radius_mm=min(minima.values()),
                min_bend_radius_by_class_mm=minima,
                method='Installed Blender meshes, FCL all wire pairs including caps. Only mating connector contacts within 3 mm of a wire end are seated. Circumradii of consecutive ring centers.')
    for name in ('harness','fit'):
        (OUT/f'checks/{name}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    print('harness',len(bends),minima,'FC gap',supply_gap)
    failures=[n for n,b in bends.items() if b['min_bend_radius_mm']<b['required_mm']]
    assert not (hits or pairs or failures),(hits,pairs,failures)

if __name__=='__main__':test()
