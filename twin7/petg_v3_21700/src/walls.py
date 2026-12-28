"""Axis-aligned triangle ray intersections in millimetres."""
import numpy as np
from numba import njit

@njit
def hits(tri,uv):
    points=[]
    for i,t in enumerate(tri):
        a,b,c=t
        x,y=b[0]-a[0],b[1]-a[1]
        u,v=c[0]-a[0],c[1]-a[1]
        det=x*v-u*y
        if abs(det)<1e-10:continue
        for j,(p,q) in enumerate(uv):
            r=((p-a[0])*v-(q-a[1])*u)/det
            s=((q-a[1])*x-(p-a[0])*y)/det
            if r>=0 and s>=0 and r+s<=1:
                points.append((j,a[2]+r*(b[2]-a[2])+s*(c[2]-a[2]),i))
    return points

def cast(m,axis,uv):
    cols=[k for k in range(3) if k!=axis]+[axis]
    return hits(np.ascontiguousarray(m.triangles[:,:,cols]),np.array(uv,float))

@njit
def raster(tri,lo,step,nx,ny):
    rows=[]
    for i,t in enumerate(tri):
        a,b,c=t
        x,y=b[0]-a[0],b[1]-a[1]
        u,v=c[0]-a[0],c[1]-a[1]
        det=x*v-u*y
        if abs(det)<1e-10:continue
        for j in range(int(np.ceil((min(a[0],b[0],c[0])-lo[0])/step)),int((max(a[0],b[0],c[0])-lo[0])/step)+1):
            p=lo[0]+j*step-a[0]
            for k in range(int(np.ceil((min(a[1],b[1],c[1])-lo[1])/step)),int((max(a[1],b[1],c[1])-lo[1])/step)+1):
                q=lo[1]+k*step-a[1]
                r=(p*v-q*u)/det
                s=(q*x-p*y)/det
                if r>=0 and s>=0 and r+s<=1:
                    rows.append((j*ny+k,a[2]+r*(b[2]-a[2])+s*(c[2]-a[2]),i))
    return rows

def inspect(m,step=.3):
    for axis in range(3):
        cols=[k for k in range(3) if k!=axis]+[axis]
        lo=m.bounds[0,cols[:2]]+step*np.array([.3931,.5187])
        nx,ny=np.ceil(m.extents[cols[:2]]/step).astype(int)+1
        data=np.array(raster(np.ascontiguousarray(m.triangles[:,:,cols]),lo,step,nx,ny))
        ix,h,f=data[np.lexsort((data[:,1],data[:,0]))].T
        normals=m.face_normals[f.astype(int),axis]
        keep=np.flatnonzero((np.diff(ix)==0)&(normals[:-1]<-.99999)&(normals[1:]>.99999))
        w=np.diff(h)[keep]
        for v in np.unique(w[w<2.4-1e-4].round(3)):
            idx=keep[abs(w-v)<.000501]
            i=idx[0]
            p=np.zeros(3)
            p[cols[:2]]=lo+np.array(divmod(ix[i],ny))*step
            p[axis]=h[i]
            yield dict(axis='XYZ'[axis],mm=float(v),rays=len(idx),origin=p.round(4).tolist())

if __name__=='__main__':
    import trimesh as tm,json
    from layout import D
    from dimensions import X,MOTOR_BOLT
    root=D/'petg_v3_21700'
    result={}
    def required(name,axis,p):
        x,y,z=p
        if name.startswith('05_') and abs(y)<170 and z>120:return 1.8
        if name.startswith('04_') and x<-60 and 147<abs(y)<158 and z>=77:return 1.8
        if name.startswith('03_') and -114<x<-107 and abs(y)>40 and 14<z<22:return 2.4
        return 2.4 if name.startswith(('01_','02_','04_','04d','05_','11_','Guard','neck_','cap')) else 1.8
    for path in sorted((root/'stl').glob('*.stl')):
        m=tm.load_mesh(path)
        limit=required(path.stem,None,[0,0,0])
        thin=[]
        for r in inspect(m,.2):
            minimum=required(path.stem,r['axis'],r['origin'])
            if r['mm']<minimum:thin.append(dict(r,required_mm=minimum))
        result[path.stem]=dict(limit_mm=limit,undersize=thin)
        if not path.stem.endswith('R'):print(path.stem,[(q['axis'],q['mm'],q['rays'],q['origin']) for q in thin if q['rays']>=3],flush=True)
    probes={}
    def section(name,feature,axis,uv,inside,minimum=None):
        m=tm.load_mesh(root/'stl'/(name+'.stl'))
        row=sorted({round(h,5) for _,h,_ in cast(m,axis,[uv])})
        lo=max(h for h in row if h<inside)
        hi=min(h for h in row if h>inside)
        p=list(uv)
        p.insert(axis,inside)
        if minimum is None:minimum=required(name,axis,p)
        probes.setdefault(name,{})[feature]=dict(required_mm=minimum,axis='XYZ'[axis],uv=uv,faces_mm=[lo,hi],wall_mm=round(hi-lo,4))
    section('11_frame_bridge','bottom_front',0,[.02,-42.7],-28)
    section('11_frame_bridge','hanger_return',0,[36.25,49.1],-59)
    section('07_controller_lower','usb_fc_nut',0,[-5.25,68.5],-71)
    section('07_controller_lower','usb_fc',0,[-5.25,72],-70)
    section('11_frame_bridge','shelf',2,[-50,24.5],54)
    section('11_frame_bridge','keel',2,[-40,0],-38)
    section('02_short_beam','notch_roof',2,[-50,32],60)
    section('02_short_beam','sleeve_floor',2,[-94.65,15],52)
    section('02_short_beam','sleeve_roof',2,[-94.65,15],66)
    section('03_battery_shelf','WAGO_web',0,[-58,15],-102.6)
    section('03_battery_shelf','WAGO_lip',2,[-122.3,-58],21)
    section('03_battery_shelf','WAGO_window',1,[-113,11],-50)
    section('03_battery_shelf','MTF_tie',2,[-96,12],-40)
    section('03_battery_shelf','MTF_ledge',2,[-80,10.5],-40)
    section('03_battery_shelf','MTF_stop',0,[3,-38],-76)
    section('07_controller_lower','fc_nut',0,[-35.75,68.5],-71)
    section('07_controller_lower','buslinker_nut',0,[6.5,68.5],-77)
    section('07_controller_lower','fc',0,[-35.75,72],-70)
    section('07_controller_lower','buslinker',0,[6.5,72],-76)
    section('03_battery_shelf','rear_nut_end',0,[46,20.4],-109)
    section('08_controller_lid','roof',2,[-66,20],96)
    for t,s in [('L',1),('R',-1)]:
        section('11_frame_bridge','bottom_'+t,1,[-32.67,-42.7],4*s)
        section('11_frame_bridge','nut_inner_'+t,1,[-50,49.3],36*s)
        section('11_frame_bridge','nut_outer_'+t,1,[-50,49.3],44*s)
        section('11_frame_bridge','driver_'+t,1,[-60.32,34.9],27*s)
        section('04b_servo_mount_'+t,'web',0,[-139*s,95],-42)
        section('04b_servo_mount_'+t,'ring',0,[-139*s,77.01],-82)
        section('06_horn_plate_'+t,'seat',1,[X-5,96.5],-144*s)
        section('09_servo_cover_'+t,'seat',1,[X-14.67,104.5],-113*s)
        section('01_saddle','nut_outer_'+t,1,[-37,48],s*43)
        section('02_short_beam','clamp_'+t,0,[s*63,54],-104)
        arm='04_arm_esc_'+t
        section(arm,'yoke_nut',0,[s*75,60.1],-65)
        section(arm,'yoke_bore',1,[-61.023,57],s*77)
        section(arm,'carrier',1,[-74.7,77],142*s)
        section(arm,'inner_shoulder',1,[-47,95],166*s)
        section(arm,'tongue',1,[-50.5,82],203*s)
        section(arm,'stop',1,[-89.5,59],165*s)
        section(arm,'clamp',0,[s*94,54],-104)
        section(arm,'comb',0,[s*154,78],-77.35)
        section('04d_outer_ear_'+t,'exit',1,[-46.9,95],211*s)
        section('05_shoe_'+t,'lower_tie',2,[-56.5,s*166],124)
        section('05_shoe_'+t,'side_web',0,[s*(190+MOTOR_BOLT),120],X)
        section('05_shoe_'+t,'middle_rib',1,[X+7,120],s*190)
        section('05_shoe_'+t,'inner_rib',1,[X+8.5,130],s*178)
        for i in range(4):
            x=X+(-MOTOR_BOLT if i<2 else MOTOR_BOLT)
            y=s*(190+(-MOTOR_BOLT if i%2==0 else MOTOR_BOLT))
            section('05_shoe_'+t,'motor_'+str(i),2,[x+2.2,y],148,4.1)
        section('neck_ear_'+t,'plate',1,[15,43],21*s)
        section('neck_ear_'+t,'top_bore_outer',0,[s*21,44.66],22)
        section('neck_ear_'+t,'rear_bore_outer',2,[14.99,s*21],37)
    ears={}
    for t in 'LR':
        sign=1 if t=='L' else -1
        m=tm.load_mesh(root/'stl/11_frame_bridge.stl')
        y=22.61 if t=='L' else -22.62
        rows=cast(m,1,[[-39.55,34.85]])
        inner=sorted(sign*h for _,h,_ in rows if 17<sign*h<abs(y))
        roof=sorted(h for _,h,_ in cast(m,2,[[-49,y]]) if 34.85<h<43)
        ears[t]=dict(required_inner_mm=1.10,inner_mm=round(inner[-1]-inner[-2],4),channel_roof_mm=round(roof[-1]-roof[-2],4) if len(roof)>=2 else None)
    report=dict(method='0.20 mm raster, X/Y/Z rays between opposing planar faces. Explicit bore sections. Does not bound curved or oblique walls.',
        parts=result,sections=probes,upper_ST3=ears,passed=len(result)==33 and all(q['wall_mm']>=q['required_mm']-1e-4 for n,rows in probes.items() for q in rows.values()) and not any(r['undersize'] for r in result.values()) and all(r['inner_mm']>=1.10 for r in ears.values()))
    (root/'checks/walls.json').write_text(json.dumps(report,indent=2))
