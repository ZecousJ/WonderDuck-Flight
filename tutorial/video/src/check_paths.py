"""装入路径体素检查：0.4 mm 体素，两件各收缩一层后求交，>2 mm³ 视为穿模。"""
import trimesh, numpy as np, numba as nb, sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]/'build'
sc=trimesh.load(B/'pack.glb'); M={}
for n in sc.graph.nodes_geometry:
    T,g=sc.graph[n]; m=sc.geometry[g].copy(); m.apply_transform(T); m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0])); m.apply_scale(1000)
    M[n]=m
H=.4  # 体素 mm
@nb.njit
def vox(tri,lo,n):
    g=np.zeros((n[0],n[1],n[2]),np.uint8)
    for t in range(len(tri)):
        a,b,c=tri[t,0],tri[t,1],tri[t,2]
        d=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(d)<1e-9: continue
        i0=max(0,int(np.ceil((min(a[0],b[0],c[0])-lo[0])/H))); i1=min(n[0]-1,int(np.floor((max(a[0],b[0],c[0])-lo[0])/H)))
        j0=max(0,int(np.ceil((min(a[1],b[1],c[1])-lo[1])/H))); j1=min(n[1]-1,int(np.floor((max(a[1],b[1],c[1])-lo[1])/H)))
        for i in range(i0,i1+1):
            x=lo[0]+i*H
            for j in range(j0,j1+1):
                y=lo[1]+j*H
                u=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/d; v=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/d
                if u<0 or v<0 or u+v>1: continue
                k=int(np.ceil((a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])-lo[2])/H))
                if k<0:k=0
                if k<n[2]: g[i,j,k]^=1
    for i in range(n[0]):
        for j in range(n[1]):
            p=0
            for k in range(n[2]): p^=g[i,j,k]; g[i,j,k]=p
    return g
from scipy.ndimage import binary_erosion
def man(k):
    n=k if k in M else [x for x in M if x.startswith(k)][0]; m=M[n]
    lo=np.floor(m.bounds[0]/H)*H-2*H+.0137; nn=(np.ceil((m.bounds[1]-lo)/H)+3).astype(np.int64)
    G=vox(np.asarray(m.triangles),lo,nn).astype(bool)
    return G,np.round((lo-.0137)/H).astype(int),binary_erosion(G)
C={}
def g(k): 
    if k not in C: C[k]=man(k)
    return C[k]
def ov(a,f,o):
    A,la,Ae=g(a);F,lf,Fe=g(f); la=la+np.round(np.array(o)/H).astype(int)
    lo=np.maximum(la,lf); hi=np.minimum(la+A.shape,lf+F.shape)
    if (hi<=lo).any(): return 0,None
    sa=tuple(slice(p,q) for p,q in zip(lo-la,hi-la)); sf=tuple(slice(p,q) for p,q in zip(lo-lf,hi-lf))
    I=Ae[sa]&Fe[sf]; c=I.sum()
    if not c: return 0,None
    w=np.argwhere(I); return c*H**3,((w.min(0)+lo)*H).round().astype(int).tolist()+((w.max(0)+lo)*H).round().astype(int).tolist()
def test(name,mov,fix,off,us=np.linspace(0,1,31)):
    bad=[]
    for u in us:
        for a in mov:
            for f in fix:
                v,bb=ov(a,f,[x*(1-u) for x in off])
                if v>2: bad.append((round(float(u),2),round(float(v),1),a+'×'+f,bb))
    b=max(bad,key=lambda x:x[1]) if bad else ''
    print(f'{"BAD" if bad else "ok ":4s}{name:26s}',f'{len(bad)} hits, u {bad[0][0]}–{bad[-1][0]}, worst' if bad else '',b,flush=True)
A=['04_arm_esc_L','04_arm_esc_R']
T=[('CF through 02 Y',['CF328'],['02_short_beam'],[0,330,0]),
('CF drop into 02',['CF328'],['02_short_beam'],[0,0,50]),
('CF drop into 02+arms',['CF328'],['02_short_beam']+A,[0,0,50]),
('CF Y, arms on',['CF328'],['02_short_beam']+A,[0,330,0]),
('CF Y into arm L only',['CF328'],[A[0]],[0,-200,0]),
('armL -Y over CF+02',[A[0]],['CF328','02_short_beam'],[0,150,0]),
('armL -Y over CF',[A[0]],['CF328'],[0,150,0]),
('armL -Y on 02',[A[0]],['02_short_beam'],[0,150,0]),
('armL -Z on 02',[A[0]],['02_short_beam'],[0,0,60]),
('armL+CF -Z on 02',[A[0],'CF328'],['02_short_beam'],[0,0,60]),
('armL +X',[A[0]],['02_short_beam'],[-80,0,0]),
('02 down on 01/11/03/10',['02_short_beam'],['01_saddle','11_frame_bridge','03_battery_shelf','10_battery_cowl'],[0,0,90]),
('01->11',['01_saddle'],['11_frame_bridge'],[45,0,0]),
('03 -> +X',['03_battery_shelf'],['11_frame_bridge','01_saddle'],[-70,0,0]),
('03 -> +Z',['03_battery_shelf'],['11_frame_bridge','01_saddle'],[0,0,-60]),
('10 -Z',['10_battery_cowl'],['03_battery_shelf'],[0,0,50]),
('08 -Z',['08_controller_lid'],['07_controller_lower'],[0,0,50]),
('09 +Y',['09_servo_cover_R'],[A[0],'tilt_servo_R','04b_servo_mount_R'],[0,-45,0]),
('servo +Y',['04b_servo_mount_R','tilt_servo_R'],[A[0],'06_horn_plate_R','donor_horn_R'],[0,-40,0]),
('04b onto servo -Y',['04b_servo_mount_R'],['tilt_servo_R'],[0,25,0]),
('13 +X',['13_rear_shell'],['03_battery_shelf','10_battery_cowl'],[-70,0,0]),
('battery +X',['battery_6S1P_21700'],['03_battery_shelf','10_battery_cowl','11_frame_bridge'],[-110,0,0]),
('retainer +Y',['wago_retainer'],['03_battery_shelf'],[0,-35,0]),
('wago + +Y',['WAGO_221_413_+'],['03_battery_shelf'],[0,-35,0]),
('ear L -Y',['neck_ear_L'],['01_saddle'],[0,35,0]),
('flow +X',['MicoAir_MTF02P'],['03_battery_shelf'],[-50,0,0]),
('ESC +Z',['ESC_Skywalker80A_V2_L'],[A[0]],[0,0,-50]),
('caps -Z',['cap0_L','cap1_L','cap2_L'],['CF328','02_short_beam',A[0]],[0,0,40]),
('coupler +Y',['06_horn_adapter_R','06_horn_plate_R'],[A[0],'pin_L'],[0,-25,0]),
('guard -Z',['Arc_L'],['05_shoe_L',A[0],'04d_outer_ear_L'],[0,0,50])]
for k in {k for t in T for k in t[1]+t[2]}: g(k)
for t in T: test(*t)
print('arm end sections Y>150 of', M['04_arm_esc_L'].bounds.round(1).tolist(),'CF',M['CF328'].bounds.round(1).tolist())
print('--- 螺母装入方向')
N=[('nut_saddle_',['11_frame_bridge'],[0,0,-15]),('nut_bay_',['11_frame_bridge'],[15,0,0]),('nut_front_',['01_saddle'],[0,0,15]),('nut_shelf_',['01_saddle'],[0,0,15]),('back_nut0',['01_saddle'],[0,0,-15]),('back_nut1',['11_frame_bridge'],[0,0,-15]),
('nut_skid_L',['03_battery_shelf'],[0,-15,0]),('nut_skid_R',['03_battery_shelf'],[0,15,0]),('nut_rear_shell_1',['03_battery_shelf'],[0,15,0]),('nut_rear_shell_-1',['03_battery_shelf'],[0,-15,0]),('nut_battery_cap_L',['03_battery_shelf'],[0,15,0]),('nut_battery_cap_R',['03_battery_shelf'],[0,-15,0]),('nut_wago',['03_battery_shelf'],[0,15,0]),
('clamp_nut',['02_short_beam','04_arm_esc_L','04_arm_esc_R'],[0,0,-15]),('nut_yoke',['04_arm_esc_L','04_arm_esc_R'],[0,0,15]),('nut_pcb',['02_short_beam'],[0,0,-15]),('nut_beam',['02_short_beam'],[0,0,15]),('nut_fc',['07_controller_lower'],[0,0,-15]),('nut_bus',['07_controller_lower'],[0,0,-15]),('nut_lid',['07_controller_lower'],[0,0,-15]),
('ear_nut',['04_arm_esc_L','04_arm_esc_R'],[0,0,-15]),('d_nut',['05_shoe_L','05_shoe_R'],[15,0,0]),('nut_carrier',['04_arm_esc_L','04_arm_esc_R'],[0,0,15])]
for p,h,o in N:
    names=[k for k in M if k.startswith(p)]
    bad=[(n,f,ov(n,f,[x*(1-u) for x in o])[0]) for n in names for f in h for u in np.linspace(0,1,16)]
    w=max(bad,key=lambda x:x[2]); print(p,len(names),o,'ok' if w[2]<2 else ('BAD',w))
print('--- 细节模型对位')
d=trimesh.load(B/'detail.glb'); D={}
for n in d.graph.nodes_geometry:
    T,gg=d.graph[n]; b=trimesh.transform_points(d.geometry[gg].bounds,T)*1000
    k=n.split('.')[0]; k=next((x for x in [n] if 1)); D[n]=b
import json,struct
raw=open(B/'detail.glb','rb').read(); L=struct.unpack('<I',raw[12:16])[0]; J=json.loads(raw[20:20+L])
bb={}
for nd in J['nodes']:
    if 'mesh' not in nd: continue
    ac=[J['accessors'][p['attributes']['POSITION']] for p in J['meshes'][nd['mesh']]['primitives']]
    bb[nd['name']]=(np.min([a['min'] for a in ac],0)*1000,np.max([a['max'] for a in ac],0)*1000)
for a,b in [('D|FC','FC_MicoAir405v2'),('D|BUS','BusLinker_V3'),('D|FLOW','MicoAir_MTF02P'),('D|BAT','battery_6S1P_21700'),('D|WAGO +','WAGO_221_413_+'),('D|WAGO A','WAGO_221_413_A'),('D|WAGO B','WAGO_221_413_B'),('D|WAGO C','WAGO_221_413_C'),('D|SERVO L','tilt_servo_R'),('D|SERVO R','tilt_servo_L'),('D|MOTOR L','motor_L'),('D|PROP L','prop_L'),('D|ESC L','ESC_Skywalker80A_V2_L')]:
    print(a,np.round(bb[a],1).tolist(),b,M[b].bounds.round(1).tolist())
print([m['name'] for m in J['materials'] if 'baseColorFactor' not in m.get('pbrMetallicRoughness',{})][:40], len(J['materials']))
