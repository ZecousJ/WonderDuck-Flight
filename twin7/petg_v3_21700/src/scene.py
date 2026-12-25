"""Update mesh data and all existing shape keys in the rigged 5.2 scene."""
import os
from blenddata import Scene,D,TMP,struct,np
from layout import Y,Z,sign
from dimensions import DX,X,PACK,wing
from motion import rotation,data
from electrical import route,block,elbow,LEAD,FC_PLUG,RK_PLUG
from route import A,OUT,PITCH
from test_fit import part,angle_matrix,tm
import json,re
FILE=OUT/'WonderDuck-T7-PETG-v3-21700.blend'

import animation

OEM=D.parent/'edf-studio/WonderDuck-70.blend'
TRUNK=('p_trunk_base_','visual_trunk_base_')

def restore(s):
    src=Scene(OEM)
    names=[n for n,g in src.objects() if n.startswith(TRUNK)]
    group='T7  /  Saddle'
    old=[n for n in s.items(group) if n.startswith(('seat_','oem_'))]
    extra=[k for k in json.loads((TMP/'installed.json').read_text()) if k.startswith(('neck_ear_','fixing_neck_','fixing_front_','nut_front_'))]
    names.extend(extra)
    s.remove_meshes(group,set(old[len(names):]))
    for n,new in list(zip(old,names))+[('01_shoulder','01_saddle')]:
        if new=='01_saddle' or new in extra:
            m=part(new)
            material='MAice' if new.startswith(('01','neck_ear')) else 'MAblack'
        else:
            m=tm.Trimesh(*src.geometry(new),process=False)
            if new=='visual_trunk_base_15':
                from neck import stock_hardware
                m=stock_hardware(*src.geometry(new))[0]
            ptr=src.ptr(src.mesh(new),'Mesh','mat')
            material=src.string(src.lookup[struct.unpack_from('<Q',src.data,ptr.start)[0]],'ID','name')
        s.replace(n,m)
        struct.pack_into('<Q',s.data,s.ptr(s.mesh(n),'Mesh','mat').start,s.names[material].address)
        for kind,b in [('OB',s.names['OB'+n]),('ME',s.mesh(n))]:
            struct.pack_into('66s',s.data,s.offset(b,'ID','name'),(kind+new).encode())

def install_usb(s):
    wire='Wire • Head • I2C'
    fc='Harness • I²C'
    rk='Harness • head'
    for group,old,new,mesh,material in [
            (wire,'i2c → J1_2',LEAD,block([-150,0,120],[1,1,1]),'black'),
            (fc,'I²C • plug',FC_PLUG,elbow(True),'black'),
            (rk,'PH plug',RK_PLUG,elbow(False),'black')]:
        s.remove_meshes(group,set(s.items(group))-{old})
        s.replace(old,mesh)
        struct.pack_into('<Q',s.data,s.ptr(s.mesh(old),'Mesh','mat').start,s.names['MA'+material].address)
        for kind,b,name in [('OB',s.names['OB'+old],new),('ME',s.mesh(old),new),
                            ('GR',s.names['GR'+group],('Wire' if group==wire else 'Harness')+' • '+new)]:
            struct.pack_into('66s',s.data,s.offset(b,'ID','name'),(kind+name).encode())


def write():
    s=Scene(D/'petg_v2/WonderDuck-T7-PETG-v2.blend')
    fixed=json.loads((TMP/'installed.json').read_text())
    changed=['11_frame_bridge','02_short_beam','CF328','03_battery_shelf','10_battery_cowl',
             '13_rear_shell','battery_rear_strap','skid_rear_L','skid_rear_R','UBEC_tie_-1','UBEC_tie_1']
    changed.extend(k for k in fixed if k.startswith(('04b_servo_mount_', '06_horn_plate_', '09_servo_cover_', 'fixing_carrier_', 'nut_carrier_', 'bearing_outboard_', 'fixing_beam_', 'fixing_shelf_', '07_controller_', '08_controller_')))
    for n in changed:s.replace(n,part(n))
    s.replace('battery_rear_strap',tm.util.concatenate([part('battery_rear_strap'),part('MTF_strap')]))
    def rename(n,new):
        b=s.names['OB'+n]
        struct.pack_into('66s',s.data,s.offset(b,'ID','name'),('OB'+new).encode())
    for side,signum in [('L',1),('R',-1)]:
        for typ in ('fixing','nut'):
            n=typ+'_battery_cap_'+str(signum)
            keys=[k for k in fixed if k.startswith((typ+'_battery_cap_'+side,typ+'_skid_'+side,typ+'_bay_'+str(11*signum)+'_'))]
            if side=='R':
                keys.extend(k for k in fixed if k.startswith(typ+'_wago_'))
                if typ=='nut':keys.append('nut_rear_shell_-1')
            s.replace(n,tm.util.concatenate([part(k) for k in keys]))
            rename(n,typ+'_bay_group_'+side)
            n=typ+'_rear_shell_'+str(signum)
            if n=='nut_rear_shell_-1':
                s.replace(n,part('wago_retainer'))
                mat=s.ptr(s.mesh(n),'Mesh','mat')
                struct.pack_into('<Q',s.data,mat.start,s.names['MAice'].address)
                rename(n,'wago_retainer')
            else:s.replace(n,part(n))
    s.replace('Hardware.002',part('UBEC_Hobbywing_5A'))
    rename('Hardware.002','UBEC_Hobbywing_5A_body')
    for n,g in list(s.objects()):
        if g in ('Wire • Head • I2C','Harness • I²C','Harness • head'):continue
        if n in changed or n.startswith(('fixing_battery_cap','nut_battery_cap','fixing_rear_shell','nut_rear_shell','Hardware.002')):continue
        ob=s.names['OB'+n]
        par=s.ptr(ob,'Object','parent')
        if par and s.string(par,'ID','name')=='OBT7 | Tilt':continue
        if not s.value(s.mesh(n),'Mesh','totvert','i'):continue
        v=s.world(n)
        if g.startswith('05 • GNB'):
            if n=='PVC wrap':
                s.replace(n,part(PACK))
                rename(n,PACK)
            elif n.startswith('foil cell'):
                i=int(n[-1]) if '.' in n else 0
                b=tm.creation.cylinder(radius=10.55,height=72,sections=64)
                b.apply_transform(tm.transformations.rotation_matrix(np.pi/2,[1,0,0]))
                s.replace(n,b.apply_translation([-105+22*(i%2),0,-20+22*(i//2)]))
                rename(n,'21700_'+str(i+1))
            elif n=='silver jacket':s.replace(n,block([-117.1,0,2],[.2,62,56]))
            else:s.replace(n,block([-117.3,0,26],[.2,60,5]))
        elif n.startswith('04_arm'):
            t=n[-1]
            keys=[n,'04d_outer_ear_'+t]+[k+str(j)+'_'+t for k in ('ear_nut','ear_bolt') for j in range(2)]
            keys.extend(k for k in fixed if k.endswith('_'+t) and k.startswith(('cap','clamp_','back_')))
            meshes=[part(k) for k in keys]
            colors=np.concatenate([np.full(len(m.faces),color) for color,m in zip([0,2]+[1]*(len(meshes)-2),meshes)])
            s.replace(n,tm.util.concatenate(meshes),colors)
        elif g.startswith('Harness • Phase'):
            u=v[:,0].mean()
            s.location(n)[0]+=(DX+A[np.argmin(abs(A[:,0]-u)),0]-u)*.001
        elif n.startswith('lead_'):
            s.location(n)[0]+=DX*.001
        elif n in ('Hardware','Hardware.001') or wing(n) or g.startswith(('Harness • ESC ','Harness • HX-','HX • ','Harness • Phase')) or n.startswith(('Labc','Rabc')):
            s.location(n)[0]+=DX*.001
        else:
            route(s,n,g,v)
    s.location('T7 | Tilt')[0]=X*.001
    for key,b in s.names.items():
        if key.startswith(('GR05 • GNB','GRHarness • QS8','GRWire • QS8','OBQS8','OBgland • QS')):
            name=key.replace('GNB 6S','6S1P 21700').replace('QS8-S','XT60 main').replace('QS8','XT60').replace('gland • QS','gland • XT')
            struct.pack_into('66s',s.data,s.offset(b,'ID','name'),name.encode())
    install_usb(s)
    restore(s)
    table=np.load(TMP/'flex.npy')
    for t,sig in [('L',1),('R',-1)]:
        s.replace('05_shoe_'+t,tm.util.concatenate([part(k+'_'+t) for k in ['05_shoe','tie0','tie1']]))
        s.replace('Arc / '+t,part('Arc_'+t))
        for i in range(4):
            s.replace(f'screw_{t}{i}',part(f'T7_mount_{t}{i}'))
        for j in range(3):
            n=f'lead_{t}{j}'
            s.replace(n,part('long_'+t+str(j)))
            s.replace(f'{t}abc{2-j} → {t}abcin{2-j}',part('short_'+t+str(j)))
            animation.install(s,n,(table[:,j]*[1,sig,1]-[DX,0,0])*.001)
    s.save(FILE)
    # The lead settles against the finished scene.
    import lead
    s=Scene(FILE)
    s.replace(LEAD,lead.home(s).mesh())
    s.save(FILE)
    # Detailed ESC, battery and UBEC meshes carry several materials, so Blender installs them.
    import modules,subprocess
    modules.write_layers(TMP/'modules.npz')
    subprocess.run([os.environ.get('BLENDER','/Applications/Blender.app/Contents/MacOS/Blender'),'-b',str(FILE),'--factory-startup',
                    '--python-exit-code','1','-P',str(OUT/'src/install_modules.py'),'--',str(TMP/'modules.npz')],
                   check=True,stdout=subprocess.DEVNULL)

def verify():
    s=Scene(FILE)
    result=animation.verify(s)
    assert abs(s.location('T7 | Tilt')[0]*1000-X)<1e-4
    for n in ['wago_retainer',PACK,'UBEC_Hobbywing_5A_body','03_battery_shelf','10_battery_cowl','13_rear_shell','01_saddle','11_frame_bridge','02_short_beam','CF328','07_controller_lower','08_controller_lid']+[k+t for k in ['04_arm_esc_','05_shoe_','pin_','Arc / ','boot_'] for t in 'LR']:
        v,f=s.geometry(n)
        assert f.min()>=0 and f.max()<len(v)
        if n.startswith('04_arm'):assert abs(abs(v[:,1]).max()-217.5)<.01
    (OUT/'checks/animation.json').write_text(json.dumps(result,indent=1))
    print('animation',result['max_endpoint_error_mm'])
    assert result['max_endpoint_error_mm']<.05 and result['min_skin_mm']>=1.2 and result['max_length_error_mm']<=.2

if __name__=='__main__':
    data()
    write()
    verify()
