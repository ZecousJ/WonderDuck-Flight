"""Orthographic studio views from Blender mesh blocks with a CPU depth buffer."""
from scene import Scene,FILE,OUT,rotation,tm,DX
import numpy as np
from numba import njit
from PIL import Image,ImageFilter
import json,sys
colors=dict(yellow='ffb313',orange='ffad0b',amber='eb8511',graphite='393e45',black='22272c',bridge='535e69',carbon='282c32',ivory='f4f1e5',prop='414953',skirt='353b41',coil='e1894c',wire='353b43',rim='89909a',alloy='bec8cf',hub='4b5058',steel='b9c0c8',tin='bab8ac',pupil='0c1318',iris='2783a7',optic='132335',lens='1d3948',ice='79d0dd',clear='163449',w0='2e353d',w1='b03420',w2='e89d1a',pcb='255c57',case='363a3e',board='31765c',crimson='c93c30',gold='f4b93d',bearing='57606c',solder='949793',boot='343940')
def rgb(c):return tuple(bytes.fromhex(c))
def objects(s):
    for n,g in s.objects():
        b=s.mesh(n)
        if s.value(b,'Mesh','totpoly','i')==0:continue
        v,f=s.geometry(n)
        p=s.ptr(s.names['OB'+n],'Object','parent')
        moving=p and s.string(p,'ID','name')=='OBT7 | Tilt'
        mat=s.ptr(b,'Mesh','mat')
        tones=[]
        if mat:
            for ptr in np.frombuffer(s.raw(mat),'<u8'):
                name=s.string(s.lookup[ptr],'ID','name')[2:] if ptr else ''
                tone=colors.get(name.split(' • ')[-1].split(' / ')[-1],'a3acb3' if n.startswith(('nut','fixing','bearing')) else '40474e')
                if '黄' in name or n.startswith('08_controller'):tone='ffb713'
                if '白' in name:tone='f9f5eb'
                if '黑' in name:tone='303438'
                tones.append(rgb(tone))
        if n.startswith('lead_'):tones=[rgb(['ff8f22','31c4c4','a595fd'][int(n[-1])])]
        if n.startswith(('07_controller','11_frame','04b','03_battery','09_servo')):tones=[rgb('485464')]
        if n.startswith('neck_ear_'):tones=[rgb('21aba2')]
        if n=='01_saddle':tones=[rgb('41bfc9')]
        if n=='wago_retainer':tones=[rgb('26b4aa')]
        if n.startswith('221 • body'):tones=[rgb('d9e4e9')]
        if n.startswith(('221 • lever','lever • rib')):tones=[rgb('ff760e')]
        if n.startswith('221 • wire entry'):tones=[rgb('2e3e4a')]
        if n.startswith('221 • cage'):tones=[rgb('b47145')]
        if n.startswith('battery_6S'):tones=[rgb('167c8e')]
        if n=='silver jacket':tones=[rgb('29a1ac')]
        if n=='hazard stripe':tones=[rgb('ffb51b')]
        if n.startswith('skid_rear'):tones=[rgb('353d49')]
        if n.startswith(('10_battery','13_rear')):tones=[rgb('e8a319')]
        if n.startswith('UBEC_Hobby'):tones=[rgb('31718c')]
        if n.startswith('fixing_bay'):tones=[rgb('ced5da')]
        if g.startswith('Harness • XT60 main'):tones=[rgb('f49b18')]
        if g.startswith('Wire • Battery'):tones=[rgb('c72b21' if 'battP' in n else '303844')]
        if not tones:tones=[rgb('565e67')]
        c=np.tile(np.array(tones[0],np.uint8),(len(f),1))
        if len(tones)>1 and 'material_index' in s.attr(n):
            q=s.attr(n)['material_index']
            ids=np.frombuffer(s.raw(q),'<i4')
            if len(ids)==len(f):c=np.array(tones,np.uint8)[ids]
        yield n,v,f,c,bool(moving)
@njit
def raster(v,faces,c,z,img,light):
    h,w=z.shape
    for i in range(len(faces)):
        a,b,d=faces[i]
        x,y,r=v[a]
        u,t,k=v[b]
        j,l,m=v[d]
        x0=max(0,int(min(x,u,j)))
        x1=min(w-1,int(max(x,u,j)))
        y0=max(0,int(min(y,t,l)))
        y1=min(h-1,int(max(y,t,l)))
        if x0>x1 or y0>y1:continue
        u-=x;t-=y;k-=r;j-=x;l-=y;m-=r
        det=u*l-j*t
        if abs(det)<1e-8:continue
        nx=(t*m-k*l)/det;ny=(k*j-u*m)/det
        nz=1/np.sqrt(1+nx*nx+ny*ny)
        nx*=nz;ny*=nz
        diffuse=max(0,nx*light[0]+ny*light[1]+nz*light[2])
        shade=.53+.59*diffuse+.14*max(0,-ny)+.13*max(0,nx)
        shine=55*max(0,-.22*nx-.36*ny+.905*nz)**35+22*(1-nz)**4
        for yy in range(y0,y1+1):
            for xx in range(x0,x1+1):
                dx=xx+.5-x;dy=yy+.5-y
                q=(dx*l-dy*j)/det
                e=(dy*u-dx*t)/det
                if q>=0 and e>=0 and q+e<=1:
                    depth=r+q*k+e*m
                    if depth>z[yy,xx]:
                        z[yy,xx]=depth
                        for ch in range(3):img[yy,xx,ch]=min(255,shade*c[i,ch]+shine)
@njit
def finish(z,img,radius,dark):
    h,w=z.shape
    for y in range(h):
        for x in range(w):
            z0=z[y,x]
            if z0<-1e5:
                b=(37 if dark else 241)-16*(y/h-.3)-10*((x/w-.5)**2)
                img[y,x,0]=b-6
                img[y,x,1]=b
                img[y,x,2]=b+(9 if dark else 2)
                continue
            occ=0.
            for i in range(12):
                a=6.2831853*i/12
                shadow=0.
                for r in (2.,radius*.25,radius*.65,radius*1.5):
                    xx=x+round(r*np.cos(a));yy=y+round(r*np.sin(a))
                    if xx<0 or yy<0 or xx>=w or yy>=h:continue
                    diff=z[yy,xx]-z0
                    if diff>r*.35:shadow=max(shadow,min(1.,diff/r-.35)*radius/(radius+diff))
                occ+=shadow
            for ch in range(3):img[y,x,ch]*=1-.055*occ

def view(items,leads,name,direction,target,span,width,height,d=0,dark=False):
    eye=np.array(direction,float)
    eye/=np.linalg.norm(eye)
    right=np.cross([0,0,1],eye)
    right/=np.linalg.norm(right)
    down=np.cross(right,eye)
    scale=width/span
    mat=np.array([right,down,eye]).T*scale
    z=np.full((height,width),-1e6,np.float32)
    img=np.empty((height,width,3),np.uint8)
    tr=rotation(d)
    for n,v,f,c,moving in items:
        if d and moving:v=v@tr[:3,:3].T+tr[:3,3]
        if n.startswith('lead_'):v=leads[(d,n)]
        p=(v-target)@mat+[width/2,height/2,0]
        raster(p,f,c,z,img,np.array([-.42,-.74,.53]))
    finish(z,img,scale*3,dark)
    pic=Image.fromarray(img)
    pic=pic.resize((width//2,height//2),Image.Resampling.LANCZOS)
    if name=='panel':return pic
    pic.save(OUT/'views'/(name+'.png'))
    print(name,pic.size,flush=True)

if __name__=='__main__':
    s=Scene(FILE)
    items=list(objects(s))
    leads={}
    for n,*_ in items:
        if n.startswith('lead_'):
            for i,k in enumerate(s.keys(n)):
                if i in (0,90,180):
                    q=s.ptr(k,'KeyBlock','data')
                    leads[i-90,n]=np.frombuffer(s.raw(q),'<f4').reshape(-1,3)*1000+[DX,0,0]
    print('meshes',len(items),np.vstack([v.min(0) for _,v,*_ in items]).min(0),np.vstack([v.max(0) for _,v,*_ in items]).max(0),flush=True)
    views={'hero':((1,-.49,.52),(-26,0,64),695,4800,3400,0,True),
           'inner':((-.80,-.63,.48),(-45,145,114),239,4000,3100),
           'top':((.01,0,1),(-35,0,70),660,4320,3024)}
    for n,d in [('minus',-90),('zero',0),('plus',90)]:
        views[n]=((-.16,1,.065),(-48,0,49),478,3840,3240,d)
    views['bottom']=((-.41,-.12,-1),(-42,0,40),648,4320,3024)
    if len(sys.argv)==1 or 'usb_c' in sys.argv:
        groups=dict(s.objects())
        detail=[q for q in items if groups[q[0]].startswith(('01','02','04','Harness • USB-C','Wire • USB-C'))
                or q[0].startswith(('07_controller','08_controller','p_neck_pitch','p_head_yaw'))]
        view(detail,{},'usb_c',(-.66,-1,.32),(-44,2,108),134,3600,2600,0,True)
    if len(sys.argv)==1 or 'saddle' in sys.argv:
        mount=[item for item in items if item[0].startswith(('p_trunk_base_','visual_trunk_base_','01_saddle',
               '11_frame','fixing_saddle','nut_saddle','fixing_frame','neck_ear_','fixing_neck_','nut_front_','fixing_front_'))]
        view(mount,{},'saddle',(.85,-1,.33),(-26,0,13),169,4200,3300,0,True)
    if len(sys.argv)==1 or 'rear' in sys.argv:
        from PIL import ImageFont,ImageDraw
        sheet=Image.new('RGB',(3200,3000),'#142735')
        draw=ImageDraw.Draw(sheet)
        font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',46)
        sub=ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc',30)
        mounted=view(items,leads,'panel',(-1,.23,.17),(-109,0,6),235,3200,2560)
        opened=[]
        for item in items:
            n,v,f,c,moving=item
            if n.startswith(('13_rear_shell','fixing_rear_shell','battery_rear_strap','battP','battG','bal','XH','XT60','gland • XT')):continue
            if n.startswith(('battery_6S','silver jacket','hazard stripe','21700_')):v=v-[39,0,0]
            opened.append((n,v,f,c,moving))
        service=view(opened,leads,'panel',(-1,1.12,.52),(-112,0,7),224,3200,2560)
        installed=view(items,leads,'panel',(-.18,-1,.23),(-107,-67,2.5),70,3200,2560)
        detail=[]
        groups=dict(s.objects())
        for n,v,f,c,moving in items:
            g=groups[n]
            if n=='03_battery_shelf' or g in ('Harness • WAGO A','Harness • WAGO +'):
                if g=='Harness • WAGO A' and n.startswith(('221 • lever','lever • rib')) and abs(v[:,0].mean()+93)<.1:
                    v=np.column_stack((v[:,0],v[:,2]+4-53.27,-4-(v[:,1]+53.27)))
                detail.append((n,v,f,c,moving))
            if n=='wago_retainer':
                detail.append((n,v-[0,15,0],f,c,moving))
            if n in ('fixing_bay_group_R','nut_bay_group_R'):
                select=(v[f][:,:,0].max(1)<-123)&(v[f][:,:,1].max(1)<-60)
                shift=15 if n.startswith('fixing') else 0
                detail.append((n,v-[0,shift,0],f[select],c[select],moving))
        channels=view(detail,leads,'panel',(-.56,-1,.53),(-106,-68,3),77,3200,2560)
        for i,(pic,title,description) in enumerate([
            (installed,'01    −Y 侧  /  WAGO 221-413 × 4','上层  +  ·  C      下层  B  ·  A      两颗 M3×12 从防撞架窗口锁紧'),
            (channels,'02    四格滑槽  /  压条外移 15 mm','移去 B、C 和右防撞架，A 中间扳手翻起 90°，进入上层让位窗'),
            (mounted,'03    后视  /  锁紧','XT60 主电源    ·    XH 7P 平衡头    ·    双 M3 后壳'),
            (service,'04    换电  /  向后抽出 39 mm','+Y 侧挂 UBEC    ·    双扎带    ·    M3 贯穿防撞架')]):
            x,y=1600*(i%2),1500*(i//2)
            sheet.paste(pic,(x,y))
            draw.text((x+68,y+1324),title,font=font,fill='#f5c15d')
            draw.text((x+68,y+1405),description,font=sub,fill='#e5edf1')
        draw.line((1598,0,1598,3000),fill='#142735',width=6)
        sheet.save(OUT/'views/rear.png')
    for name,args in views.items():
        if len(sys.argv)==1 or name in sys.argv:view(items,leads,name,*args)
