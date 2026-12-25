"""Inboard servo leads and phase leads in the straight-arm, neutral pose."""
from layout import *
from scipy.interpolate import CubicSpline
from prop import scene_prop
import trimesh as tm

def tube(p,r,n=14):
    t=np.gradient(p,axis=0)
    t/=np.linalg.norm(t,axis=1)[:,None]
    q=np.eye(3)[np.argmin(abs(t[0]))];u=[]
    for a in t:
        q=q-a*a.dot(q);q/=np.linalg.norm(q);u.append(q)
    u=np.array(u);v=np.cross(t,u)
    h=np.arange(n)*math.tau/n
    verts=(p[:,None,:]+r*(np.cos(h)[None,:,None]*u[:,None,:]+np.sin(h)[None,:,None]*v[:,None,:])).reshape(-1,3)
    i=np.arange(n*(len(p)-1));j=i+1-n*((i+1)%n==0)
    k=np.arange(1,n-1);l=n*(len(p)-1)
    f=np.vstack([np.c_[i,j,j+n],np.c_[i,j+n,i+n],np.c_[k*0,k+1,k],np.c_[l+k*0,k+l,k+l+1]])
    return tm.Trimesh(verts,f,process=False)

def smooth(p):
    p=np.array(p)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return CubicSpline(arc,p,axis=0)(np.linspace(0,arc[-1],round(arc[-1]/.26)+1))

def motor_line(tag,j):
    dy=j-1
    path=np.array([(47.1,71.7,52.17+dy*6.17),(43,71.7,52.17+dy*6.17),
          (32,73.4,51.1+5.8*dy),(18,81,50+4.9*dy),(5.7,94,51+dy*4.45),
          (-5.1,109,51+dy*3.8),(-13.75,136,52.65+dy*3.69),
          (-17,154-2.4*dy,58.45+dy*3.6),(-17.9,162-3.75*dy,72.2+dy*2.05),
          (-17,168-dy*3.92,85.6),(-14.1,173.3-dy*4.3,97.32),
          (-10.9,181.6-dy*4.38,118.8),(-10.6,187.1-dy*4.0,138.0),
          (-10.26,189.2-dy*3.65,148.2),(-10.7,Y-dy*3.52,153.2),(-12.5,Y-dy*3.52,155.28),(-13.83,Y-dy*3.52,155.65),(X+19.55,Y-dy*3.52,155.65)])
    path[:,1]*=sign(tag)
    p=smooth(path)
    wire=tube(p,1.42,16)
    wire.vertices[:16,0]=47.1;wire.vertices[-16:,0]=X+19.55
    return wire

def servo_line(tag,j):
    curves=json.loads((ROOT/'edf-studio/src/curves.json').read_text())
    w=next(a for a in curves if a['a']==tag+'Y'+str(j))
    v=np.array(w['points']);s=sign(tag)
    v=v[:np.flatnonzero(s*v[:,1]>62)[0]:3]
    d=j-1
    new=np.array([(-108,68,69+2.68*d),(-98,71,71.5+2.12*d),(-82,72,76.0+1.96*d),
                (-74,77,82+1.8*d),(-70,96,88+1.9*d),(-68,113.3,94+1.7*d),(-61.6,118.91,Z+1.35*d),(-56.25,119.02,Z+1.25*d)])
    new[:,1]*=s
    w=tube(smooth(np.vstack((v,new))),.46,12)
    w.vertices[-12:,0]=-56.25
    return w

if __name__=='__main__':
    for tag in 'LR':
        blade=scene_prop(tag)
        assert blade.is_volume
        np.savez(TMP/('blade_'+tag+'.npz'),v=blade.vertices,f=blade.faces)
        for func,key in [(motor_line,'lead_'),(servo_line,'servo_')]:
            for j in range(3):
                m=func(tag,j)
                np.savez(TMP/f'{key}{tag}{j}.npz',v=m.vertices,f=m.faces)
