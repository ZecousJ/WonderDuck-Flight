"""Lofted, handed, three-blade appearance model. Not a flight-propeller definition."""
from layout import *
from scipy.interpolate import PchipInterpolator
import trimesh as tm
# Radius, chord, trailing offset, local angle, thickness and centerline rise.
PROFILE=np.array([
 [6.3,7.0,0,18,4.3,0],[9.5,8.8,0,27,3.46,.05],[15,11.7,-.22,31,2.45,.4],
 [23,15.4,-.9,29.5,1.87,.65],[34,17.9,-1.65,24.7,1.6,.92],
 [48,18.2,-1.09,18.2,1.28,.99],[62,16.9,.71,14.45,1.07,.91],
 [74,14.35,3.1,11.4,.95,.81],[81,12.73,5.63,9.86,.86,.6],
 [85,10.05,7.58,8.33,.79,.48],[87.5,6.92,8.26,7.45,.67,.40],
 [88.45,4.4,8.52,7.2,.54,.37],[88.88,1.43,8.71,7.05,.36,.34],[R,.19,8.71,7.,.15,.34]
])
section=PchipInterpolator(PROFILE[:,0],PROFILE[:,1:])
def loop(r,n,hand=1):
    chord,a,b,t,h=section(r)
    u=np.arange(n)*2*math.pi/n
    p=.5*(1.-np.cos(u))
    z=t*.5*np.sin(u)*(1.24-.53*p)+chord*.038*4*p*(1.-p)
    g=(p-.5)*chord
    q=math.radians(b)
    yy=g*math.cos(q)+z*math.sin(q)
    y=(yy+a)*hand;z=z*math.cos(q)-g*math.sin(q)+h
    x=np.sqrt(r*r-y*y)
    pts=np.c_[x,y,z]
    return pts if hand==1 else pts[::-1]
def blade(hand):
    rr=np.unique(np.r_[np.linspace(6.3,R,105),PROFILE[:,0],77.,78.15,80.,86.2])
    n=42
    v=np.vstack([loop(r,n,hand) for r in rr]);f=[]
    for k in range(len(rr)-1):
        for j in range(n):
            a=k*n+j;b=k*n+(j+1)%n
            f.extend([(a,b,b+n),(a,b+n,a+n)])
    for j in range(1,n-1):
        end=len(v)-n
        f.extend([(0,j+1,j),(end,end+j,end+j+1)])
    m=tm.Trimesh(v,f,process=False)
    if m.volume<0:m.invert()
    return m
def scene_prop(tag):
    s=sign(tag);m=blade(s)
    center=[X,s*(Y),HUB]
    p=tm.util.concatenate([m.copy().apply_transform(tm.transformations.rotation_matrix(math.radians(AZ[tag]+120*i),[0,0,1])) for i in range(3)])
    p.apply_translation(center)
    return p
if __name__=='__main__':
    for t in ['L','R']:
        p=scene_prop(t)
        v=p.vertices-[X,sign(t)*(Y),HUB]
        r=np.linalg.norm(v[:,:2],axis=1)
        print(t,p.is_volume,r.max(),v[:,2].min(),v[:,2].max(),v[r<=BELL_R,2].min())
