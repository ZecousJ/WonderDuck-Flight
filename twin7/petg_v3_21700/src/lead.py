"""Round USB-C lead: quasi-static shape with both exits clamped and contact against the scene.

Bending is isotropic, so no edge strain model is needed. Shapes are followed from HOME in
small joint steps, which keeps the lead on the same side of the neck as the real part.
"""
from electrical import LEAD,FC_PLUG,RK_PLUG,FC_EXIT,RK_EXIT,RK_ROT,LEAD_R,LEAD_LENGTH,LEAD_BEND
from wires import tube
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import numpy as np
import trimesh as tm

GAP=.6          # target skin clearance, mm
CLAMP=3         # nodes at each end inside the strain relief
SIDES=12
# Seed through the rear window, over the lid and into the head opening.
SEED=np.array([FC_EXIT,[-86,-13.4,83.5],[-94.8,-13.4,87],[-106.8,-13.4,88.4],[-113.6,-13.4,99],
    [-106.9,-13.4,109.6],[-88,-13.4,108],[-71,-8,100],[-54,-1,95.8],[-42,4,95],[-28,10,94],
    [-20.7,13.2,97],[-17,15,104],[-17,15,116],[-19,19,126],[-21,22,133],RK_EXIT])

def meshes(s):
    """Objects near the lead, grouped by the link that carries them."""
    from head import body
    out={}
    for n,g in s.objects():
        if n==LEAD or not s.value(s.mesh(n),'Mesh','totpoly','i'):continue
        link='head_roll' if n==RK_PLUG else body(n,g)
        if link and not (n.startswith(('p_','visual_')) or n==RK_PLUG or g.startswith('04 • Head')):continue
        v,f=s.geometry(n)
        if not link and (v[:,2].max()<55 or v[:,0].max()<-145 or abs(v[:,1]).min()>85):continue
        out[n]=(link or 'static',np.array(v,float),np.array(f))
    return out

def field(parts):
    clouds={}
    for n,(link,v,f) in parts.items():
        if n in (FC_PLUG,RK_PLUG):continue
        m=tm.Trimesh(v,f,process=False)
        area=m.area_faces.sum()
        if area<=0:continue
        p,_=tm.sample.sample_surface(m,int(np.clip(area/.09,200,400000)),seed=1)
        p=np.vstack([p,v[np.unique(f)]])
        keep=(p[:,0]>-150)&(p[:,0]<90)&(abs(p[:,1])<90)&(p[:,2]>40)
        clouds.setdefault(link,[]).append(p[keep])
    return {k:cKDTree(np.vstack(v)) for k,v in clouds.items()}

class Lead:
    def __init__(self,trees,length=LEAD_LENGTH):
        from head import home_angles
        self.trees=trees
        self.n=int(round(length/2))+1
        self.h=length/(self.n-1)
        self.rest=np.full(self.n-1,self.h)
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(SEED,axis=0),axis=1))]
        self.x=CubicSpline(s,SEED)(np.linspace(0,s[-1],self.n))
        self.pose=np.array(home_angles,float)

    def copy(self):
        from copy import copy
        q=copy(self)
        q.x,q.pose,q.rest=self.x.copy(),self.pose.copy(),self.rest.copy()
        return q

    def contact(self,x,mats):
        reach=LEAD_R+GAP
        best=np.full(len(x),np.inf)
        away=np.zeros_like(x)
        for link,tree in self.trees.items():
            m=None if link=='static' else mats[link]
            q=x if m is None else (x-m[:3,3])@m[:3,:3]
            d,j=tree.query(q,distance_upper_bound=reach+3)
            k=np.isfinite(d)&(d<best)
            if not k.any():continue
            e=(q[k]-tree.data[j[k]])/np.maximum(d[k],1e-6)[:,None]
            away[k]=e if m is None else e@m[:3,:3].T
            best[k]=d[k]
        return best,away

    def solve(self,pose,steps=400):
        from head import kinematics
        mats=kinematics(pose)
        h,n=self.h,self.n
        m=mats['head_roll']
        tip=m[:3,:3]@RK_EXIT+m[:3,3]
        axis=m[:3,:3]@RK_ROT[:,2]
        a=np.array([FC_EXIT,FC_EXIT+[0,0,h]])
        b=np.array([tip-axis*h,tip])
        rel=m@np.linalg.inv(kinematics(self.pose)['head_roll'])
        f=np.clip((np.arange(n)/(n-1)-.45)/.4,0,1)[:,None]
        x=self.x+(self.x@rel[:3,:3].T+rel[:3,3]-self.x)*f*f*(3-2*f)
        reach=LEAD_R+GAP
        inner=slice(CLAMP,n-CLAMP)
        def energy(z,stiff):
            p=np.vstack([a,z.reshape(-1,3),b])
            g=np.zeros_like(p)
            e=np.diff(p,axis=0)
            l=np.linalg.norm(e,axis=1)
            q=l-self.rest
            loss=40*q@q
            t=(80*q/np.maximum(l,1e-9))[:,None]*e
            g[1:]+=t;g[:-1]-=t
            c=p[:-2]-2*p[1:-1]+p[2:]
            k=np.linalg.norm(c,axis=1)
            over=np.maximum(0,k-h*h/(LEAD_BEND+.6))
            loss+=1.5*np.sum(c*c)+60*over@over
            t=(3+120*over/np.maximum(k,1e-9))[:,None]*c
            g[:-2]+=t;g[2:]+=t;g[1:-1]-=2*t
            loss+=2e-4*p[:,2].sum()
            g[:,2]+=2e-4
            d,away=self.contact(p[inner],mats)
            o=np.maximum(0,reach-d)
            loss+=stiff*o@o
            g[inner]-=(2*stiff*o)[:,None]*away
            return loss,g[2:-2].ravel()
        z=x[2:-2].ravel()
        for stiff in (3,30):
            z=minimize(energy,z,args=(stiff,),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,maxcor=30)).x
            p=np.vstack([a,z.reshape(-1,3),b])
            k=np.linalg.norm(p[:-2]-2*p[1:-1]+p[2:],axis=1)
            k=np.r_[k[0],(k[1:]+k[:-1])/2,k[-1]]
            self.rest=h*(1-(k/h)**2/24)   # chord of the arc
        self.x,self.pose=p,np.array(pose,float)
        return self

    def go(self,pose,step=2.5):
        start=self.pose.copy()
        k=max(1,int(np.ceil(abs(np.array(pose)-start).max()/step)))
        for i in range(1,k+1):self.solve(start+(np.array(pose)-start)*i/k)
        return self

    def curve(self,count=801):
        from head import kinematics
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.x,axis=0),axis=1))]
        end=kinematics(self.pose)['head_roll'][:3,:3]@RK_ROT[:,2]
        c=CubicSpline(s,self.x,bc_type=((1,[0,0,1]),(1,end)))
        return c(np.linspace(0,s[-1],count)),end

    def mesh(self):
        centers,end=self.curve()
        m=tube(centers,LEAD_R,SIDES)
        rings=m.vertices.reshape(-1,SIDES,3)
        angle=np.arange(SIDES)[:,None]*2*np.pi/SIDES
        for i,axis in ((0,np.array([0,0,1.])),(-1,end)):
            u=rings[i,0]-centers[i]
            u-=u.dot(axis)*axis
            u/=np.linalg.norm(u)
            rings[i]=centers[i]+LEAD_R*(np.cos(angle)*u+np.sin(angle)*np.cross(axis,u))
        return m

def inner(m):
    """Lead skin without the two end faces that seat on the strain reliefs."""
    return m.submesh([np.flatnonzero((m.faces.min(1)>=SIDES)&(m.faces.max(1)<len(m.vertices)-SIDES))],append=True)

def home(s):
    """Shape installed in the scene. Call after every other part is in place."""
    q=Lead(field(meshes(s)))
    q.solve(q.pose,1500)
    q.solve(q.pose,1500)
    return q
