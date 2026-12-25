"""Equal-length flexible motor leads, evaluated in the positive-Y arm frame."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from layout import TMP,D,X,Y,Z
OUT=D/'inboard'
A=np.array([[-53-6.6*j,164,111.] for j in range(3)])
L=np.array([100.,106.,112.])
def endpoints(deg):
    t=np.radians(deg)
    x=np.array([3.52,0.,-3.52])
    return np.column_stack((X+x*np.cos(t)+60.65*np.sin(t),np.full(3,170.45),Z-x*np.sin(t)+60.65*np.cos(t)))

def spline(n):
    k=8
    cardinal=CubicSpline(np.linspace(0,1,k+1),np.eye(k+3)[:-2],bc_type=((1,np.eye(k+3)[-2]),(1,np.eye(k+3)[-1])))
    return cardinal(np.linspace(0,1,n))
M=spline(65)
def full(interior,deg):
    return np.concatenate((A[:,None],interior.reshape(3,-1,3),endpoints(deg)[:,None],
                         L[:,None,None]*np.array([[[0,0,1],[0,1,0]]])),axis=1)
def curves(interior,deg,n=401):
    return spline(n)@full(interior,deg)

def objective(u,deg,ref,weight):
    v=full(u,deg)
    p=M@v
    g=np.zeros_like(p)
    delta=np.diff(p,axis=1)
    steps=np.linalg.norm(delta,axis=2)
    tangent=delta/steps[:,:,None]
    gap=steps.sum(1)-L
    ds=steps-L[:,None]/64
    energy=weight*gap@gap+4.*np.sum(ds*ds)
    h=(weight*gap[:,None]+4*ds)[:,:,None]*tangent
    g[:,:-1]-=h;g[:,1:]+=h
    # Bend energy and minimum bend radius target.
    dt=np.diff(tangent,axis=1)
    turn=np.linalg.norm(dt,axis=2)
    excess=np.maximum(0,turn-L[:,None]/64/14)
    energy+=14*np.sum(dt*dt)+1000*np.sum(excess**2)
    gt=(14+1000*excess/np.maximum(turn,1e-9))[:,:,None]*dt
    h=np.zeros_like(tangent)
    h[:,:-1]-=gt;h[:,1:]+=gt
    h=(h-tangent*np.sum(h*tangent,axis=2,keepdims=True))/steps[:,:,None]
    g[:,:-1]-=h;g[:,1:]+=h
    # Clearance from the servo, the pivot, and the swept prop plane.
    x,y,z=p.transpose(2,0,1)
    for xl,xr,edge,top in [(-69,-10,149,111.8),(-48,-20,174,109.6),(-79,-8,172,83.)]:
        slack=np.stack([x-xl,xr-x,edge-y,top-z])
        s=slack.argmin(0)
        m=np.maximum(0,slack.min(0))
        energy+=6*(m*m).sum()
        g[:,:,0]+=6*m*((s==0)*1.-(s==1))
        g[:,:,1]-=6*m*(s==2)
        g[:,:,2]-=6*m*(s==3)
    t=np.radians(deg)
    outward=np.array([np.sin(t),0,np.cos(t)])
    m=np.maximum(0,(p-[X,0,Z])@outward-70)
    energy+=10*(m*m).sum()
    g+=10*m[:,:,None]*outward
    m=np.maximum(0,y-168.7);m[:,-2:]=0
    energy+=4*(m*m).sum();g[:,:,1]+=4*m
    for i,j in [(0,1),(1,2),(0,2)]:
        dist=cdist(p[i],p[j])
        a,b=np.where(dist<4.65)
        diff=dist[a,b]-4.65
        energy+=6*diff@diff
        force=(6*diff/dist[a,b])[:,None]*(p[i,a]-p[j,b])
        np.add.at(g[i],a,force);np.add.at(g[j],b,-force)
    # Also keep the free span clear of the three fixed socket barrels.
    for anchor in A:
        q=p-anchor
        q[:,:,2]=np.maximum(q[:,:,2],0)
        dist=np.linalg.norm(q,axis=2)
        d=np.minimum(0,dist-5.)
        d[:,:4]=0
        energy+=5*(d*d).sum()
        g+=5*(d/np.maximum(dist,1e-6))[:,:,None]*q
    diff=u-ref
    energy+=.007*(diff@diff)
    grad=(M.T@g)[:,1:-3,:].ravel()+.007*diff
    return energy,2*grad

def optimize(deg,guess):
    ref=guess.ravel()
    u=ref
    for wt,its in [(1.,135),(60.,85)]:
        res=minimize(objective,u,args=(deg,ref,wt),jac=True,method='L-BFGS-B',options=dict(maxiter=its,maxcor=12,ftol=1e-10))
        u=res.x
    return u.reshape(3,7,3)

def generate():
    nodes={}
    guess=np.array([[[x,164,111],[x,161,122],[x+1,148,125],[x+4,132,128],[x+8,120,136],[x+13,126,150],[X+3.52*(1-j),141,155],[X+3.52*(1-j),156,155],[X+3.52*(1-j),170.45,155.65]] for j,(x,_,_) in enumerate(A)])[:,1:-1]
    nodes[0]=optimize(0,guess)
    for direction in [-1,1]:
        u=nodes[0]
        for deg in range(5,91,5):
            u=optimize(direction*deg,u)
            nodes[direction*deg]=u
            if deg%30==0:print('knot',direction*deg,flush=True)
    angles=sorted(nodes)
    np.savez(TMP/'knots.npz',deg=angles,xyz=np.stack([nodes[k] for k in angles]))
if __name__=='__main__':generate()
