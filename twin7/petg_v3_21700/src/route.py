import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from layout import TMP,D,X,Y,Z
OUT=D/'petg_v3_21700'
A=np.array([[-57.5+7.7*(1-j),154.,109.] for j in range(3)])
L=np.array([83.,88.,93.])
def endpoints(deg):
    t=np.radians(deg)
    x=np.array([4.18,0.,-4.18])
    return np.column_stack((X+x*np.cos(t)+31*np.sin(t),np.full(3,161.45),Z-x*np.sin(t)+31*np.cos(t)))
def spline(n,order=0):
    k=10
    cardinal=CubicSpline(np.linspace(0,1,k+1),np.eye(k+3)[:-2],bc_type=((1,np.eye(k+3)[-2]),(1,np.eye(k+3)[-1])))
    return cardinal(np.linspace(0,1,n),order)
M=spline(65)
V=spline(41,1)/100
B=spline(41,2)/10000
def full(interior,deg):
    return np.concatenate((A[:,None],interior.reshape(3,-1,3),endpoints(deg)[:,None],
                         L[:,None,None]*np.array([[[0,0,1],[np.sin(np.radians(deg)),0,np.cos(np.radians(deg))]]])),axis=1)
def curves(interior,deg,n=301):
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
    excess=np.maximum(0,turn-L[:,None]/64/12.6)
    energy+=14*np.sum(dt*dt)+600*np.sum(excess**2)
    gt=(14+600*excess/np.maximum(turn,1e-9))[:,:,None]*dt
    h=np.zeros_like(tangent)
    h[:,:-1]-=gt;h[:,1:]+=gt
    h=(h-tangent*np.sum(h*tangent,axis=2,keepdims=True))/steps[:,:,None]
    g[:,:-1]-=h;g[:,1:]+=h
    x,y,z=p.transpose(2,0,1)
    for xl,xr,edge,top in [(-69,-9,144,110.8),(-48.5,-20.5,161.7,108.8),(-46.2,-22.8,167,106.8),(-80,-9,173,82.),(-38.7,-30.3,174,99.)]:
        slack=np.stack([x-xl,xr-x,edge-y,top-z])
        s=slack.argmin(0)
        m=np.maximum(0,slack.min(0))
        energy+=35*(m*m).sum()
        g[:,:,0]+=35*m*((s==0)*1.-(s==1))
        g[:,:,1]-=35*m*(s==2)
        g[:,:,2]-=35*m*(s==3)
    t=np.radians(deg)
    outward=np.array([np.sin(t),0,np.cos(t)])
    m=np.maximum(0,(p-[X,0,Z])@outward-35.35)
    energy+=110*(m*m).sum()
    g+=110*m[:,:,None]*outward
    m=np.maximum(0,y-170)
    energy+=25*(m*m).sum()
    g[:,:,1]+=25*m
    for i,j in [(0,1),(1,2),(0,2)]:
        dist=cdist(p[i],p[j])
        a,b=np.where(dist<4.32)
        diff=dist[a,b]-4.32
        energy+=40*diff@diff
        force=(40*diff/dist[a,b])[:,None]*(p[i,a]-p[j,b])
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
    energy+=.002*(diff@diff)
    vel,acc=V@v,B@v
    speed2=(vel*vel).sum(2,keepdims=True)
    dot=(vel*acc).sum(2,keepdims=True)/speed2
    normal=acc-dot*vel
    length=np.linalg.norm(normal,axis=2,keepdims=True)
    excess=np.maximum(0,length-speed2/10.9)
    energy+=35000*(excess**2).sum()
    ga=35000*excess*normal/np.maximum(length,1e-10)
    gv=-dot*ga-70000*excess*vel/10.9
    grad=(B.T@ga+V.T@gv+M.T@g)[:,1:-3,:].ravel()+.002*diff
    return energy,2*grad

def optimize(deg,guess):
    ref=guess.ravel()
    u=ref
    for wt,its in [(1.,205),(100.,135)]:
        res=minimize(objective,u,args=(deg,ref,wt),jac=True,method='L-BFGS-B',options=dict(maxiter=its,maxcor=12,ftol=1e-10))
        u=res.x
    return u.reshape(3,9,3)

def generate():
    nodes={}
    guess=np.array([[[x,154,117],[x,151,126],[x+6,145,131],[x+15,140,131],[x+22,139,125],[X+6-5*j,143,117],[X+5-5*j,151,112],[X+5-5*j,161,111],[X+5-5*j,167,118]] for j,(x,_,_) in enumerate(A)])
    nodes[0]=optimize(0,guess)
    for direction in [-1,1]:
        u=nodes[0]
        for deg in range(1,91):
            u=optimize(direction*deg,u)
            nodes[direction*deg]=u
            if deg%30==0:print('knot',direction*deg,flush=True)
    angles=sorted(nodes)
    np.savez(TMP/'knots.npz',deg=angles,xyz=np.stack([nodes[k] for k in angles]))

PITCH=4.18
EXIT=126.
RADIUS=9.
BEND_Z=155.65-RADIUS
TIED=BEND_Z-EXIT+RADIUS*np.pi/2

def paths():
    n=np.load(TMP/'knots.npz')
    f=CubicSpline(n['deg'],n['xyz'])
    a=np.linspace(0,np.pi/2,51)[1:]
    rise=np.r_[np.linspace(EXIT,BEND_Z,71)[1:],BEND_Z+RADIUS*np.sin(a)]-EXIT
    dy=np.r_[np.zeros(70),RADIUS*(1-np.cos(a))]
    for d in range(-90,91):
        v=curves(f(d),d)
        t=np.radians(d)
        tied=v[:,-1:]+np.column_stack((rise*np.sin(t),dy,rise*np.cos(t)))
        yield d,np.concatenate([v,tied],axis=1)

def metrics(d,v):
    delta=np.diff(v,axis=1)
    ds=np.linalg.norm(delta,axis=2)
    radius=(ds[:,1:]+ds[:,:-1])*.5/np.maximum(1e-10,np.linalg.norm(np.diff(delta/ds[:,:,None],axis=1),axis=2))
    spacing=min(cdist(v[i],v[j]).min() for i,j in [(0,1),(1,2),(0,2)])
    a=np.radians(d)
    h=Z+(v-[X,Y,Z])@[np.sin(a),0,np.cos(a)]
    return [spacing-2.84,radius.min(),abs(ds.sum(1)-L-TIED).max(),172.45-1.42-h[:,:301].max(),
            172.45-1.42-h[:,300:].max(),h[:,300:].max(),radius[:,:300].min()]
if __name__=='__main__':
    generate()
    m=np.array([metrics(d,p) for d,p in paths()])
    print(m.min(0),m.max(0),m.argmin(0)-90,m.argmax(0)-90)
