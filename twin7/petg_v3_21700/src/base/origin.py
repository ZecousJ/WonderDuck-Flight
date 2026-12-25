"""WonderDuck assembly nodes in the same local millimetre frames as the kinematic joints."""
import json, os, struct, mmap
from pathlib import Path
import numpy as np
import trimesh as tm
from stock import BODIES, transform

BASE = Path(__file__).resolve().parents[1]
GROUPS = {
    'WonderDuck':'trunk_base','低脖子':'head_pitch','低头':'neck_pitch','转头':'head_roll','张嘴':'mouth',
    '转左腿':'left_hip_yaw','转右腿':'right_hip_yaw',
    **{s+str(i):p+'_'+a for s,p in [('左','left'),('右','right')] for i,a in enumerate(['hip_roll','hip_pitch','knee','ankle'],1)}
}

class Original:
    def __init__(self,path):
        reg=json.loads((BASE/'src/visual-registration.json').read_text())
        frames={}
        for b in BODIES:
            frames[b['name']]=frames.get(b['parent'],np.eye(4))@transform(b['pos'],b['quat'])
        cad=np.eye(4)
        cad[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]]
        cad[:3,3]=np.array(reg['shift'])*1000
        self.file=open(path,'rb')
        self.data=mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ)
        size=struct.unpack_from('<I',self.data,12)[0]
        self.tree=json.loads(self.data[20:20+size])
        self.offset=28+size
        self.nodes={}
        def visit(i,parent,b):
            node=self.tree['nodes'][i]
            name=node.get('name','')
            b=GROUPS.get(name,b)
            if name in reg['headYawNodes']: b='head_yaw'
            t=transform(node.get('translation',[0]*3),np.roll(node.get('rotation',[0,0,0,1]),1))
            t[:3,:3]*=node.get('scale',[1]*3)
            t=parent@t
            if 'mesh' in node:
                prim=self.tree['meshes'][node['mesh']]['primitives']
                self.nodes[i]=(name,b,prim,np.linalg.inv(frames[b])@cad@t)
            for j in node.get('children',[]):visit(j,t,b)
        for i in self.tree['scenes'][self.tree.get('scene',0)]['nodes']:visit(i,np.eye(4),'trunk_base')
    def arr(self,i):
        a=self.tree['accessors'][i]
        v=self.tree['bufferViews'][a['bufferView']]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        cols={'VEC3':3,'SCALAR':1}[a['type']]
        return np.ndarray((a['count'],cols),dtype=dtype,buffer=self.data,offset=self.offset+v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',cols*dtype.itemsize),dtype.itemsize))
    def raw(self,i):
        _,_,prims,t=self.nodes[i]
        vs=[]; fs=[];n=0
        for q in prims:
            v=self.arr(q['attributes']['POSITION']).astype(float)*1000
            vs.append(v@t[:3,:3].T+t[:3,3])
            f=self.arr(q['indices']).reshape(-1,3).astype(np.int32)
            fs.append((f if np.linalg.det(t[:3,:3])>0 else f[:,::-1])+n)
            n+=len(v)
        return np.vstack(vs),np.vstack(fs)
    def mesh(self,i):
        v,f=self.raw(i)
        m=tm.Trimesh(v,f,process=False)
        m.merge_vertices(digits_vertex=5)
        m.update_faces(m.unique_faces() & m.nondegenerate_faces(height=1e-7))
        m.remove_unreferenced_vertices()
        if m.volume<0:m.invert()
        return m

def closed_shell(m,i):
    """Sew coincident CAD seams, preserving the original bore polygons."""
    from scipy.spatial import cKDTree
    if i==1440:
        # The export has a second coplanar facet hanging off the inner lip.
        n=m.face_normals
        q=m.triangles_center
        patch=(q[:,0]>17.47)&(q[:,0]<18.7)&(q[:,1]<-17.156)&(q[:,1]>-19.16)&(q[:,2]>30.12)&(q[:,2]<31.71)&(n[:,0]<-.792)&(n[:,0]>-.794)
        assert patch.sum()==3
        m.update_faces(~patch)
        m.remove_unreferenced_vertices()
    edges,c=np.unique(m.edges_sorted,axis=0,return_counts=True)
    ids=np.unique(edges[c!=2])
    ref=np.arange(len(m.vertices))
    for a,b in sorted(cKDTree(m.vertices[ids]).query_pairs(.002)):
        ia,ib=ref[ids[a]],ref[ids[b]]
        ref[ref==max(ia,ib)]=min(ia,ib)
    m=tm.Trimesh(m.vertices,ref[m.faces],process=False)
    m.update_faces(m.nondegenerate_faces(height=1.e-7)&m.unique_faces())
    m.remove_unreferenced_vertices()
    if i==866:
        # Match both subdivisions of the straight rear lip of the moving bill.
        e,c=np.unique(m.edges_sorted,axis=0,return_counts=True)
        boundary=e[c==1]
        ids=np.unique(boundary)
        assert np.ptp(m.vertices[ids][:,[0,2]],axis=0).max()<.0001
        faces=m.faces.tolist()
        for a,b in boundary:
            u,v=m.vertices[[a,b],1]
            t=(m.vertices[ids,1]-u)/(v-u)
            inside=ids[(t>0)&(t<1)]
            if not len(inside): continue
            j=next(k for k,f in enumerate(faces) if a in f and b in f)
            f=faces.pop(j)
            r=f[3-f.index(a)-f.index(b)]
            if f[(f.index(a)+1)%3]!=b: a,b=b,a
            path=sorted([a,b,*inside],key=lambda k:m.vertices[k,1],reverse=bool(m.vertices[a,1]>m.vertices[b,1]))
            faces.extend([s,t,r] for s,t in zip(path,path[1:]))
        m.faces=faces
    assert m.is_volume and m.body_count==1, (i,m.euler_number)
    return m

if __name__=='__main__':
    from parts import PARTS
    src=Original(os.environ['WD_CAD'])
    folder=BASE/'reference'
    folder.mkdir(exist_ok=True)
    for i,p in PARTS.items():
        n,b,_,_=src.nodes[i]
        assert b==p.body
        m=closed_shell(src.mesh(i),i)
        np.savez_compressed(folder/f'{i}.npz',v=m.vertices,f=m.faces,node=n)
        print(i,n,b,len(m.faces),round(m.volume,3),flush=True)
