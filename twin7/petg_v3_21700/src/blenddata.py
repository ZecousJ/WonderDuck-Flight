"""Read Blender 5.2 schema and named data blocks from the assembly template."""
import struct,re,math,subprocess
import numpy as np
from layout import TMP,D
from collections import namedtuple
Block=namedtuple('Block','code sd address size count start')
header=struct.Struct('<4siQqq')
class Scene:
    def __init__(self,file):
        self.data=bytearray(subprocess.check_output(['zstd','-dc',str(file)]))
        assert self.data[:17]==b'BLENDER17-01v0502'
        p=17
        self.blocks=[]
        self.changed={}
        while p<len(self.data):
            b=Block(*header.unpack_from(self.data,p),p+32)
            self.blocks.append(b)
            p=b.start+b.size
            if b.code==b'DNA1':self.schema(self.data[b.start:p])
        self.lookup={b.address:b for b in self.blocks}
        self.scope={}
        for block in self.blocks:
            if block.code!=b"DATA":local={}
            local[block.address]=block
            self.scope[block.start]=local
        self.names={self.string(b,'ID','name'):b for b in self.blocks if b.code[:2] in [b'ME',b'OB',b'KE',b'GR',b'MA']}
    def schema(self,d):
        pos=4
        def num(fmt):
            nonlocal pos
            value=struct.unpack_from('<'+fmt,d,pos)[0]
            pos+=struct.calcsize(fmt)
            return value
        def strings():
            nonlocal pos
            pos+=4
            data=[]
            for _ in range(num('I')):
                end=d.index(0,pos)
                data.append(d[pos:end].decode())
                pos=end+1
            pos=(pos+3)&~3
            return data
        names=strings()
        types=strings()
        pos+=4
        lengths=[num('H') for t in types]
        pos=((pos+3)&~3)+4
        self.types=[];self.fields={}
        for _ in range(num('I')):
            t=types[num('H')]
            self.types.append(t);off=0;self.fields[t]={}
            for _ in range(num('H')):
                tid=num('H')
                n=names[num('H')]
                width=8 if '*' in n else lengths[tid]
                size=width*math.prod(map(int,re.findall(r'\[(\d+)\]',n)))
                self.fields[t][n.split('[')[0].lstrip('*')]=(off,size,types[tid])
                off+=size
    def offset(self,b,t,k):return b.start+self.fields[t][k][0]
    def value(self,b,t,k,fmt='Q'):
        return struct.unpack_from('<'+fmt,self.data,self.offset(b,t,k))[0]
    def ptr(self,b,t,k):
        adr=self.value(b,t,k)
        if not adr:return None
        return self.scope[b.start].get(adr,self.lookup.get(adr))
    def string(self,b,t,k):
        p=self.offset(b,t,k)
        return self.data[p:self.data.index(0,p)].decode()
    def mesh(self,n):return self.ptr(self.names['OB'+n],'Object','data')

    def raw(self,b):return self.data[b.start:b.start+b.size]
    def attrs(self,b):
        q=self.ptr(b,'Mesh','attribute_storage')
        for i in range(q.count):
            a=q._replace(start=q.start+i*24)
            self.scope[a.start]=self.scope[q.start]
            n=self.raw(self.ptr(a,'Attribute','name')).strip(b'\0').decode()
            info=self.ptr(a,'Attribute','data')
            yield n,info
    def items(self,g):
        q=self.ptr(self.names['GR'+g],'Collection','gobject')
        while q:
            yield self.string(self.ptr(q,'CollectionObject','ob'),'ID','name')[2:]
            q=self.ptr(q,'CollectionObject','next')
    def keys(self,n):
        q=self.ptr(self.ptr(self.mesh(n),'Mesh','key'),'Key','block')
        while q:
            yield q
            q=self.ptr(q,'KeyBlock','next')
    def location(self,n):
        return np.frombuffer(self.data,'<f4',3,self.offset(self.names['OB'+n],'Object','loc'))
    def attr(self,n):
        return {k:self.ptr(q,'AttributeArray','data') for k,q in self.attrs(self.mesh(n)) if self.types[q.sd]=='AttributeArray'}
    def xyz(self,n):
        return np.frombuffer(self.data,'<f4',self.value(self.mesh(n),'Mesh','totvert','i')*3,self.attr(n)['position'].start).reshape(-1,3)
    def transform(self,n):
        from scipy.spatial.transform import Rotation
        ob=self.names['OB'+n]
        def prop(key,num=3):return np.frombuffer(self.data,'<f4',num,self.offset(ob,'Object',key))
        rot=Rotation.from_quat(np.roll(prop('quat',4),-1)) if self.value(ob,'Object','rotmode','h')==0 else Rotation.from_euler('xyz',prop('rot'))
        return rot.as_matrix()*prop('size')
    def world(self,n):
        m=self.matrix(n)
        return (self.xyz(n)@m[:3,:3].T+m[:3,3])*1000
    def geometry(self,n):
        b=self.mesh(n)
        a=self.attr(n)
        def ints(q):return np.frombuffer(self.data,'<i4',q.size//4,q.start)
        loops=ints(a['.corner_vert'])
        ix=ints(self.ptr(b,'Mesh','poly_offset_indices'))
        if len(loops)==(len(ix)-1)*3:f=loops.reshape(-1,3)
        else:
            rows=np.repeat(ix[:-1],np.diff(ix)-2)
            ends=np.flatnonzero(np.arange(len(loops))-np.repeat(ix[:-1],np.diff(ix))>=2)
            f=loops[np.c_[rows,ends-1,ends]]
        return self.world(n),f
    def replace(self,n,m,colors=None):
        b=self.mesh(n)
        transform=self.matrix(n)
        v=(m.vertices*.001-transform[:3,3])@np.linalg.inv(transform[:3,:3]).T
        f=m.faces
        edges=m.edges_unique
        faceedges=m.edges_unique_inverse
        sharp=np.zeros(len(edges),np.uint8)
        ids=m.faces_unique_edges
        adjacent=m.face_adjacency[m.face_adjacency_angles>.6]
        if len(adjacent):
            left,right=ids[adjacent[:,0]],ids[adjacent[:,1]]
            sharp[left[(left[:,:,None]==right[:,None,:]).any(2)]]=1
        struct.pack_into('<4i',self.data,b.start+432,len(v),len(edges),len(f),f.size)
        def change(q,data):self.changed[q.start]=data.tobytes()
        change(self.ptr(b,'Mesh','poly_offset_indices'),np.arange(len(f)+1,dtype='<i4')*3)
        values={'UVMap':np.zeros((f.size,2),'<f4'),'position':v.astype('<f4'),'.corner_vert':f.astype('<i4'),'.corner_edge':faceedges.astype('<i4'),
                '.edge_verts':edges.astype('<i4'),'sharp_edge':sharp,'custom_normal':np.zeros((f.size,2),'<i2'),
                'material_index':np.zeros(len(f),'<i4') if colors is None else colors.astype('<i4'),
                '.select_vert':np.ones(len(v),'u1'),'.select_edge':np.ones(len(edges),'u1'),
                '.select_poly':np.ones(len(f),'u1'),'sharp_face':np.zeros(len(f),'u1')}
        for k,q in self.attrs(b):
            if self.types[q.sd]=='AttributeSingle':continue
            val=values[k]
            struct.pack_into('<q',self.data,self.offset(q,'AttributeArray','size'),val.size if k=='.corner_vert' else len(val))
            change(self.ptr(q,'AttributeArray','data'),val)
    def remove_meshes(self,collection,names):
        group=self.names['GR'+collection]
        item=self.ptr(group,'Collection','gobject')
        keep=[]
        discard=set()
        while item:
            obj=self.ptr(item,'CollectionObject','ob')
            name=self.string(obj,'ID','name')[2:]
            if name in names:
                discard.add(item.start)
                for block in (obj,self.mesh(name)):
                    discard.update(q.start for q in self.scope[block.start].values())
            else:keep.append(item)
            item=self.ptr(item,'CollectionObject','next')
        struct.pack_into('<QQ',self.data,self.offset(group,'Collection','gobject'),keep[0].address,keep[-1].address)
        for i,item in enumerate(keep):
            struct.pack_into('<QQ',self.data,item.start,keep[i+1].address if i+1<len(keep) else 0,keep[i-1].address if i else 0)
        self.blocks=[b for b in self.blocks if b.start not in discard]

    def save(self,path):
        with subprocess.Popen(['zstd','-q','-f','-3','-o',str(path)],stdin=subprocess.PIPE) as z:
            z.stdin.write(self.data[:17])
            for b in self.blocks:
                if b.start in self.changed:
                    payload=self.changed[b.start]
                    z.stdin.write(header.pack(b.code,b.sd,b.address,len(payload),b.count))
                    z.stdin.write(payload)
                else:
                    z.stdin.write(header.pack(b.code,b.sd,b.address,b.size,b.count))
                    z.stdin.write(memoryview(self.data)[b.start:b.start+b.size])
            z.stdin.close()
            if z.wait():raise RuntimeError('scene compression')
    def matrix(self,n):
        ob=self.names['OB'+n]
        m=np.eye(4)
        m[:3,:3]=self.transform(n)
        m[:3,3]=self.location(n)
        parent=self.ptr(ob,'Object','parent')
        if parent:
            inv=np.frombuffer(self.data,'<f4',16,self.offset(ob,'Object','parentinv')).reshape(4,4).T
            m=self.matrix(self.string(parent,'ID','name')[2:])@inv@m
        return m
    def objects(self):
        groups={n:k[2:] for k in self.names if k.startswith('GR') for n in self.items(k[2:])}
        for k,b in self.names.items():
            if not k.startswith('OB') or self.value(b,'Object','type','h')!=1:continue
            n=k[2:]
            if groups.get(n)=='Studio':continue
            yield n,groups.get(n,'')
