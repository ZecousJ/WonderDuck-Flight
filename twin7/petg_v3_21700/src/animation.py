"""One relative shape per integer tilt angle, with linear subframe drivers."""
import struct
import numpy as np

def driver(frame):
    return f'max(0,1-abs(frame-{frame}))'

def install(s,name,coords):
    key=s.ptr(s.mesh(name),'Mesh','key')
    anim=s.ptr(key,'Key','adt')
    first=s.ptr(anim,'AnimData','drivers')
    base=next(s.keys(name))
    target=s.ptr(base,'KeyBlock','next')
    blocks=list(s.scope[key.start].values())
    assert blocks[:3]==[key,anim,first]
    assert {s.types[q.sd] for q in blocks[2:]}=={'FCurve','BezTriple','ChannelDriver','KeyBlock','raw_data'}
    def assign(block,field,fmt,value):
        struct.pack_into('<'+fmt,s.data,s.offset(block,s.types[block.sd],field),value)
    extra=[]
    def copy(template,payload=None):
        start=len(s.data)
        data=s.raw(template) if payload is None else payload
        s.data.extend(data)
        b=template._replace(start=start,address=0x4000000000000000+start,size=len(data))
        extra.append(b)
        return b
    curves=[]
    keys=[]
    for index,vertices in enumerate(coords):
        angle=f'Tilt {index-90:+d}'
        item=copy(target if index else base)
        points=copy(s.ptr(base,'KeyBlock','data'),np.asarray(vertices,dtype='<f4').tobytes())
        assign(item,'name','64s',angle.encode())
        assign(item,'data','Q',points.address)
        assign(item,'pos','f',index*.1)
        assign(item,'uid','i',index+1)
        assign(item,'curval','f',float(index==90))
        keys.append(item)
        if not index:continue
        curve=copy(first)
        bez=copy(s.ptr(first,'FCurve','bezt'))
        path=copy(s.ptr(first,'FCurve','rna_path'),f'key_blocks["{angle}"].value\0'.encode())
        channel=copy(s.ptr(first,'FCurve','driver'))
        assign(channel,'expression','256s',driver(index+1).encode())
        for field,b in [('bezt',bez),('rna_path',path),('driver',channel)]:
            assign(curve,field,'Q',b.address)
        curves.append(curve)
    for items,parent,field in [(keys,key,'block'),(curves,anim,'drivers')]:
        for i,b in enumerate(items):
            assign(b,'prev','Q',items[i-1].address if i else 0)
            assign(b,'next','Q',items[i+1].address if i+1<len(items) else 0)
        struct.pack_into('<QQ',s.data,s.offset(parent,s.types[parent.sd],field),items[0].address,items[-1].address)
    assign(key,'refkey','Q',keys[0].address)
    assign(key,'totkey','i',len(keys))
    assign(key,'uidgen','i',len(keys)+1)
    offset=s.blocks.index(key)
    s.blocks[offset+2:offset+len(blocks)]=extra

def verify(s):
    from route import metrics,A,PITCH
    from motion import rotation
    from dimensions import X,DX
    drivers=[s.string(b,'ChannelDriver','expression') for b in s.blocks if s.types[b.sd]=='ChannelDriver']
    assert '(frame-91)*0.017453292519943295' in drivers
    samples=[]
    for t,sign in [('L',1),('R',-1)]:
        curves=[]
        for j in range(3):
            name=f'lead_{t}{j}'
            key=s.ptr(s.mesh(name),'Mesh','key')
            channel=s.ptr(s.ptr(key,'Key','adt'),'AnimData','drivers')
            centers=[]
            for i,k in enumerate(s.keys(name)):
                title=s.string(k,'KeyBlock','name')
                assert int(title.split()[-1])==i-90
                if i:
                    assert s.raw(s.ptr(channel,'FCurve','rna_path')).rstrip(b'\0').decode()==f'key_blocks["{title}"].value'
                    assert s.string(s.ptr(channel,'FCurve','driver'),'ChannelDriver','expression')==driver(i+1)
                    channel=s.ptr(channel,'FCurve','next')
                q=s.ptr(k,'KeyBlock','data')
                v=np.frombuffer(s.data,'<f4',q.size//4,q.start).reshape(-1,16,3).mean(1,dtype=float)
                centers.append((v+s.location(name))*1000)
            assert channel is None and len(centers)==181
            curves.append(centers)
        for i,p in enumerate(np.swapaxes(curves,0,1)):
            d=i-90
            end=np.array([(rotation(d)@np.array([X+PITCH*(1-j),170.45*sign,155.65,1]))[:3] for j in range(3)])
            err=max(np.linalg.norm(p[:,-1]-end,axis=1).max(),np.linalg.norm(p[:,0]-A*[1,sign,1]-[DX,0,0],axis=1).max())
            gap,_,length,*_=metrics(d,p*[1,sign,1]-[DX,0,0])
            samples.append(dict(side=t,angle_deg=d,endpoint_mm=err,skin_mm=gap,length_error_mm=length))
    return dict(method='Blender SDNA key, RNA path and driver readback. Unit triangular basis at each integer frame.',
        driver_count=len(drivers),samples=samples,min_skin_mm=min(r['skin_mm'] for r in samples),
        max_length_error_mm=max(r['length_error_mm'] for r in samples),max_endpoint_error_mm=max(r['endpoint_mm'] for r in samples))
