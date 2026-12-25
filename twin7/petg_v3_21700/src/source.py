from layout import *
from link import cq,mesh
from assembly import bounds

OUT=D/'petg_v3_21700'
BASE=D/'petg_v2'
def read(k):
    return cq.Shape.importBrep(str(TMP/(k+'.brep')))

if __name__=='__main__':
    stock=cq.Assembly.load(str(ROOT/'cad/backpack.step'))
    saddle=next(b.located(loc) for b,n,loc,_ in stock if n.endswith('/01_saddle'))
    saddle.exportBrep(str(TMP/'01_saddle_base.brep'))
    data={}
    for a,n,loc,c in cq.Assembly.load(str(BASE/'cad/T7-PETG-v2.step')):
        k=n.split('/')[-1]
        b=a.located(loc)
        data[k]=dict(box=bounds(b).tolist(),volume=b.Volume(),center=b.Center().toTuple(),color=c.toTuple() if c else None)
        b.exportBrep(str(TMP/(k+'.brep')))
    (TMP/'source.json').write_text(json.dumps(data))
