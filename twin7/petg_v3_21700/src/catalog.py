"""Export individual catalogue components from the installed assembly."""
from source import cq,OUT,TMP,BASE
catalogue={p.stem for p in (BASE/'cad').glob('*.step')}
neck=cq.Assembly(name='neck')
for shape,path,loc,_ in cq.Assembly.load(str(OUT/'cad/T7-PETG-v3-21700.step')):
    key=path.split('/')[-1]
    if key.startswith(('back_bolt1_','back_nut1_')) or (key in catalogue and key.startswith(('CF328','clamp_','d_nut','ear_nut','fixing_hub_lock_','lock','motor_','nut_','pin_R','prop_','tie'))):
        cq.exporters.export(shape.located(loc),str(OUT/'cad'/(key+'.step')))
    if key.startswith(('01_saddle','neck_ear_','fixing_neck_','fixing_front_','nut_front_')):
        neck.add(shape,loc=loc,name=key)
        if key=='01_saddle':
            cq.exporters.export(shape.located(loc),str(OUT/'cad/neck-study-saddle.step'))
neck.export(str(OUT/'cad/neck-study.step'))
(TMP/'catalog.done').touch()
