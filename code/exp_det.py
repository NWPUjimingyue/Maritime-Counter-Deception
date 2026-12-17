# R1 observation streams for detection comparison and theory verification
import pickle
from runner import run, RES
tasks=[('A',None,{},('R1',),('B0',),3000,70000,True,False)]
for b in ('B2','B2-A','B1','DPP'):
    tasks.append(('A',None,{},('R1',),(b,),1000,71000,True,False))
out=run(tasks,procs=2,chunk=250)
for k,v in out.items():
    for r in v['res']:
        for kk in ('mu','llr','surpr','ent'): r.pop(kk,None)
pickle.dump(out,open(f'{RES}/streams_A.pkl','wb')); print('done')
