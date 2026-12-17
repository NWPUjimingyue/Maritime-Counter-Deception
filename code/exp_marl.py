import pickle
from runner import run, RES, marl_tables
eps=(1000,3000,10000,30000,100000,300000,1000000)
for e in eps: marl_tables('A',None,e,1)
tasks=[('A',None,{},('MARL',(('episodes',e),)),(b,),200,87000,False,True) for e in eps for b in ('B0','DPP','B2')]
out=run(tasks,procs=2,chunk=100)
pickle.dump(out,open(f'{RES}/marlcurve_A.pkl','wb')); print('done')
