import sys,pandas as pd,numpy as np
R='/Users/taichi/work/molecule-id-dev'
sys.path[:0]=[R+'/scripts/ranker',R+'/scripts/local_eval',R+'/scripts/validate',R]
import lambdarank_oof as LR
from pathlib import Path
d=pd.read_parquet(R+'/outputs/local_eval/features/dev_b8_cc.parquet',columns=['set','type','molecule_id','cand_smiles','has_ref','lib_max_sim','ctrl_rank','query_fold'])
tr=LR.load_truth(d,Path(R+'/outputs/local_eval'))
print(len(d),d.has_ref.sum());d=d[d.has_ref==1].reset_index(drop=True);d["y"]=LR.make_labels(d,tr)
pos=d[d.y==1];neg=d[d.y==0];print('pos with ref',len(pos),'of 2835 dev positives; neg with ref',len(neg))
print('dev pos',len(pos),'has_ref pos',pos.has_ref.mean().round(4),'neg',neg.has_ref.mean().round(4))
print('lib>=0.99 pos',(pos.lib_max_sim>=0.99).mean().round(4),'neg',(neg.lib_max_sim>=0.99).mean().round(4))
print('by set',pos.groupby('set').has_ref.mean().round(3).to_dict())
