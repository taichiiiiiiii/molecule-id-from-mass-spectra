import pandas as pd,numpy as np,importlib.util,warnings;warnings.filterwarnings('ignore')
from rdkit import RDLogger;RDLogger.DisableLog('rdApp.*')
sp=importlib.util.spec_from_file_location('m','wt_rca/scripts/validate/casmi_metric_official.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
f=pd.read_parquet('e2e_feat/repo/outputs/local_eval/sub_test/features.parquet',columns=['molecule_id','cand_key','cand_smiles','type','lib_max_sim','has_ref','is_tier','ctrl_rank','fz'])
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
import rdkit; m.install_dependencies()
lab=pd.read_csv('vis_labels.csv');lab['tk']=[m.canonicalize_smiles_to_ik14(s) for s in lab.smiles]
def k(s):
    try:return m.canonicalize_smiles_to_ik14(s)
    except Exception:return None
f['mk']=[k(s) for s in f.cand_smiles]
f=f.merge(lab[['molecule_id','tk']],on='molecule_id');f['hit']=f.mk==f.tk
f.to_parquet('feat_hit.parquet')
g=f.groupby('molecule_id')
print('type counts',f.type.value_counts().to_dict())
inpool=g.hit.any();print('truth in candidates',inpool.sum(),'/400')
t=f[f.hit].sort_values('lib_max_sim',ascending=False).drop_duplicates('molecule_id')
print('truth row type',t.type.value_counts().to_dict(),'is_tier',t.is_tier.value_counts().to_dict(),'has_ref',t.has_ref.value_counts().to_dict())
print('truth lib_max_sim describe',t.lib_max_sim.describe().round(3).to_dict())
# rank by lib_max_sim alone
f['lr']=g.lib_max_sim.rank(ascending=False,method='min')
r=f[f.hit].groupby('molecule_id').lr.min()
print('lib-only top1',(r==1).sum(),'MRR approx',(1/r).reindex(lab.molecule_id).fillna(0).mean().round(4))
f['cr']=f.ctrl_rank
r2=f[f.hit].groupby('molecule_id').cr.min();print('ctrl_rank of truth top1',(r2==1).sum(), 'MRR',(1/r2.where(r2<=25)).reindex(lab.molecule_id).fillna(0).mean().round(4))
# how many candidates tie lib_max_sim>=0.99
print('n cands with lib_max_sim>=0.99 per mol', g.lib_max_sim.apply(lambda s:(s>=0.99).sum()).describe().round(2).to_dict())
