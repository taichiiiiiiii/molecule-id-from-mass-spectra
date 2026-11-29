import sys,importlib.util,pandas as pd,numpy as np,warnings;warnings.filterwarnings('ignore')
from rdkit import RDLogger;RDLogger.DisableLog('rdApp.*')
sp=importlib.util.spec_from_file_location('m','wt_rca/scripts/validate/casmi_metric_official.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
lab=pd.read_csv('vis_labels.csv');sol=lab[['molecule_id','smiles']]
t=pd.read_parquet('/Users/taichi/work/molecule-id-dev/data/test.parquet')
for name in ['e2e_out','floor_out']:
    sub=pd.read_csv(f'{name}/submission.csv')
    print(name,'MRR',m.score(sol,sub,'molecule_id'))
sub=pd.read_csv('e2e_out/submission.csv').set_index('molecule_id')
rows=[]
for _,r in lab.iterrows():
    k=m.canonicalize_smiles_to_ik14(r.smiles); c=sub.loc[r.molecule_id,'smiles'].split(';')
    ks=[m.canonicalize_smiles_to_ik14(s) if s else None for s in c]
    rk=ks.index(k)+1 if k in ks else 0
    rows.append((r.molecule_id,rk))
d=pd.DataFrame(rows,columns=['molecule_id','rank']);d['rr']=np.where(d['rank']>0,1/d['rank'].clip(lower=1),0)
meta=t.groupby('molecule_id').agg(mode=('ionization_mode','first'),adduct=('adduct','first'),nspec=('spectrum_id','size'),pmz=('precursor_mz','first'),inst=('instrument_type','first'))
d=d.join(meta,on='molecule_id');d['pmz_bin']=pd.cut(d.pmz,[0,200,300,400,500,2000]);d['nspec_b']=d.nspec.clip(upper=4)
print('own MRR',d.rr.mean().round(4),'top1',(d['rank']==1).sum(),'in25',(d['rank']>0).sum(),'absent',(d['rank']==0).sum())
for c in ['mode','adduct','nspec_b','pmz_bin','inst']:
    print(d.groupby(c,observed=True).agg(n=('rr','size'),mrr=('rr','mean'),top1=('rank',lambda s:(s==1).mean()),absent=('rank',lambda s:(s==0).mean())).round(3))
print(d['rank'].value_counts().sort_index().to_dict())
d.to_csv('own_vis_ranks.csv',index=False)
