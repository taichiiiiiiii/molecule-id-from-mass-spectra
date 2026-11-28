import pandas as pd,numpy as np,lightgbm as lgb,json,glob
d='/Users/taichi/work/molecule-id-dev/outputs/local_eval/ranker/submit_e2e_274/'
bst=lgb.Booster(model_file=d+'ranker_submit.txt');feats=bst.feature_name()
f=pd.read_parquet('feat_hit.parquet')
full=pd.concat([pd.read_parquet('e2e_feat/repo/outputs/local_eval/sub_test/features.parquet'),pd.read_parquet('e2e_feat/repo/outputs/local_eval/sub_test/parts_cc/sub_test.parquet')],axis=1)
full=full.loc[:,~full.columns.duplicated()]
X=full[feats].to_numpy(np.float64);s=bst.predict(X,num_threads=2)
f['s']=s;f['r']=f.groupby('molecule_id').s.rank(ascending=False,method='first')
r=f[f.hit].groupby('molecule_id').r.min();print('recomputed ranker truth top1',(r==1).sum(),'MRR(no dedup)',(1/r.where(r<=25)).reindex(pd.read_csv('vis_labels.csv').molecule_id).fillna(0).mean().round(4))
imp=pd.Series(bst.feature_importance('gain'),feats).sort_values(ascending=False);print((imp/imp.sum()).head(12).round(3).to_dict())
c=bst.predict(X,pred_contrib=True,num_threads=2);C=pd.DataFrame(c[:,:-1],columns=feats)
h=C[f.hit.values].mean().sort_values();print('mean contrib on truth rows (lowest)',h.head(8).round(3).to_dict());print('highest',h.tail(6).round(3).to_dict())
t=f[f.hit];top=f[f.r==1]
x=full.loc[f.hit.values,['lib_max_sim','lib_max_sim_z','lib_max_sim_dmax','fz','ctrl_rank']].describe().round(3);print(x)
# winners that beat truth
w=f.loc[(f.r==1)&(~f.hit)];print('wrong top1 lib_max_sim',w.lib_max_sim.describe().round(3).to_dict())
