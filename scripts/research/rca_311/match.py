import pandas as pd, numpy as np
t=pd.read_parquet('/Users/taichi/work/molecule-id-dev/data/test.parquet')
tr=pd.read_parquet('/Users/taichi/work/molecule-id-dev/data/train.parquet',columns=['inchikey14','normalized_smiles','precursor_mz','adduct','ms2_mzs','ms2_normalized_intensities','base_peak_intensity'])
tr['pk']=tr.precursor_mz.round(4).astype(str)+'|'+tr.base_peak_intensity.round(1).astype(str)
t['pk']=t.precursor_mz.round(4).astype(str)+'|'+t.base_peak_intensity.round(1).astype(str)
m=t.merge(tr[['pk','inchikey14','normalized_smiles','ms2_mzs']],on='pk',how='left',suffixes=('','_tr'))
m['peq']=[ (isinstance(b,np.ndarray) and len(a)==len(b) and np.allclose(a,b)) for a,b in zip(m.ms2_mzs,m.ms2_mzs_tr)]
m=m[m.peq]
print('spectra matched',m.spectrum_id.nunique(),'/',len(t))
g=m.groupby('molecule_id').inchikey14.agg(lambda s:sorted(set(s)))
print('mols matched',len(g),'/',t.molecule_id.nunique(),'ambiguous',sum(len(x)>1 for x in g))
lab=m.groupby('molecule_id').agg(ik14=('inchikey14',lambda s:s.mode()[0]),smiles=('normalized_smiles','first'))
lab.to_csv('vis_labels.csv')
