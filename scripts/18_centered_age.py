"""Official centred five-year age harmonisation with a frozen source model."""
from pathlib import Path
import importlib.util,json,os
import numpy as np,pandas as pd
from xgboost import XGBClassifier
R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('analysis',R/'scripts/02_analyse.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
d=pd.read_parquet(R/'data/mimic_predictions.parquet');model=XGBClassifier();model.load_model(R/'models/inspire_xgb.json');cal=json.loads((R/'models/calibration.json').read_text())
c=d.copy();c.age=np.clip(5*np.floor((c.age+2.5)/5),20,90)
p=a.applycal(model.predict_proba(c[cal['features']].astype(float))[:,1],[cal['alpha'],cal['beta']])
rows=[];summary={'rule':'clip(5*floor((age+2.5)/5),20,90)','model_refitted':False,'source_calibration_frozen':True,'bootstrap':1000,'bootstrap_seed':42001}
for name,mask in [('test',d.partition.eq('test').to_numpy()),('all',np.ones(len(d),dtype=bool))]:
 rows.append(a.evaluate('mimic_age_centered_'+name,d.loc[mask,'aki'],p[mask]));change=np.abs(p[mask]-d.loc[mask,'p'].to_numpy());summary[name]={'n':int(mask.sum()),'predictions_changed':int((change>1e-12).sum()),'changed_pct':float((change>1e-12).mean()*100),'max_abs_change':float(change.max())}
pd.DataFrame(rows).to_csv(R/'results/age_centered_performance.csv',index=False)
(R/'results/age_centered_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

# Frozen-prediction sensitivity to the source age-support limit.
# MIMIC ages are calculated from shifted anchor fields; this is not exact chronological age.
rows=[];support={'rule':'computed MIMIC age <= 90','source_age_support':[18,90],'refitted':False,'bootstrap':1000,'bootstrap_seed':42001}
for name,mask in [('test',d.partition.eq('test').to_numpy()),('all',np.ones(len(d),dtype=bool))]:
 keep=mask & d.age.le(90).to_numpy();excluded=mask & d.age.gt(90).to_numpy()
 rows.append(a.evaluate('mimic_age_le90_'+name,d.loc[keep,'aki'],d.loc[keep,'p']))
 support[name]={'original_n':int(mask.sum()),'retained_n':int(keep.sum()),'excluded_n':int(excluded.sum()),'excluded_aki_rate':float(d.loc[excluded,'aki'].mean()),'excluded_mean_prediction':float(d.loc[excluded,'p'].mean())}
pd.DataFrame(rows).to_csv(R/'results/age_support_performance.csv',index=False)
# Descriptive decomposition of calculated ages above 90; publish aggregate counts only.
raw_root=Path(os.environ.get('VITALDB_ROOT',str(R.parents[2])))
patients=pd.read_csv(raw_root/'mimic/data/physionet.org/files/mimiciv/3.1/hosp/patients.csv.gz',usecols=['subject_id','anchor_age'])
older=d.loc[d.age.gt(90),['subject_id','age']].merge(patients,on='subject_id',how='left',validate='one_to_one')
assert older.anchor_age.notna().all()
support['above90_composition']={'total':int(len(older)),'anchor_age_91':int(older.anchor_age.eq(91).sum()),'anchor_age_at_most89_with_year_offset':int(older.anchor_age.le(89).sum()),'interpretation':'The anchor_age=91 group represents deidentified ages over 89 at anchor_year; the remaining group exceeds 90 after the procedure-year offset. Neither group establishes exact chronological age.'}
assert support['above90_composition']['anchor_age_91']+support['above90_composition']['anchor_age_at_most89_with_year_offset']==len(older)
(R/'results/age_support_summary.json').write_text(json.dumps(support,indent=2));print(json.dumps(support,indent=2))
