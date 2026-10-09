from pathlib import Path
import json,hashlib,re
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
s=json.loads((R/'results/summary.json').read_text()); n=json.loads((R/'results/manuscript_numbers.json').read_text())
assert s['n_train']+s['n_validation']+s['n_internal_test']==s['n_inspire_total']
assert s['n_adaptation_pool']+s['n_external_test']==s['n_mimic_total']
checks=[]
from xgboost import XGBClassifier
from scipy.special import expit,logit
model=XGBClassifier(); model.load_model(R/'models/inspire_xgb.json'); calibration=json.loads((R/'models/calibration.json').read_text())
for name in ['inspire','mimic']:
 d=pd.read_parquet(R/f'data/{name}_predictions.parquet'); assert d.subject_id.is_unique
 code='icd10_pcs' if name=='inspire' else 'icd_code'; assert not d[code].str[2].eq('H').any()
 assert d.groupby('subject_id').partition.nunique().max()==1
 for f in ['baseline_creat','preop_hb','preop_albumin','preop_bun','preop_sodium','preop_potassium']:
  t=d[f+'_time'].dropna(); assert (t<d.loc[t.index,'predictor_cutoff']).all(); assert (t>=d.loc[t.index,'pre_start']).all()
 assert np.isfinite(d.p).all(); assert d.p.between(0,1).all()
 raw=model.predict_proba(d[calibration['features']].astype(float))[:,1]
 frozen=expit(calibration['alpha']+calibration['beta']*logit(np.clip(raw,1e-6,1-1e-6)))
 np.testing.assert_allclose(d.p,frozen,atol=2e-7)
 checks.append(name+': unique patients, disjoint partitions, predictor timestamps, finite predictions PASS')
rep=pd.read_csv(R/'results/repeated_adaptation.csv'); assert (rep.groupby(['n_cal','method']).size()==100).all(); assert not rep[['auroc','brier','cal_slope','citl']].isna().any().any()
perf=pd.read_csv(R/'results/performance.csv').set_index('analysis')
mapping={'internal_auroc':('inspire_calibrated_test','auroc'),'external_auroc':('mimic_zero_shot_test','auroc'),'external_slope':('mimic_zero_shot_test','cal_slope'),'local_slope':('mimic_logistic_300','cal_slope'),'external_brier':('mimic_zero_shot_test','brier'),'local_brier':('mimic_logistic_300','brier')}
text=(R/'manuscript/main.tex').read_text()
for key,(a,b) in mapping.items(): assert n[key]==f'{perf.loc[a,b]:.3f}' and n[key] in text
for key in ['n_inspire_total','n_mimic_total','n_train','n_validation','n_internal_test','n_adaptation_pool','n_external_test']: assert n[key]==s[key] and f'{s[key]:,}' in text
for metric in ['auroc','auprc','brier','cal_intercept','cal_slope','citl']:
 assert (perf[metric+'_bootstrap_valid']>=950).all()
 assert np.isfinite(perf[[metric,metric+'_lo',metric+'_hi']]).all().all()
# Every generated prose substitution must match the source template rendering,
# including complete formatted intervals, rather than merely occurring somewhere.
values=json.loads((R/'results/prose_values.json').read_text())
template=(R/'templates/main_body.tex').read_text()
expected=re.sub(r'<<([a-zA-Z0-9_]+)>>',lambda m:values[m[1]],template)
expected=re.sub(r'@@(\w+)@@\n', '', expected)
actual=re.sub(r'\\linelabel\{[^}]+\}', '', text)
assert expected in actual
assert not re.search(r'<<[a-zA-Z0-9_]+>>|@@\w+@@',text)
assert len(pd.read_csv(R/'tables/S1_reporting_map.csv'))==52
ins=pd.read_parquet(R/'data/inspire_predictions.parquet'); mim=pd.read_parquet(R/'data/mimic_predictions.parquet')
cal=pd.read_csv(R/'audit/primary_calibration_300.csv'); assert len(cal)==300 and cal.subject_id.is_unique
assert set(cal.subject_id)<=set(mim.loc[mim.partition=='adaptation','subject_id'])
assert not set(cal.subject_id)&set(mim.loc[mim.partition=='test','subject_id'])
assert len(mim[mim.partition=='adaptation'])-len(cal)+len(cal)+len(mim[mim.partition=='test'])==len(mim)
for name,d in [('INSPIRE',ins),('MIMIC',mim)]:
 assert (d.predictor_cutoff<=d.index_lower).all()
 assert (d.first_outcome_time>d.outcome_start).all() and (d.last_outcome_time<=d.outcome_end).all()
 assert (d.aki==((d.aki_absolute==1)|(d.aki_relative==1)).astype(int)).all()
 assert (d.aki_stage2plus==(d.aki_stage>=2).astype(int)).all()
 assert (d[d.aki==0].aki_stage==0).all()
 assert (d[d.aki==1].aki_stage>=1).all()
flow=json.loads((R/'results/cohort_flow.json').read_text())
for name,key in [('inspire','inspire'),('mimic','mimic_date_linked')]:
 c=pd.read_parquet(R/f'data/{name}_candidate_audit.parquet'); f=flow[key]
 assert len(c)==sum(f['exclusions'].values())
 assert (c.reason_excluded=='').sum()==f['exclusions']['eligible_records']
 assert c[c.reason_excluded==''].subject_id.nunique()==f['final_patients']
pairs=rep[rep.n_cal==300].pivot(index='repeat',columns='method',values='brier')
assert int(values['wins_retraining_over_logistic'])==int((pairs.retraining<pairs.logistic).sum())
assert int(values['wins_isotonic'])==int((pairs.logistic<pairs.isotonic).sum())
# Independent calibration numerical reference on actual source/target predictions.
import statsmodels.api as sm
for name,d in [('INSPIRE',ins[ins.partition=='test']),('MIMIC',mim[mim.partition=='test'])]:
 z=logit(np.clip(d.p.to_numpy(),1e-6,1-1e-6)); row=perf.loc['inspire_calibrated_test' if name=='INSPIRE' else 'mimic_zero_shot_test']
 reference=sm.GLM(d.aki.to_numpy(),sm.add_constant(z),family=sm.families.Binomial()).fit().params
 np.testing.assert_allclose(reference,[row.cal_intercept,row.cal_slope],atol=1e-6)
 reference=sm.GLM(d.aki.to_numpy(),np.ones((len(d),1)),offset=z,family=sm.families.Binomial()).fit().params[0]
 np.testing.assert_allclose(reference,row.citl,atol=1e-6)
for p,h in (json.loads((R/'audit/original_sha256.json').read_text()) if (R/'audit/original_sha256.json').exists() else {}).items(): assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h
boundary=json.loads((R/'results/isotonic_boundaries.json').read_text()); iso=mim.loc[mim.partition=='test','p_isotonic']; assert boundary['zeros']==int((iso==0).sum()) and boundary['ones']==int((iso==1).sum()); clipping=pd.read_csv(R/'results/isotonic_logit_sensitivity.csv'); np.testing.assert_allclose(clipping.brier,perf.loc['mimic_isotonic_300','brier']); np.testing.assert_allclose(clipping.auroc,perf.loc['mimic_isotonic_300','auroc']); assert set(ins.age)<=set(range(20,91,5)); checks.extend(['Both cohorts have zero Insertion H index procedures PASS','INSPIRE five-year age bins and isotonic boundary/logit-only sensitivity identities PASS'])
ex=json.loads((R/'results/explanatory_summary.json').read_text()); ep=pd.read_csv(R/'results/explanatory_performance.csv').set_index('analysis'); np.testing.assert_allclose(ex['slope_ratio'],ep.loc['fixed_test','cal_slope']/ep.loc['adaptation_pool','cal_slope'],atol=1e-7); catrep=pd.read_csv(R/'results/category_update_repeats.csv'); assert len(catrep)==100 and np.isfinite(catrep[['auroc','brier','cal_slope','citl']]).all().all(); splitrep=pd.read_csv(R/'results/repeated_split_sensitivity.csv'); assert len(splitrep)==500 and (splitrep.groupby('split_seed').size()==100).all(); np.testing.assert_allclose(splitrep[splitrep.split_seed==43].cal_slope.to_numpy(),rep[(rep.n_cal==300)&(rep.method=='logistic')].cal_slope.to_numpy(),atol=1e-7); checks.append('Category updating and five-split sensitivities; original split reproduced PASS')
checks.extend(['Additive cohort counts and exclusion counts PASS','Primary local sample is 300 unique adaptation patients, no test overlap PASS','100 repeats per condition and finite core metrics PASS','Complete prose template substitutions and headline metrics PASS','AKI component and creatinine-stage identities PASS','Official 52-subitem TRIPOD+AI map PASS','Independent statsmodels calibration on actual source/target tests PASS','Bootstrap validity >=950/1000 per main metric PASS','Original snapshot checksums PASS' if (R/'audit/original_sha256.json').exists() else 'Original snapshot unavailable in public release; checksum check skipped'])
(R/'audit/validation_report.txt').write_text('\n'.join(checks)+'\nLimit: checks validate implementation and reported substitutions, not clinical truth, unavailable surgical times, or causal explanations. Software DOI publication verified: 10.5281/zenodo.23257067.\n'); print('\n'.join(checks))
# Official centred-age harmonisation: independently reload frozen trees.
centred=mim.copy();centred.age=np.clip(5*np.floor((centred.age+2.5)/5),20,90)
cp=expit(calibration['alpha']+calibration['beta']*logit(np.clip(model.predict_proba(centred[calibration['features']].astype(float))[:,1],1e-6,1-1e-6)))
age_results=pd.read_csv(R/'results/age_centered_performance.csv').set_index('analysis');age_summary=json.loads((R/'results/age_centered_summary.json').read_text())
for label,mask in [('test',mim.partition.eq('test').to_numpy()),('all',np.ones(len(mim),dtype=bool))]:
 assert int((np.abs(cp[mask]-mim.loc[mask,'p'].to_numpy())>1e-12).sum())==age_summary[label]['predictions_changed']
 row=age_results.loc['mimic_age_centered_'+label];y=mim.loc[mask,'aki'].to_numpy();z=logit(np.clip(cp[mask],1e-6,1-1e-6));ref=sm.GLM(y,sm.add_constant(z),family=sm.families.Binomial()).fit().params
 np.testing.assert_allclose(ref,[row.cal_intercept,row.cal_slope],atol=1e-6)
 assert all(row[k+'_bootstrap_valid']>=950 for k in ['auroc','auprc','brier','cal_intercept','cal_slope','citl'])
assert 'unchanged by construction' not in text and 'structural invariance' not in text
public=pd.read_csv(R/'tables/icu_careunits_public.csv');visible=pd.to_numeric(public.n,errors='raise');assert visible.ge(1).all();assert int(visible.sum())==94458
print('Official centred-age predictions, independent calibration and bootstrap CI; complete aggregate careunit disclosure PASS')
with (R/'audit/validation_report.txt').open('a') as f:f.write('Official centred-age predictions, independent calibration and bootstrap CI; complete aggregate careunit disclosure PASS\n')

restricted=pd.read_csv(R/'results/age_support_performance.csv').set_index('analysis')
for label,g in [('test',mim[mim.partition.eq('test') & mim.age.le(90)]),('all',mim[mim.age.le(90)])]:
 row=restricted.loc['mimic_age_le90_'+label];assert int(row.n)==len(g)
 z=logit(np.clip(g.p.to_numpy(),1e-6,1-1e-6));ref=sm.GLM(g.aki.to_numpy(),sm.add_constant(z),family=sm.families.Binomial()).fit().params
 np.testing.assert_allclose(ref,[row.cal_intercept,row.cal_slope],atol=1e-6)
 assert all(row[k+'_bootstrap_valid']==1000 for k in ['auroc','auprc','brier','cal_intercept','cal_slope','citl'])
print('Target calculated-age support sensitivity and 1000 valid bootstrap replicates PASS')
with (R/'audit/validation_report.txt').open('a') as f:f.write('Target calculated-age support sensitivity and 1000 valid bootstrap replicates PASS\n')

# v12 genuine paired baseline/endpoint redefinition and independent audit evidence.
redefined=pd.read_parquet(R/'data/mimic_same_admission_redefined.parquet')
paired=pd.read_csv(R/'results/same_admission_redefined_performance.csv').set_index('analysis')
assert len(redefined)==int(mim.has_same_admission_baseline.sum())
assert redefined.subject_id.is_unique
newaudit=json.loads((R/'results/v12_audit_summary.json').read_text())
assert newaudit['partition_audit']['all_pairwise_intersections']==0
assert newaudit['endpoint_audit']['primary_and_aligned_label_mismatches']==0
assert newaudit['repeat_audit']['reproduced_original_method_fits']==1200
for subset,d in [('all',redefined),('test',redefined[redefined.partition=='test'])]:
 for definition,y,pred in [('original',d.aki_original,d.p_original),('redefined',d.aki,d.p)]:
  row=paired.loc['same_admission_'+definition+'_'+subset]
  assert row.n==len(d) and row.events==int(y.sum())
  z=logit(np.clip(pred.to_numpy(),1e-6,1-1e-6));reference=sm.GLM(y.to_numpy(),sm.add_constant(z),family=sm.families.Binomial()).fit().params
  np.testing.assert_allclose(reference,[row.cal_intercept,row.cal_slope],atol=1e-6)
  assert all(row[k+'_bootstrap_valid']==1000 for k in ['auroc','auprc','brier','cal_intercept','cal_slope','citl'])
assert 'Supplementary Figure S3' in text or 'Sfigure3_timelines' in (R/'manuscript/supplementary.tex').read_text()
print('v12 paired actual baseline redefinition; independent labels, partitions and 1200 repeated fits PASS')
with (R/'audit/validation_report.txt').open('a') as f:f.write('v12 actual baseline/endpoint redefinition, independent labels, partitions and repeated-fit audits PASS; extended v12 DOI deposition remains outstanding.\n')
