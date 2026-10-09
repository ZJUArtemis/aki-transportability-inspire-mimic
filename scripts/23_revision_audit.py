#!/usr/bin/env python3
"""v12 independent implementation audits and same-admission baseline redefinition.
Patient-level products remain local. Public outputs contain aggregates only.
"""
from pathlib import Path
import importlib.util,json,hashlib,os
import numpy as np,pandas as pd
from scipy.special import logit,expit
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier
R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('analysis',R/'scripts/02_analyse.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
BASE=Path(os.environ['VITALDB_ROOT']); M=BASE/'mimic/data/physionet.org/files/mimiciv/3.1'

def digest(values):
 return hashlib.sha256(('\n'.join(str(int(x)) for x in sorted(values))+'\n').encode()).hexdigest()

def endpoint(baseline_row,post):
 # Independent pairwise implementation: only the latest baseline and postoperative values.
 b=float(baseline_row.value); relative=bool(np.any(post.value.to_numpy()>=1.5*b))
 ts=np.r_[float(baseline_row.time),post.time.to_numpy()];vs=np.r_[b,post.value.to_numpy()]
 absolute=False
 for t,v in zip(post.time,post.value):
  previous=vs[(ts<t)&((t-ts)<=48*60)]
  if len(previous) and np.any(v-previous>=.3-1e-10): absolute=True
 aki=int(absolute or relative);peak=float(post.value.max())
 stage=(3 if peak>=3*b or peak>=4 else 2 if peak>=2*b else 1) if aki else 0
 return {'aki':aki,'aki_absolute':int(absolute),'aki_relative':int(relative),'aki_stage':stage,'aki_stage2plus':int(stage>=2)}

def main():
 ins=pd.read_parquet(R/'data/inspire_predictions.parquet');mim=pd.read_parquet(R/'data/mimic_predictions.parquet');report={'version':'v12','main_cohort_definition_changed':False}
 assert ins.subject_id.is_unique and mim.subject_id.is_unique
 tr,rest=train_test_split(np.arange(len(ins)),test_size=.3,stratify=ins.aki,random_state=42)
 va,te=train_test_split(rest,test_size=.5,stratify=ins.aki.iloc[rest],random_state=42)
 po,tt=train_test_split(np.arange(len(mim)),test_size=.2,stratify=mim.aki,random_state=43)
 parts=[]
 for name,d,groups in [('INSPIRE',ins,{'train':tr,'validation':va,'test':te}),('MIMIC-IV',mim,{'adaptation':po,'test':tt})]:
  sets={k:set(d.iloc[ix].subject_id) for k,ix in groups.items()}
  for k,ix in groups.items():
   assert (d.iloc[ix].partition==k).all()
   parts.append({'cohort':name,'partition':k,'patients':len(ix),'events':int(d.iloc[ix].aki.sum()),'patient_list_sha256':digest(sets[k])})
  assert sum(map(len,sets.values()))==len(d)
  for k in sets:
   for j in sets:
    if k!=j:assert not sets[k]&sets[j]
 pd.DataFrame(parts).to_csv(R/'tables/v12_partition_use.csv',index=False)
 report['partition_audit']={'unique_patients':True,'all_pairwise_intersections':0,'split_seeds_reproduced':[42,43],'validation_role':'source calibration only; no configuration selection or early stopping','preprocessing':'XGBoost native missing values; logistic imputation/scaling fitted on training only','sampling':'stratified without replacement within draw; overlap between repeated draws permitted'}

 # Independently reconstruct all eligible same/next-day procedure-ICU pairs.
 pro=pd.read_csv(M/'hosp/procedures_icd.csv.gz',dtype={'icd_code':str});roots=set('1345678BCDFGKLMNPQRSTUVWX')
 pro=pro[(pro.icd_version==10)&pro.icd_code.str.startswith('0')&pro.icd_code.str[2].isin(roots)].copy();pro['date']=pd.to_datetime(pro.chartdate)
 icu=pd.read_csv(M/'icu/icustays.csv.gz');icu['intime']=pd.to_datetime(icu.intime);icu['outtime']=pd.to_datetime(icu.outtime)
 units=['Surgical Intensive Care Unit (SICU)','Trauma SICU (TSICU)','Cardiac Vascular Intensive Care Unit (CVICU)','Neuro Surgical Intensive Care Unit (Neuro SICU)','Medical/Surgical Intensive Care Unit (MICU/SICU)']
 p=icu[icu.first_careunit.isin(units)].merge(pro,on=['subject_id','hadm_id']);lag=(p.intime-p.date).dt.total_seconds()/86400;p=p[(lag>=0)&(lag<2)].copy()
 multiplicity=p.groupby('stay_id').agg(eligible_codes=('icd_code','size'),eligible_dates=('date','nunique'))
 indexed=p.sort_values(['stay_id','date','seq_num','icd_code'],ascending=[True,False,True,True]).drop_duplicates('stay_id').sort_values(['hadm_id','date','intime','stay_id']).drop_duplicates(['hadm_id','date'])
 final=mim.merge(indexed[['stay_id','icd_code','date','intime','outtime']],left_on='record_id',right_on='stay_id',suffixes=('','_raw'),validate='one_to_one')
 assert len(final)==len(mim) and (final.icd_code==final.icd_code_raw).all()
 assert (final.index_lower==final.date.astype('int64')/60e9).all()
 same=(final.intime-final.date).dt.total_seconds()/86400<1
 mult=multiplicity.loc[final.record_id]
 strict=pd.read_parquet(R/'data/mimic_strict_cohort.parquet'); joined=strict[['subject_id','record_id']].merge(mim[['subject_id','record_id']],on='subject_id',suffixes=('_strict','_primary'),how='left')
 assert joined.record_id_primary.notna().all()
 report['procedure_icu_audit']={'retained_patients':len(final),'same_day_date_only':int(same.sum()),'next_calendar_day_date_ordered':int((~same).sum()),'multiple_eligible_codes_for_index_stay':int((mult.eligible_codes>1).sum()),'multiple_eligible_dates_for_index_stay':int((mult.eligible_dates>1).sum()),'index_code_or_date_mismatch':0,'excluded_insertion_root_H_in_final':int(final.icd_code.str[2].eq('H').sum()),'icu_outtime_before_intime':int((final.outtime<final.intime).sum()),'strict_sensitivity_patients':len(strict),'strict_same_primary_encounter':int((joined.record_id_strict==joined.record_id_primary).sum()),'strict_alternative_encounter':int((joined.record_id_strict!=joined.record_id_primary).sum()),'clinical_correspondence_confirmed':False}
 pd.DataFrame([{'quantity':k,'count':v} for k,v in report['procedure_icu_audit'].items() if isinstance(v,int) and not isinstance(v,bool)]).to_csv(R/'tables/v12_procedure_linkage_audit.csv',index=False)

 # Check original labels independently and then recompute same-admission labels and predictors.
 changed=[];windowrows=[];phenotypeaudit=[]
 for name,d in [('inspire',ins),('mimic',mim)]:
  labs=pd.read_parquet(R/f'data/{name}_labs.parquet');labs=labs[labs.lab=='creatinine'];groups=dict(tuple(labs.groupby('subject_id',sort=False)))
  mismatches=0;preoperative_rise=0;preoperative_evaluable=0;aligned_mismatches=0
  for x in d.itertuples():
   g=groups[x.subject_id];pre=g[(g.time>=x.pre_start)&(g.time<x.predictor_cutoff)].sort_values(['time','value']);post=g[(g.time>x.outcome_start)&(g.time<=x.outcome_end)]
   if name=='mimic':post=post[post.hadm_id==x.hadm_id]
   old=endpoint(pre.iloc[-1],post)
   mismatches+=int(any(old[k]!=getattr(x,k) for k in old))
   # Observed preoperative rise is a descriptive flag, not complete clinical AKI adjudication.
   if len(pre)>1:
    preoperative_evaluable+=1
    preoperative_rise+=int(any(np.any(pre.value.to_numpy()[(pre.time.to_numpy()<t)&(pre.time.to_numpy()>=t-2880)]<=v-.3+1e-10) for t,v in zip(pre.time,pre.value)))
   if name=='inspire' and x.n_date_aligned_labs>0:
    shifted=g[(g.time>x.date_aligned_start)&(g.time<=x.date_aligned_end)]
    aligned=endpoint(pre.iloc[-1],shifted);aligned_mismatches+=int(any(aligned[k]!=getattr(x,k+'_date_aligned') for k in aligned))
    if old['aki']==1 and aligned['aki']==0:
     removed=post[~post.index.isin(shifted.index)]
     windowrows.append({'removed_before_or_at_aligned_start':int((removed.time<=x.date_aligned_start).sum()),'removed_after_aligned_end':int((removed.time>x.date_aligned_end).sum()),'old_absolute':old['aki_absolute'],'old_relative':old['aki_relative']})
   if name=='mimic':
    samepre=pre[pre.hadm_id==x.hadm_id]
    assert bool(len(samepre))==x.has_same_admission_baseline
    if len(samepre):
     row=x._asdict();base=samepre.iloc[-1];new=endpoint(base,post)
     row.update({'baseline_creat_time_original':x.baseline_creat_time,'baseline_creat_original':x.baseline_creat,'aki_original':x.aki,'p_original':x.p,'baseline_creat':float(base.value),'baseline_creat_time':float(base.time),'baseline_hadm_id':x.hadm_id,'baseline_hadm_relation':'same',**new});changed.append(row)
  assert mismatches==0 and aligned_mismatches==0
  phenotypeaudit.append({'cohort':name,'patients':len(d),'primary_label_mismatches':mismatches,'date_aligned_label_mismatches':aligned_mismatches,'patients_with_two_or_more_preoperative_values':preoperative_evaluable,'observed_absolute_preoperative_rise':preoperative_rise})
 pd.DataFrame(phenotypeaudit).to_csv(R/'tables/v12_endpoint_audit.csv',index=False)
 assert len(windowrows)==420
 report['endpoint_audit']={'primary_and_aligned_label_mismatches':0,'source_positive_to_negative':len(windowrows),'changed_cases_with_early_removed_measurements':sum(x['removed_before_or_at_aligned_start']>0 for x in windowrows),'changed_cases_with_late_removed_measurements':sum(x['removed_after_aligned_end']>0 for x in windowrows),'preoperative_flag_scope':'observed absolute rise only; sparse tests cannot establish absence of pre-existing AKI; not used to change inclusion'}
 new=a.prepare(pd.DataFrame(changed));mo=XGBClassifier();mo.load_model(R/'models/inspire_xgb.json');c=json.loads((R/'models/calibration.json').read_text());new['p']=a.applycal(mo.predict_proba(new[a.F])[:,1],[c['alpha'],c['beta']]);new.to_parquet(R/'data/mimic_same_admission_redefined.parquet',index=False)
 rows=[];counts=[]
 for subset,d in [('all',new),('test',new[new.partition=='test'])]:
  rows.append(a.evaluate('same_admission_original_'+subset,d.aki_original,d.p_original));rows.append(a.evaluate('same_admission_redefined_'+subset,d.aki,d.p))
  counts.append({'population':subset,'patients':len(d),'original_events':int(d.aki_original.sum()),'redefined_events':int(d.aki.sum()),'baseline_changed':int((d.baseline_creat!=d.baseline_creat_original).sum()),'baseline_timestamp_changed':int((d.baseline_creat_time!=d.baseline_creat_time_original).sum()),'labels_changed':int((d.aki!=d.aki_original).sum()),'positive_to_negative':int(((d.aki_original==1)&(d.aki==0)).sum()),'negative_to_positive':int(((d.aki_original==0)&(d.aki==1)).sum()),'predictions_changed':int((d.p!=d.p_original).sum())})
 pd.DataFrame(rows).to_csv(R/'results/same_admission_redefined_performance.csv',index=False);pd.DataFrame(counts).to_csv(R/'tables/v12_same_admission_counts.csv',index=False);report['same_admission_redefinition']=counts

 # Reproduce all local fits on the same sampled patients; no selection by test performance.
 target=mim.iloc[tt];saved=pd.read_csv(R/'results/repeated_adaptation.csv');maxerror=0.;samplehashes=[]
 for n in [50,100,200,300,400,500,750,1000,1500,2000]:
  for rep in range(100):
   ix,_=train_test_split(po,train_size=n,stratify=mim.aki.iloc[po],random_state=1000+rep);cal=mim.iloc[ix]
   assert cal.subject_id.is_unique and not set(cal.subject_id)&set(target.subject_id)
   b=a.fitcal(cal.aki,cal.p);out={'logistic':a.metrics(target.aki,a.applycal(target.p,b))}
   if n==300:
    iso=IsotonicRegression(out_of_bounds='clip').fit(cal.p,cal.aki);out['isotonic']=a.metrics(target.aki,iso.predict(target.p));refit=a.model(c['best_hp'],1000+rep);refit.fit(cal[a.F],cal.aki.astype(int));out['retraining']=a.metrics(target.aki,refit.predict_proba(target[a.F])[:,1])
   for method,metrics in out.items():
    old=saved[(saved.n_cal==n)&(saved.repeat==rep)&(saved.method==method)].iloc[0]
    for k,v in metrics.items():
     err=abs(float(old[k])-float(v));assert err<1e-9,(n,rep,method,k,err);maxerror=max(maxerror,err)
   if n==300 and rep==0:assert set(cal.subject_id)==set(pd.read_csv(R/'audit/primary_calibration_300.csv').subject_id)
   samplehashes.append({'n':n,'repeat':rep,'seed':1000+rep,'patient_list_sha256':digest(cal.subject_id)})
 pd.DataFrame(samplehashes).to_csv(R/'tables/v12_adaptation_sample_hashes.csv',index=False)
 report['repeat_audit']={'reproduced_original_method_fits':1200,'draws':1000,'failed_fits':0,'maximum_metric_difference':maxerror,'fixed_test_overlap':0,'within_draw_sampling_with_replacement':False,'between_draw_overlap_allowed':True,'no_new_updating_method':True}
 # Aggregate context aligns whole-cohort case mix with fixed-test subgroup estimates.
 context=[];sub=pd.read_csv(R/'results/additional_subgroups.csv');names=['Cardiac','Vascular','Thoracic','Neurosurgical','Abdominal','Genitourinary','Orthopaedic','Other']
 for k,name in enumerate(names):
  si=ins[ins.surgery_cat==k];mi=mim[mim.surgery_cat==k];rr=sub[sub.analysis.isin((['cardiac'] if k==0 else [f'surgery_{k}',f'surgery_{k}.0']))];r=rr.iloc[0] if len(rr) else pd.Series({'n':int(((mim.surgery_cat==k)&(mim.partition=='test')).sum()),'auroc':np.nan,'cal_slope':np.nan,'citl':np.nan})
  context.append({'procedure_category':name,'source_patients':len(si),'source_fraction':len(si)/len(ins),'source_aki_fraction':si.aki.mean(),'target_patients':len(mi),'target_fraction':len(mi)/len(mim),'target_aki_fraction':mi.aki.mean(),'target_fixed_test_n':int(r.n),'target_test_auroc':r.auroc,'target_test_slope':r.cal_slope,'target_test_citl':r.citl})
 pd.DataFrame(context).to_csv(R/'tables/v12_case_mix_context.csv',index=False)
 (R/'results/v12_audit_summary.json').write_text(json.dumps(report,indent=2))
 timeline()
 print(json.dumps(report,indent=2))

def timeline():
 import matplotlib
 matplotlib.use('Agg')
 from matplotlib import font_manager
 for f in (R/'fonts').glob('LiberationSans-*.ttf'):font_manager.fontManager.addfont(f)
 matplotlib.rcParams.update({'pdf.fonttype':42,'font.family':'Liberation Sans','font.size':10})
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,1,figsize=(9,5.4))
 for ax in axes:ax.set_xlim(-7.6,8);ax.set_ylim(-1.1,1.7);ax.set_yticks([]);ax.spines[['left','right','top']].set_visible(False);ax.set_xlabel('Illustrative relative days; intra-day operative times are not shared anchors')
 axes[0].set_title('INSPIRE: recorded operation and anaesthesia times',loc='left',weight='bold')
 axes[0].plot([-7,-.15],[.8,.8],lw=8,color='#2878b5');axes[0].text(-6.8,1.15,'Latest laboratories: [operation start − 7 d, anaesthesia start)')
 axes[0].axvline(0,color='black',ls=':');axes[0].text(0,-.55,'Operation\nstart',ha='center');axes[0].annotate('Anaesthesia start',xy=(-.15,.8),xytext=(-3.5,-.2),arrowprops={'arrowstyle':'->'})
 axes[0].plot([.3,7],[.25,.25],lw=8,color='#e1812c');axes[0].text(1.2,.58,'Outcome: (operation end, min(start + 7 d, discharge)]')
 axes[0].annotate('Operation end / ICU entry\nICU entry within 24 h after end',xy=(.3,.25),xytext=(2,-.95),arrowprops={'arrowstyle':'->'})
 axes[1].set_title('MIMIC-IV: procedure-date midnight D; true operation time unavailable',loc='left',weight='bold')
 axes[1].plot([-6,0],[.8,.8],lw=8,color='#2878b5');axes[1].text(-6.8,1.15,'Latest laboratories: [D − 6 d, D); any admission in primary analysis')
 axes[1].axvline(0,color='black',ls=':');axes[1].text(0,-.55,'Date D\nmidnight',ha='center');axes[1].plot([0,2],[.45,.45],lw=4,color='#777777');axes[1].text(.1,.64,'ICU entry [D, D + 2 d); same-day order unknown',fontsize=9)
 axes[1].plot([1,7],[.05,.05],lw=8,color='#e1812c');axes[1].text(2,-.28,'Outcome: (D + 1 d, min(D + 7 d, discharge)]',fontsize=9)
 axes[1].text(2,-.9,'D + 7 d is midnight starting that date; maximum 144 h.\nDiagram is schematic; discharge may shorten either observation window.',fontsize=9)
 fig.tight_layout(h_pad=2);fig.savefig(R/'figures/Sfigure3_timelines.pdf',bbox_inches='tight');fig.savefig(R/'figures/Sfigure3_timelines.png',dpi=220,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
