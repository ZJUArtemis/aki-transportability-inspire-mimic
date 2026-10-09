#!/usr/bin/env python3
"""Reconstruct audited cohorts. Raw files are read-only; all products are local."""
from pathlib import Path
import json,logging,os
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]; BASE=Path(os.environ.get('VITALDB_ROOT',R.parents[2]))
I=BASE/'inspire/physionet.org/files/inspire/1.3'; M=BASE/'mimic/data/physionet.org/files/mimiciv/3.1'
assert not any(str(R.resolve()).startswith(str(p.resolve())) for p in [I,M,BASE/'physionet.org'])
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.FileHandler(R/'logs/rebuild.log'),logging.StreamHandler()])
LABS={'creatinine':50912,'hb':51222,'albumin':50862,'bun':51006,'sodium':50983,'potassium':50971}
CATS={'02':0,'03':1,'04':1,'05':1,'06':1,'0B':2,'00':3,'0D':4,'0F':4,'0W':4,'0T':5,'0U':5,'0V':5,'0P':6,'0Q':6,'0R':6,'0S':6,'0N':6}
# Insertion is excluded in both cohorts: it includes bedside airway and vascular access.
ROOTS=set('1345678BCDFGKLMNPQRSTUVWX')
def eligible(s): return s.str.startswith('0')&s.str[2].isin(ROOTS)
def readlabs(name):
 cache=R/f'data/{name}_labs.parquet'
 if cache.exists(): return pd.read_parquet(cache)
 frames=[]
 if name=='inspire':
  for c in pd.read_csv(I/'labs.csv',chunksize=1000000):
   frames.append(c[c.item_name.isin(LABS)].rename(columns={'item_name':'lab','chart_time':'time'}))
 else:
  for j,c in enumerate(pd.read_csv(M/'hosp/labevents.csv.gz',usecols=['subject_id','hadm_id','itemid','charttime','valuenum'],chunksize=2000000)):
   c=c[c.itemid.isin(LABS.values())].copy(); c['lab']=c.itemid.map({v:k for k,v in LABS.items()}); c['time']=pd.to_datetime(c.charttime).astype('int64')/60e9
   frames.append(c.rename(columns={'valuenum':'value'}).drop(columns=['charttime','itemid']))
   if j%10==0: logging.info('MIMIC lab chunks %s',j)
 d=pd.concat(frames,ignore_index=True); d['value']=pd.to_numeric(d.value,errors='coerce'); d=d.dropna(subset=['time','value']); d=d[d.value>0].sort_values(['subject_id','time','lab','value']); d.to_parquet(cache,index=False); return d

def phenotype(pre_creat,post):
 if not len(pre_creat) or not len(post): return dict(aki=np.nan,aki_relative=np.nan,aki_absolute=np.nan,aki_stage=np.nan,aki_stage2plus=np.nan)
 baseline=float(pre_creat.value.iloc[-1]); relative=bool((post.value>=1.5*baseline).any()); absolute=False
 seq=pd.concat([pre_creat.tail(1),post]).sort_values('time'); ts=seq.time.to_numpy(); vs=seq.value.to_numpy()
 for t,v in zip(post.time,post.value):
  prior=vs[(ts<t)&(ts>=t-2880)]
  if len(prior) and v-prior.min()>=.3-1e-10: absolute=True
 aki=int(relative or absolute); peak=float(post.value.max())
 stage=(3 if peak>=3*baseline or peak>=4 else 2 if peak>=2*baseline else 1) if aki else 0
 return dict(aki=aki,aki_relative=int(relative),aki_absolute=int(absolute),aki_stage=stage,aki_stage2plus=int(stage>=2))

def derive(name,co,lab):
 groups=dict(tuple(lab.groupby('subject_id',sort=False))); rows=[]; qc=[]
 for x in co.to_dict('records'):
  g=groups.get(x['subject_id']); x['reason_excluded']=''
  if g is None: x['reason_excluded']='no_labs'; rows.append(x); continue
  # Pre-admission testing remains eligible. Outcomes belong to the index admission.
  pre=g[(g.time>=x['pre_start'])&(g.time<x['predictor_cutoff'])]
  gout=g[g.hadm_id==x['hadm_id']] if name=='mimic' else g
  for key in LABS:
   v=pre[pre.lab==key]; col='baseline_creat' if key=='creatinine' else 'preop_'+key
   x[col]=float(v.value.iloc[-1]) if len(v) else np.nan; x[col+'_time']=float(v.time.iloc[-1]) if len(v) else np.nan
   if len(v):
    assert x[col+'_time']<x['predictor_cutoff']<=x['index_lower']
    qc.append(dict(subject_id=x['subject_id'],record_id=x['record_id'],lab=key,hours_before_index_lower=(x['index_lower']-x[col+'_time'])/60,cohort=name))
   if name=='mimic' and key=='creatinine':
    x['baseline_hadm_id']=float(v.hadm_id.iloc[-1]) if len(v) and pd.notna(v.hadm_id.iloc[-1]) else np.nan
    x['baseline_hadm_relation']=('missing' if pd.isna(x['baseline_hadm_id']) else 'same' if x['baseline_hadm_id']==x['hadm_id'] else 'other') if len(v) else 'unavailable'
    x['has_same_admission_baseline']=bool((v.hadm_id==x['hadm_id']).any())
  creat=pre[pre.lab=='creatinine']; post=gout[(gout.lab=='creatinine')&(gout.time>x['outcome_start'])&(gout.time<=x['outcome_end'])]
  x.update(phenotype(creat,post)); x['n_outcome_labs']=len(post)
  x['first_outcome_time']=float(post.time.min()) if len(post) else np.nan; x['last_outcome_time']=float(post.time.max()) if len(post) else np.nan
  if not len(creat): x['reason_excluded']='missing_preoperative_creatinine'
  elif not len(post): x['reason_excluded']='missing_postoperative_creatinine'
  if name=='inspire':
   start=max(x['opend_time'],x['opdate']+1440); end=min(x['opdate']+10080,x['outcome_end'])
   shifted=gout[(gout.lab=='creatinine')&(gout.time>start)&(gout.time<=end)]
   x['date_aligned_start']=start; x['date_aligned_end']=end; x['n_date_aligned_labs']=len(shifted)
   x.update({k+'_date_aligned':v for k,v in phenotype(creat,shifted).items()})
  rows.append(x)
 out=pd.DataFrame(rows); out.to_parquet(R/f'data/{name}_candidate_audit.parquet',index=False)
 ok=out[out.reason_excluded==''].sort_values(['subject_id','index_lower','record_id']).drop_duplicates('subject_id').copy(); assert ok.subject_id.is_unique
 ok.to_parquet(R/f'data/{name}_cohort.parquet',index=False); pd.DataFrame(qc).to_csv(R/f'audit/{name}_lab_timing.csv',index=False)
 logging.info('%s candidates=%s final=%s AKI=%.4f',name,len(out),len(ok),ok.aki.mean())
 return dict(candidates=len(out),exclusions=out.reason_excluded.replace('','eligible_records').value_counts().to_dict(),final_patients=len(ok),events=int(ok.aki.sum()))

def main():
 flow={}; stages=[]
 def stage(cohort,name,d): stages.append(dict(cohort=cohort,stage=name,n=len(d)))
 ops=pd.read_csv(I/'operations.csv'); flow['inspire_source_operations']=len(ops); stage('INSPIRE','Source operations',ops)
 c=ops[(ops.age>=18)&eligible(ops.icd10_pcs.fillna(''))].copy(); stage('INSPIRE','Adult eligible operation codes',c)
 c=c[c[['opstart_time','opend_time','anstart_time','icuin_time']].notna().all(axis=1)]; stage('INSPIRE','Required operation anesthesia ICU timestamps',c)
 c=c[(c.anstart_time<=c.opstart_time)&(c.opend_time>=c.opstart_time)&(c.icuin_time>=c.opend_time)&(c.icuin_time<=c.opend_time+1440)].copy(); stage('INSPIRE','Consistent times and postoperative ICU within 24 h',c)
 flow['inspire_opdate_vs_start_day_mismatches']=int(((c.opstart_time//1440)*1440!=c.opdate).sum())
 c['record_id']=c.op_id; c['index_lower']=c.opstart_time; c['predictor_cutoff']=c.anstart_time
 c['outcome_start']=c.opend_time; c['outcome_end']=np.minimum(c.opstart_time+10080,c.discharge_time.fillna(np.inf)); c['pre_start']=c.opstart_time-10080
 c['sex_female']=(c.sex=='F').astype(int); c['emergency']=c.emop; c['surgery_cat']=c.icd10_pcs.str[:2].map(CATS).fillna(7)
 flow['inspire']=derive('inspire',c,readlabs('inspire'))
 pro=pd.read_csv(M/'hosp/procedures_icd.csv.gz',dtype={'icd_code':str}); pro=pro[(pro.icd_version==10)&eligible(pro.icd_code)].copy(); pro['date']=pd.to_datetime(pro.chartdate)
 icu=pd.read_csv(M/'icu/icustays.csv.gz'); flow['mimic_source_icu']=len(icu); stage('MIMIC','Source ICU stays',icu); icu['intime']=pd.to_datetime(icu.intime)
 units=['Surgical Intensive Care Unit (SICU)','Trauma SICU (TSICU)','Cardiac Vascular Intensive Care Unit (CVICU)','Neuro Surgical Intensive Care Unit (Neuro SICU)','Medical/Surgical Intensive Care Unit (MICU/SICU)']
 icu.first_careunit.value_counts().rename_axis('careunit').reset_index(name='n').to_csv(R/'tables/icu_careunits.csv',index=False)
 icu=icu[icu.first_careunit.isin(units)]; stage('MIMIC','Selected surgical or mixed care units',icu)
 pairs=icu.merge(pro,on=['subject_id','hadm_id']); stage('MIMIC','Stays with eligible procedure in admission',pairs.drop_duplicates('stay_id'))
 lag=(pairs.intime-pairs.date).dt.total_seconds()/86400; pairs=pairs[(lag>=0)&(lag<2)].copy(); stage('MIMIC','Same or next day candidate stays',pairs.drop_duplicates('stay_id'))
 pairs['strict_postoperative']=pairs.intime>=pairs.date+pd.Timedelta(days=1)
 pairs=pairs.sort_values(['stay_id','date','seq_num','icd_code'],ascending=[True,False,True,True]).drop_duplicates('stay_id')
 pairs=pairs.sort_values(['hadm_id','date','intime','stay_id']).drop_duplicates(['hadm_id','date']); stage('MIMIC','One ICU stay per admission and procedure date',pairs)
 pts=pd.read_csv(M/'hosp/patients.csv.gz'); adm=pd.read_csv(M/'hosp/admissions.csv.gz')
 pairs=pairs.merge(pts,on='subject_id').merge(adm[['hadm_id','admission_type','dischtime']],on='hadm_id')
 pairs['age']=pairs.anchor_age+pairs.date.dt.year-pairs.anchor_year; pairs=pairs[pairs.age>=18].copy(); stage('MIMIC','Adult procedure ICU matches',pairs)
 pairs['record_id']=pairs.stay_id; pairs['index_lower']=pairs.date.astype('int64')/60e9; pairs['predictor_cutoff']=pairs.index_lower; pairs['pre_start']=pairs.index_lower-8640
 pairs['outcome_start']=pairs.index_lower+1440; pairs['outcome_end']=np.minimum(pairs.index_lower+10080,pd.to_datetime(pairs.dischtime).astype('int64')/60e9)
 pairs['sex_female']=(pairs.gender=='F').astype(int); pairs['emergency']=pairs.admission_type.isin(['EW EMER.','DIRECT EMER.']).astype(int); pairs['surgery_cat']=pairs.icd_code.str[:2].map(CATS).fillna(7)
 pairs.to_parquet(R/'audit/mimic_procedure_icu_candidates.parquet',index=False)
 flow['mimic_date_linked']=derive('mimic',pairs,readlabs('mimic'))
 allco=pd.read_parquet(R/'data/mimic_candidate_audit.parquet'); strict=allco[(allco.reason_excluded=='')&allco.strict_postoperative].sort_values(['subject_id','index_lower','record_id']).drop_duplicates('subject_id')
 strict.to_parquet(R/'data/mimic_strict_cohort.parquet',index=False); flow['mimic_strict']=dict(final_patients=len(strict),events=int(strict.aki.sum()))
 pd.DataFrame(stages).to_csv(R/'tables/source_cohort_flow.csv',index=False)
 (R/'results/cohort_flow.json').write_text(json.dumps(flow,indent=2)); logging.info(flow)
if __name__=='__main__': main()
