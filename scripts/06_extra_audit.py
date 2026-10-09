"""Independent retained-cohort timing and flow checks, with public aggregate output."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]
def main():
 flows=[]; audits=[]
 for name in ['inspire','mimic']:
  ca=pd.read_parquet(R/f'data/{name}_candidate_audit.parquet'); final=pd.read_parquet(R/f'data/{name}_cohort.parquet'); labs=pd.read_parquet(R/f'data/{name}_labs.parquet'); labs=labs[labs.lab=='creatinine']; groups=dict(tuple(labs.groupby('subject_id')))
  valid=ca[ca.reason_excluded=='']; flows.append(dict(cohort=name,stage='dated_eligible_candidates',n=len(ca),excluded=0))
  count=len(ca)
  for reason in ['no_labs','missing_preoperative_creatinine','missing_postoperative_creatinine']:
   n=int((ca.reason_excluded==reason).sum()); count-=n; flows.append(dict(cohort=name,stage=reason,n=count,excluded=n))
  flows.append(dict(cohort=name,stage='first_eligible_encounter_per_patient',n=len(final),excluded=len(valid)-len(final)))
  rows=[]
  for x in final.to_dict('records'):
   g=groups[x['subject_id']]
   if name=='mimic': g=g[g.hadm_id==x['hadm_id']]
   post=g[(g.time>x['outcome_start'])&(g.time<=x['outcome_end'])]
   assert len(post)>0 and x['baseline_creat_time']<x['predictor_cutoff']<=x['index_lower']
   rows.append({'subject_id':x['subject_id'],'n_outcome_labs':len(post),'first_outcome_time':post.time.min(),'last_outcome_time':post.time.max(),'baseline_time':x['baseline_creat_time'],'index_lower':x['index_lower'],'outcome_start':x['outcome_start'],'outcome_end':x['outcome_end']})
  d=pd.DataFrame(rows); d.to_parquet(R/f'audit/{name}_outcome_timing.parquet',index=False)
  audits.append(dict(cohort=name,n=len(d),baseline_timing_violations=int((d.baseline_time>=d.index_lower).sum()),outcome_start_violations=int((d.first_outcome_time<=d.outcome_start).sum()),outcome_end_violations=int((d.last_outcome_time>d.outcome_end).sum()),no_outcome_measurements=int((d.n_outcome_labs==0).sum())))
 pd.DataFrame(flows).to_csv(R/'tables/detailed_cohort_flow.csv',index=False); pd.DataFrame(audits).to_csv(R/'tables/temporal_violations.csv',index=False)
 print('Independent retained-cohort timing audit complete')
if __name__=='__main__': main()
