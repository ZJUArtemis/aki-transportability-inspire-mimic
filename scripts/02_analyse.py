#!/usr/bin/env python3
from pathlib import Path
import json, logging, pickle
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier
R=Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.FileHandler(R/'logs/analysis.log'),logging.StreamHandler()])
BASE_FEATURES=['age','sex_female','baseline_creat','preop_hb','preop_albumin','preop_bun','preop_sodium','preop_potassium','emergency','surgery_cat']
F=BASE_FEATURES[:-1]+['surgery_cat_'+str(k) for k in range(8)]
GRID=[dict(n_estimators=150,max_depth=2,learning_rate=.03,min_child_weight=20,reg_lambda=20,reg_alpha=1),dict(n_estimators=300,max_depth=2,learning_rate=.03,min_child_weight=20,reg_lambda=10,reg_alpha=1),dict(n_estimators=200,max_depth=3,learning_rate=.05,min_child_weight=10,reg_lambda=10,reg_alpha=1),dict(n_estimators=300,max_depth=3,learning_rate=.03,min_child_weight=10,reg_lambda=5,reg_alpha=.5),dict(n_estimators=300,max_depth=4,learning_rate=.03,min_child_weight=10,reg_lambda=5,reg_alpha=.5)]
def prepare(df):
 df=df.copy()
 for k in range(8): df['surgery_cat_'+str(k)]=(df.surgery_cat==k).astype(float)
 df[F]=df[F].astype(float)
 return df

def fitcal(y,p,slope=True,clip_eps=1e-6):
 z=logit(np.clip(p,clip_eps,1-clip_eps)); y=np.asarray(y,dtype=float)
 X=np.column_stack([np.ones(len(y)),z]) if slope else np.ones((len(y),1)); offset=0 if slope else z
 b=np.zeros(X.shape[1]); b[0]=logit(np.clip(y.mean(),1e-6,1-1e-6))-(0 if slope else np.mean(z))
 for k in range(100):
  mu=expit(X@b+offset); w=np.maximum(mu*(1-mu),1e-12); grad=X.T@(y-mu); h=X.T@(w[:,None]*X)
  try: step=np.linalg.solve(h,grad)
  except np.linalg.LinAlgError: return np.full(len(b),np.nan)
  step=step/max(1,np.max(np.abs(step))/5); b+=step
  if np.max(np.abs(step))<1e-8: return b
 return np.full(len(b),np.nan)
def applycal(p,b): return expit(b[0]+b[1]*logit(np.clip(p,1e-6,1-1e-6)))
def metrics(y,p,clip_eps=1e-6):
 y=np.asarray(y,int); p=np.asarray(p,float); b=fitcal(y,p,clip_eps=clip_eps)
 return dict(auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=np.mean((y-p)**2),cal_intercept=b[0],cal_slope=b[1],citl=fitcal(y,p,False,clip_eps=clip_eps)[0],prevalence=y.mean())
def evaluate(label,y,p,clip_eps=1e-6):
 y=np.asarray(y,int); p=np.asarray(p,float); point=metrics(y,p,clip_eps); rng=np.random.default_rng(42001); draws=[]
 for k in range(1000):
  idx=rng.integers(len(y),size=len(y))
  if len(np.unique(y[idx]))==2: draws.append(metrics(y[idx],p[idx],clip_eps))
 d=pd.DataFrame(draws); d.to_csv(R/f'results/bootstrap_{label}.csv',index=False)
 out={'analysis':label,'n':len(y),'events':int(y.sum())}
 for key,val in point.items():
  out[key]=float(val); out[key+'_lo']=float(d[key].quantile(.025)); out[key+'_hi']=float(d[key].quantile(.975)); out[key+'_bootstrap_valid']=int(d[key].notna().sum())
 logging.info('%s n=%s AUROC=%.3f slope=%.3f CITL=%.3f',label,len(y),out['auroc'],out['cal_slope'],out['citl']); return out

def model(hp,seed=42): return XGBClassifier(**hp,subsample=.8,colsample_bytree=.8,tree_method='hist',n_jobs=4,random_state=seed,eval_metric='logloss')
def main():
 ins=prepare(pd.read_parquet(R/'data/inspire_cohort.parquet').reset_index(drop=True)); mim=prepare(pd.read_parquet(R/'data/mimic_cohort.parquet').reset_index(drop=True))
 assert ins.subject_id.is_unique and mim.subject_id.is_unique
 tr,rest=train_test_split(np.arange(len(ins)),test_size=.3,stratify=ins.aki,random_state=42); va,te=train_test_split(rest,test_size=.5,stratify=ins.aki.iloc[rest],random_state=42)
 pool,test=train_test_split(np.arange(len(mim)),test_size=.2,stratify=mim.aki,random_state=43)
 ins['partition']=''; mim['partition']=''; ins.loc[tr,'partition']='train'; ins.loc[va,'partition']='validation'; ins.loc[te,'partition']='test'; mim.loc[pool,'partition']='adaptation'; mim.loc[test,'partition']='test'
 ins[['subject_id','record_id','partition']].to_csv(R/'audit/inspire_split.csv',index=False); mim[['subject_id','record_id','partition']].to_csv(R/'audit/mimic_split.csv',index=False)
 ins[F]=ins[F].astype(float); mim[F]=mim[F].astype(float)
 cv=[]
 for h,hp in enumerate(GRID):
  for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,ins.aki.iloc[tr])):
   mo=model(hp); mo.fit(ins.iloc[tr[a]][F],ins.aki.iloc[tr[a]].astype(int)); p=mo.predict_proba(ins.iloc[tr[b]][F])[:,1]
   cv.append(dict(hp=h,fold=fold,auroc=roc_auc_score(ins.aki.iloc[tr[b]],p),log_loss=log_loss(ins.aki.iloc[tr[b]],p),brier=np.mean((ins.aki.iloc[tr[b]]-p)**2),**hp))
  logging.info('CV configuration %s complete',h)
 cv=pd.DataFrame(cv); cv.to_csv(R/'results/cv.csv',index=False); best=int(cv.groupby('hp').log_loss.mean().idxmin()); mo=model(GRID[best]); mo.fit(ins.iloc[tr][F],ins.aki.iloc[tr].astype(int))
 raw=mo.predict_proba(ins[F])[:,1]; beta=fitcal(ins.aki.iloc[va],raw[va]); assert np.isfinite(beta).all(); ins['p_raw']=raw; ins['p']=applycal(raw,beta); mim['p_raw']=mo.predict_proba(mim[F])[:,1]; mim['p']=applycal(mim.p_raw,beta)
 mo.save_model(R/'models/inspire_xgb.json'); (R/'models/calibration.json').write_text(json.dumps({'alpha':float(beta[0]),'beta':float(beta[1]),'features':F,'best_hp':GRID[best],'selection_metric':'mean training-CV log loss'},indent=2))
 ins.to_parquet(R/'data/inspire_predictions.parquet',index=False); mim.to_parquet(R/'data/mimic_predictions.parquet',index=False)
 results=[evaluate('inspire_raw_test',ins.aki.iloc[te],ins.p_raw.iloc[te]),evaluate('inspire_calibrated_test',ins.aki.iloc[te],ins.p.iloc[te]),evaluate('mimic_zero_shot_all',mim.aki,mim.p),evaluate('mimic_zero_shot_test',mim.aki.iloc[test],mim.p.iloc[test])]
 lr=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=.1,max_iter=3000,random_state=42))
 lr.fit(ins.iloc[tr][F],ins.aki.iloc[tr].astype(int)); ilr=lr.predict_proba(ins[F])[:,1]; mlr=lr.predict_proba(mim[F])[:,1]; lr_beta=fitcal(ins.aki.iloc[va],ilr[va])
 ins['p_lr']=applycal(ilr,lr_beta); mim['p_lr']=applycal(mlr,lr_beta)
 with open(R/'models/logistic_baseline.pkl','wb') as f: pickle.dump(lr,f)
 (R/'models/logistic_calibration.json').write_text(json.dumps({'alpha':float(lr_beta[0]),'beta':float(lr_beta[1]),'C':.1,'features':F},indent=2))
 lrres=[evaluate('lr_inspire_raw_test',ins.aki.iloc[te],ilr[te]),evaluate('lr_inspire_calibrated_test',ins.aki.iloc[te],ins.p_lr.iloc[te]),evaluate('lr_mimic_calibrated_test',mim.aki.iloc[test],mim.p_lr.iloc[test])]
 pd.DataFrame(lrres).to_csv(R/'results/logistic_baseline.csv',index=False)
 ins.to_parquet(R/'data/inspire_predictions.parquet',index=False); mim.to_parquet(R/'data/mimic_predictions.parquet',index=False)
 pd.DataFrame(results).to_csv(R/'results/performance.csv',index=False)
 # Fixed external test; same samples for each method; fitting uses adaptation data only.
 sizes=[50,100,200,300,400,500,750,1000,1500,2000]; records=[]; testdf=mim.iloc[test]; selected=None
 for n in sizes:
  if n>=len(pool): continue
  for rep in range(100):
   selected,_=train_test_split(pool,train_size=n,stratify=mim.aki.iloc[pool],random_state=1000+rep)
   cal=mim.iloc[selected]; bc=fitcal(cal.aki,cal.p); pp=applycal(testdf.p,bc)
   rec=dict(n_cal=n,repeat=rep,method='logistic',alpha=bc[0],beta=bc[1],**metrics(testdf.aki,pp)); records.append(rec)
   if n==300:
    iso=IsotonicRegression(out_of_bounds='clip').fit(cal.p,cal.aki); pi=iso.predict(testdf.p)
    retr=model(GRID[best],1000+rep); retr.fit(cal[F],cal.aki.astype(int)); pr=retr.predict_proba(testdf[F])[:,1]
    records.extend([dict(n_cal=n,repeat=rep,method='isotonic',**metrics(testdf.aki,pi)),dict(n_cal=n,repeat=rep,method='retraining',**metrics(testdf.aki,pr))])
    if rep==0:
     (R/'models/local_logistic_300.json').write_text(json.dumps({'alpha':float(bc[0]),'beta':float(bc[1]),'input':'source-calibrated probability','seed':1000},indent=2))
     (R/'models/local_isotonic_300.json').write_text(json.dumps({'x':iso.X_thresholds_.tolist(),'y':iso.y_thresholds_.tolist(),'out_of_bounds':'clip'},indent=2))
     retr.save_model(R/'models/local_retrained_300.json')
     pd.DataFrame({'subject_id':cal.subject_id}).to_csv(R/'audit/primary_calibration_300.csv',index=False)
     for meth,pred in [('logistic',pp),('isotonic',pi),('retraining',pr)]:
      results.append(evaluate('mimic_'+meth+'_300',testdf.aki,pred)); mim.loc[test,'p_'+meth]=pred
  pd.DataFrame(records).to_csv(R/'results/repeated_adaptation.csv',index=False); logging.info('Sample size %s completed',n)
 iso_p=mim.loc[test,'p_isotonic'].to_numpy()
 (R/'results/isotonic_boundaries.json').write_text(json.dumps({'n':len(test),'zeros':int((iso_p==0).sum()),'ones':int((iso_p==1).sum()),'logit_evaluation_default_epsilon':1e-6,'probabilities_for_auc_and_brier':'unmodified'},indent=2))
 cliprows=[]
 for eps in [1e-6,1e-3,1e-2]:
  rr=evaluate('isotonic_logit_eps_'+str(eps),mim.aki.iloc[test],iso_p,clip_eps=eps); rr['logit_epsilon']=eps; cliprows.append(rr)
 pd.DataFrame(cliprows).to_csv(R/'results/isotonic_logit_sensitivity.csv',index=False)
 pd.DataFrame(results).to_csv(R/'results/performance.csv',index=False); mim.to_parquet(R/'data/mimic_predictions.parquet',index=False)
 subgroup=[]
 for cname,d in [('inspire_test',ins.iloc[te]),('mimic_test',mim.iloc[test])]:
  for sex in [0,1]:
   g=d[d.sex_female==sex]
   for pred in ['p']+(['p_logistic'] if cname=='mimic_test' else []):
    subgroup.append(evaluate(cname+('_female_' if sex else '_male_')+pred,g.aki,g[pred]))
 pd.DataFrame(subgroup).to_csv(R/'results/sex_subgroups.csv',index=False)
 sens=[]
 for label,g in [('complete_core_labs',mim.dropna(subset=['baseline_creat','preop_hb','preop_bun','preop_sodium','preop_potassium'])),('baseline_le8',mim[mim.baseline_creat<=8])]:
  sens.append(evaluate(label,g.aki,g.p))
 broad=prepare(pd.read_parquet(R/'data/mimic_strict_cohort.parquet')); broad['p']=applycal(mo.predict_proba(broad[F].astype(float))[:,1],beta); sens.append(evaluate('strict_next_day_linkage',broad.aki,broad.p))
 sens.append(evaluate('relative_criterion_only',mim.aki_relative,mim.p))
 sens.append(evaluate('stage2plus_creatinine',mim.aki_stage2plus,mim.p))
 same=mim[mim.has_same_admission_baseline]; sens.append(evaluate('same_admission_baseline_available',same.aki,same.p))
 shifted=ins[ins.aki_date_aligned.notna()].copy(); shiftedtest=shifted[shifted.partition=='test']
 sens.append(evaluate('inspire_date_aligned_fixed_model',shiftedtest.aki_date_aligned,shiftedtest.p))
 sens.append(evaluate('inspire_original_window_paired',shiftedtest.aki,shiftedtest.p))
 # An outcome-window model is refit only on the original training patients,
 # using the training-selected configuration and its own source calibration.
 shiftmodel=model(GRID[best]); st=shifted[shifted.partition=='train']; sv=shifted[shifted.partition=='validation']
 shiftmodel.fit(st[F],st.aki_date_aligned.astype(int)); bs=fitcal(sv.aki_date_aligned,shiftmodel.predict_proba(sv[F])[:,1])
 sens.append(evaluate('inspire_date_aligned_refit',shiftedtest.aki_date_aligned,applycal(shiftmodel.predict_proba(shiftedtest[F])[:,1],bs)))
 sens.append(evaluate('mimic_date_aligned_source_refit',mim.aki.iloc[test],applycal(shiftmodel.predict_proba(mim.iloc[test][F])[:,1],bs)))
 shiftmodel.save_model(R/'models/inspire_date_aligned_xgb.json')
 (R/'models/date_aligned_calibration.json').write_text(json.dumps({'alpha':float(bs[0]),'beta':float(bs[1]),'features':F},indent=2))
 pd.DataFrame(sens).to_csv(R/'results/sensitivity.csv',index=False)
 extra=[]; ext=mim[mim.partition=='test'].copy()
 edges=mim.baseline_creat.quantile([.25,.5,.75]).to_numpy(); ext['creatinine_quartile']=np.searchsorted(edges,ext.baseline_creat,side='left')+1
 for label,mask in [(f'creatinine_Q{k}',ext.creatinine_quartile==k) for k in range(1,5)]+[('cardiac',ext.surgery_cat==0),('noncardiac',ext.surgery_cat!=0),('age_lt65',ext.age<65),('age_ge65',ext.age>=65)]+[(f'surgery_{k}',ext.surgery_cat==k) for k in range(1,8)]:
  g=ext[mask]
  if len(g)>=30 and g.aki.sum()>=5 and (1-g.aki).sum()>=5: extra.append(evaluate(label,g.aki,g.p))
  else: extra.append(dict(analysis=label,n=len(g),events=int(g.aki.sum()),reason='fewer than 30 patients or fewer than 5 in either outcome class'))
 pd.DataFrame(extra).to_csv(R/'results/additional_subgroups.csv',index=False)
 (R/'results/creatinine_quartile_boundaries.json').write_text(json.dumps({'cutpoints':edges.tolist(),'definition':'whole external cohort baseline quartiles; lower bin includes ties; evaluated in fixed test'},indent=2))
 window={'primary_n':len(ins),'primary_events':int(ins.aki.sum()),'date_aligned_n_same_records':len(shifted),'date_aligned_events':int(shifted.aki_date_aligned.sum()),'lost_followup':int(ins.aki_date_aligned.isna().sum()),'primary_events_in_paired_records':int(shifted.aki.sum()),'positive_to_negative':int(((shifted.aki==1)&(shifted.aki_date_aligned==0)).sum()),'negative_to_positive':int(((shifted.aki==0)&(shifted.aki_date_aligned==1)).sum())}
 (R/'results/window_sensitivity_counts.json').write_text(json.dumps(window,indent=2))
 missing=pd.DataFrame({'feature':BASE_FEATURES,'inspire_missing_pct':ins[BASE_FEATURES].isna().mean().values*100,'mimic_missing_pct':mim[BASE_FEATURES].isna().mean().values*100}); missing['difference_pp']=missing.mimic_missing_pct-missing.inspire_missing_pct; missing.to_csv(R/'results/missingness.csv',index=False)
 summary={'n_inspire_total':len(ins),'n_train':len(tr),'n_validation':len(va),'n_internal_test':len(te),'n_mimic_total':len(mim),'n_adaptation_pool':len(pool),'n_external_test':len(test),'n_bootstrap':1000,'repeats':100,'sample_sizes':[n for n in sizes if n<len(pool)],'inspire_alpha':float(beta[0]),'inspire_beta':float(beta[1]),'features':BASE_FEATURES,'model_features':F,'selection_metric':'mean training-CV log loss'}
 assert len(tr)+len(va)+len(te)==len(ins); assert len(pool)+len(test)==len(mim)
 (R/'results/summary.json').write_text(json.dumps(summary,indent=2)); logging.info('Analysis complete: %s',summary)
if __name__=='__main__': main()
