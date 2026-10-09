from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
_font_dir=Path(__file__).resolve().parents[1]/'fonts'
assert (_font_dir/'LiberationSans-Regular.ttf').exists(),'Bundled Liberation Sans fonts missing'
for _font_file in _font_dir.glob('LiberationSans-*.ttf'): font_manager.fontManager.addfont(_font_file)
matplotlib.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'Liberation Sans'})
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score,roc_curve
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from xgboost import XGBClassifier, DMatrix
R=Path(__file__).resolve().parents[1]
LABELS={'n':'Patients','aki':'Acute kidney injury','age':'Age (years)','sex_female':'Female sex','baseline_creat':'Baseline creatinine (mg/dL)','preop_hb':'Haemoglobin (g/dL)','preop_albumin':'Albumin (g/dL)','preop_bun':'Blood urea nitrogen (mg/dL)','preop_sodium':'Sodium (mmol/L)','preop_potassium':'Potassium (mmol/L)','emergency':'Emergency status / admission proxy','surgery_cat':'Procedure category'}
METHODS={'p':'Source-calibrated model','p_raw':'Uncalibrated source model','p_logistic':'Local logistic recalibration','p_isotonic':'Local isotonic regression','p_retraining':'Local de novo refit','treat_all':'Treat all','treat_none':'Treat none'}

def save(fig,name):
 fig.tight_layout(); fig.savefig(R/f'figures/{name}.pdf',bbox_inches='tight'); fig.savefig(R/f'figures/{name}.png',dpi=220,bbox_inches='tight'); plt.close(fig)
def main():
 s=json.loads((R/'results/summary.json').read_text()); ins=pd.read_parquet(R/'data/inspire_predictions.parquet'); mim=pd.read_parquet(R/'data/mimic_predictions.parquet'); perf=pd.read_csv(R/'results/performance.csv'); reps=pd.read_csv(R/'results/repeated_adaptation.csv'); F=s['features']
 rows=[]
 for f in F+['aki']:
  row={'feature':f}
  for name,d in [('INSPIRE',ins),('MIMIC',mim)]:
   v=d[f].dropna(); row[name+'_observed']=len(v); row[name+'_median']=v.median(); row[name+'_q25']=v.quantile(.25); row[name+'_q75']=v.quantile(.75); row[name+'_mean']=v.mean(); row[name+'_sd']=v.std()
  rows.append(row)
 pd.DataFrame(rows).to_csv(R/'tables/table1_characteristics.csv',index=False)
 display=[]
 for f in ['n','aki']+F:
  if f=='surgery_cat': continue
  row={'Characteristic':LABELS[f]}
  for name,d in [('INSPIRE',ins),('MIMIC',mim)]:
   if f=='n': text=str(len(d))
   elif f in ['aki','sex_female','emergency']: text=f"{int(d[f].sum())} ({d[f].mean()*100:.1f}%)"
   else:
    v=d[f].dropna(); digits=2 if f=='baseline_creat' else 1 if f in ['preop_hb','preop_albumin','preop_potassium'] else 0; text=f"{v.median():.{digits}f} [{v.quantile(.25):.{digits}f}, {v.quantile(.75):.{digits}f}]"
   row[name]=text
   row[name+' missing (%)']='0.0' if f=='n' else f'{d[f].isna().mean()*100:.1f}'
  display.append(row)
 for k,name in enumerate(['cardiac','vascular','thoracic','neurosurgical','abdominal','genitourinary','orthopaedic','other']):
  display.append({'Characteristic':'Surgery: '+name,**{c:f"{int((d.surgery_cat==k).sum())} ({(d.surgery_cat==k).mean()*100:.1f}%)" for c,d in [('INSPIRE',ins),('MIMIC',mim)]}})
 pd.DataFrame(display).to_csv(R/'tables/table1_display.csv',index=False)
 phenotype=[]
 for label,d in [('INSPIRE',ins),('MIMIC',mim)]:
  for sex in [0,1]:
   g=d[d.sex_female==sex]; phenotype.append(dict(cohort=label,sex='female' if sex else 'male',n=len(g),baseline_creatinine_median=g.baseline_creat.median(),absolute_only=int(((g.aki_absolute==1)&(g.aki_relative==0)).sum()),relative_only=int(((g.aki_relative==1)&(g.aki_absolute==0)).sum()),both=int(((g.aki_relative==1)&(g.aki_absolute==1)).sum()),aki=int(g.aki.sum()),stage1=int((g.aki_stage==1).sum()),stage2=int((g.aki_stage==2).sum()),stage3=int((g.aki_stage==3).sum())))
 pd.DataFrame(phenotype).to_csv(R/'tables/S4_outcome_components.csv',index=False)

 perf.to_csv(R/'tables/table2_performance.csv',index=False)
 ms=[x for x in ['alpha','beta','auroc','auprc','brier','cal_slope','cal_intercept','citl'] if x in reps]
 su=[]
 for (n,m),g in reps.groupby(['n_cal','method']):
  for v in ms:
   x=g[v].dropna()
   if not len(x): continue
   su.append(dict(n_cal=n,method=m,metric=v,valid_repeats=len(x),median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75),lo=x.quantile(.025),hi=x.quantile(.975)))
 su=pd.DataFrame(su); su.to_csv(R/'tables/table4_sample_size.csv',index=False); su[su.n_cal==300].to_csv(R/'tables/table3_methods.csv',index=False)
 for src,target in [('missingness','S2_missingness'),('cv','S3_hyperparameters'),('sex_subgroups','S4_sex'),('sensitivity','S7_sensitivity'),('logistic_baseline','S10_logistic_baseline'),('additional_subgroups','S11_subgroups')]: pd.read_csv(R/f'results/{src}.csv').to_csv(R/f'tables/{target}.csv',index=False)
 times=[]
 for name,d in [('inspire',ins),('mimic',mim)]:
  for f in ['baseline_creat']+[x for x in F if x.startswith('preop_')]:
   h=(d.index_lower-d[f+'_time'])/60; times.append(dict(cohort=name,feature=f,n_observed=int(h.notna().sum()),hours_median=h.median(),hours_q25=h.quantile(.25),hours_q75=h.quantile(.75),hours_before_cutoff_median=((d.predictor_cutoff-d[f+'_time'])/60).median(),violations=int((d[f+'_time']>=d.predictor_cutoff).sum()),reference='actual surgery start' if name=='inspire' else 'start of surgery date (not surgery time)'))
 pd.DataFrame(times).to_csv(R/'tables/S8_temporal_harmonization.csv',index=False)
 su.to_csv(R/'tables/S9_sample_size.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(7.2,8.3)); flow=json.loads((R/'results/cohort_flow.json').read_text()); stages=pd.read_csv(R/'tables/source_cohort_flow.csv')
 for ax,label,key,df in [(axes[0],'INSPIRE','inspire',ins),(axes[1],'MIMIC','mimic_date_linked',mim)]:
  ax.axis('off'); ax.set_title(label,weight='bold',fontsize=12)
  ns=stages[stages.cohort==label].n.to_list()
  if label=='INSPIRE':
   lines=[f'Source operations\nn = {ns[0]:,}',f'Adult eligible procedures\nInsertion H excluded\nn = {ns[1]:,}',f'Postoperative ICU admission\nwith complete recorded times\nn = {ns[2]:,}',f'Consistent times; ICU within\n24 h after operation end\nn = {ns[3]:,}']
  else:
   lines=[f'Source ICU stays\nn = {ns[0]:,}',f'Surgical or mixed ICU units\nn = {ns[1]:,}',f'Eligible procedure in admission\nInsertion H excluded\nICU stays = {ns[2]:,}',f'Same/next-day candidate stays\nn = {ns[3]:,}\nDeterministic adult matches\nn = {ns[-1]:,}; removed {ns[3]-ns[-1]:,}']
  ex=flow[key]['exclusions']; valid=ex['eligible_records']
  lines.extend([f'Baseline and follow-up available\nEligible encounters = {valid:,}\nExcluded: no baseline {ex.get("missing_preoperative_creatinine",0):,};\nno follow-up {ex.get("missing_postoperative_creatinine",0):,}; no labs {ex.get("no_labs",0):,}',f'First eligible encounter\nPatients = {len(df):,}; AKI = {int(df.aki.sum()):,}\nOther encounters removed = {valid-len(df):,}'])
  lines.append(f'Training {s["n_train"]:,}\nValidation {s["n_validation"]:,}\nInternal test {s["n_internal_test"]:,}' if label=='INSPIRE' else f'Adaptation pool {s["n_adaptation_pool"]:,}\nFixed test {s["n_external_test"]:,}\nLocal samples drawn from pool')
  ys=np.linspace(.94,.06,len(lines))
  for j,(y,t) in enumerate(zip(ys,lines)):
   ax.text(.5,y,t,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.35',fc='#edf2f7',ec='#30465e'))
   if j: ax.annotate('',xy=(.5,y+.060),xytext=(.5,ys[j-1]-.060),arrowprops=dict(arrowstyle='->'))
 save(fig,'figure1_flow')
 it=ins[ins.partition=='test']; mt=mim[mim.partition=='test']; fig,ax=plt.subplots(figsize=(6,5))
 for label,d in [('INSPIRE test',it),('MIMIC fixed test',mt)]:
  f,t,_=roc_curve(d.aki,d.p); ax.plot(f,t,label=f'{label} (AUROC {roc_auc_score(d.aki,d.p):.3f})')
 ax.plot([0,1],[0,1],'k--'); ax.set(xlabel='False positive rate',ylabel='True positive rate'); ax.legend(); save(fig,'figure2_roc')
 fig,axes=plt.subplots(2,2,figsize=(12,7),gridspec_kw={'height_ratios':[4,1]},sharex='col'); curves=[]
 for j,(d,cols) in enumerate([(it,['p_raw','p']),(mt,['p','p_logistic','p_isotonic','p_retraining'])]):
  ax=axes[0,j]
  for col in cols:
   p=d[col].to_numpy(); y=d.aki.to_numpy(); z=logit(np.clip(p,1e-6,1-1e-6))[:,None]
   grid=np.linspace(*np.quantile(p,[.02,.98]),100); zg=logit(np.clip(grid,1e-6,1-1e-6))[:,None]
   spline=SplineTransformer(n_knots=4,degree=3,include_bias=False).fit(z); X=spline.transform(z); G=spline.transform(zg)
   fit=lambda idx: LogisticRegression(C=10,max_iter=500).fit(X[idx],y[idx]).predict_proba(G)[:,1]
   smooth=fit(np.arange(len(y))); rng=np.random.default_rng(42001); boot=np.array([fit(rng.integers(len(y),size=len(y))) for _ in range(1000)]); lo,hi=np.quantile(boot,[.025,.975],axis=0)
   line,=ax.plot(grid,smooth,label=METHODS[col]); ax.fill_between(grid,lo,hi,color=line.get_color(),alpha=.10)
   yy,xx=calibration_curve(y,p,n_bins=8,strategy='quantile'); ax.scatter(xx,yy,s=15,color=line.get_color())
   axes[1,j].hist(p,bins=np.linspace(0,1,21),histtype='step',color=line.get_color())
   curves.extend(dict(cohort=['INSPIRE','MIMIC'][j],method=col,predicted=x,observed=v,lo=l,hi=h) for x,v,l,h in zip(grid,smooth,lo,hi))
  metriclabels=[('inspire_raw_test','Raw'),('inspire_calibrated_test','Source')] if j==0 else [('mimic_zero_shot_test','Source'),('mimic_logistic_300','Logistic'),('mimic_isotonic_300','Isotonic'),('mimic_retraining_300','De novo')]
  ann=['Model: slope / joint intercept / CITL']
  for key,title in metriclabels:
   rr=perf[perf.analysis==key].iloc[0]; ann.append(f'{title}: {rr.cal_slope:.3f} / {rr.cal_intercept:.3f} / {rr.citl:.3f}')
  ax.text(.40,.04,'\n'.join(ann),transform=ax.transAxes,fontsize=7,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
  ax.plot([0,1],[0,1],'k--'); ax.set(ylabel='Observed AKI probability',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=7,loc='upper left'); axes[1,j].set(xlabel='Predicted AKI probability',ylabel='Patients')
 axes[0,0].set_title('INSPIRE internal test'); axes[0,1].set_title('MIMIC fixed test; illustrative 300-patient sample'); save(fig,'figure3_calibration')
 pd.DataFrame(curves).to_csv(R/'tables/calibration_curves.csv',index=False)
 fig,axes=plt.subplots(2,2,figsize=(10,8))
 for ax,v,ideal,minn,title in [(axes[0,0],'cal_slope',1,0,'Slope: all sample sizes, full intervals'),(axes[0,1],'cal_slope',1,200,'Slope: samples of 200 or more'),(axes[1,0],'brier',None,0,'Overall prediction error'),(axes[1,1],'citl',0,0,'Mean risk calibration')]:
  g=su[(su.method=='logistic')&(su.metric==v)&(su.n_cal>=minn)]; ax.plot(g.n_cal,g['median'],'o-'); ax.fill_between(g.n_cal,g.lo,g.hi,alpha=.2); ax.set(xlabel='Local calibration patients',ylabel={'cal_slope':'Calibration slope','brier':'Brier score','citl':'Calibration-in-the-large'}[v],title=title)
  if ideal is not None: ax.axhline(ideal,color='black',ls='--')
 save(fig,'figure4_sample_size')
 fig,ax=plt.subplots(figsize=(7,5)); dca=[]; rng=np.random.default_rng(42001); thresholds=np.linspace(.05,.5,46)
 for col in ['p','p_logistic','p_isotonic','p_retraining','treat_all','treat_none']:
  y=mt.aki.to_numpy(); p=mt[col].to_numpy() if col in mt else np.ones(len(y)) if col=='treat_all' else np.zeros(len(y)); pred=p[:,None]>=thresholds; contrib=(pred*y[:,None]-pred*(1-y[:,None])*(thresholds/(1-thresholds)))
  point=contrib.mean(0); boot=np.empty((1000,len(thresholds)))
  for k in range(1000): boot[k]=contrib[rng.integers(len(y),size=len(y))].mean(0)
  low,high=np.quantile(boot,[.025,.975],axis=0); ax.plot(thresholds,point,label=METHODS[col]); ax.fill_between(thresholds,low,high,alpha=.15)
  dca.extend([dict(method=col,threshold=t,net_benefit=v,lo=l,hi=h) for t,v,l,h in zip(thresholds,point,low,high)])
 ax.set(xlabel='Risk threshold',ylabel='Net benefit',ylim=(-.1,.4)); ax.legend(fontsize=8); save(fig,'Sfigure2_decision_curve'); pd.DataFrame(dca).to_csv(R/'tables/decision_curve.csv',index=False)
 # Native TreeSHAP, raw margin of frozen source XGBoost, full held-out partitions.
 mo=XGBClassifier(); mo.load_model(R/'models/inspire_xgb.json'); shp=[]
 for label,d in [('INSPIRE test',it),('MIMIC test',mt)]:
  values=mo.get_booster().predict(DMatrix(d[s['model_features']].astype(float)),pred_contribs=True)[:,:-1]
  grouped=np.column_stack([values[:,:9],values[:,9:].sum(axis=1)])
  for f,v in zip(F,np.abs(grouped).mean(0)): shp.append(dict(cohort=label,feature=f,mean_absolute_shap=float(v)))
 pd.DataFrame(shp).to_csv(R/'tables/S5_SHAP.csv',index=False)
 fig,ax=plt.subplots(figsize=(8,5)); shapplot=pd.DataFrame(shp).assign(feature=lambda d:d.feature.map(LABELS)).pivot(index='feature',columns='cohort',values='mean_absolute_shap'); shapplot.loc[shapplot.mean(axis=1).sort_values().index].plot.barh(ax=ax); ax.set_xlabel('Mean absolute TreeSHAP (raw margin)'); ax.set_ylabel('Predictor'); ax.legend(title=None); save(fig,'Sfigure1_SHAP')
 definitions=[dict(feature=f,source=('age at surgery / anchor-year age' if f=='age' else 'recorded sex' if f=='sex_female' else 'INSPIRE emop / MIMIC emergency admission proxy' if f=='emergency' else 'indexed ICD-10-PCS body-system category, encoded by eight binary indicators' if f=='surgery_cat' else 'latest lab before anesthesia (INSPIRE) or procedure date (MIMIC); defined time windows')) for f in F]
 pd.DataFrame(definitions).to_csv(R/'tables/S6_features.csv',index=False)
 print('Tables and figures complete')
if __name__=='__main__': main()
