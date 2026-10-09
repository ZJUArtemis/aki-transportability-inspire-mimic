"""Additional retrospective sensitivity analyses; frozen source model unchanged."""
from pathlib import Path
import importlib.util,json
import numpy as np,pandas as pd
import statsmodels.api as sm
from scipy.special import logit,expit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
R=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('analysis',R/'scripts/02_analyse.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ins=pd.read_parquet(R/'data/inspire_predictions.parquet');mim=pd.read_parquet(R/'data/mimic_predictions.parquet');poolidx,testidx=train_test_split(np.arange(len(mim)),test_size=.2,stratify=mim.aki,random_state=43);pool=mim.iloc[poolidx];test=mim.iloc[testidx];reps=pd.read_csv(R/'results/repeated_adaptation.csv')
rows=[]
for name,d in [('adaptation_pool',pool),('fixed_test',test),('relative_inspire_test',ins[ins.partition=='test']),('relative_mimic_test',test)]:
 rows.append(a.evaluate(name,d.aki_relative if name.startswith('relative') else d.aki,d.p))
pd.DataFrame(rows).to_csv(R/'results/explanatory_performance.csv',index=False)
category=[]
for name,d in [('INSPIRE',ins),('MIMIC',mim)]:
 for cat,g in d.groupby('surgery_cat'):category.append(dict(cohort=name,category=int(cat),n=len(g),events=int(g.aki.sum()),observed=g.aki.mean(),predicted=g.p.mean()))
pd.DataFrame(category).to_csv(R/'tables/category_observed_predicted.csv',index=False)
z=logit(np.clip(mim.p,1e-6,1-1e-6));X=pd.get_dummies(mim.surgery_cat,prefix='category',drop_first=True,dtype=float);X.insert(0,'logit',z);fit=sm.GLM(mim.aki,sm.add_constant(X),family=sm.families.Binomial()).fit()
summary={'pool_slope':a.fitcal(pool.aki,pool.p)[1],'test_slope':a.fitcal(test.aki,test.p)[1],'slope_ratio':a.fitcal(test.aki,test.p)[1]/a.fitcal(pool.aki,pool.p)[1],'primary_percentile':float((reps[(reps.n_cal==300)&(reps.method=='logistic')].cal_slope<reps[(reps.n_cal==300)&(reps.method=='logistic')&(reps.repeat==0)].cal_slope.iloc[0]).mean()*100),'descriptive_category_adjusted_slope':float(fit.params['logit']),'descriptive_category_adjusted_slope_ci':fit.conf_int().loc['logit'].tolist()}
# Regularised category-specific intercepts plus fixed frozen source logit offset.
# Penalise deviations of seven category coefficients; global intercept unpenalised.
def category_fit(d):
 Z=np.column_stack([np.ones(len(d))]+[(d.surgery_cat.to_numpy()==k).astype(float) for k in range(1,8)]);off=logit(np.clip(d.p.to_numpy(),1e-6,1-1e-6));b=np.zeros(8);pen=np.diag([0]+[1.]*7)
 for _ in range(100):
  mu=expit(off+Z@b);step=np.linalg.solve(Z.T@((mu*(1-mu))[:,None]*Z)+pen,Z.T@(d.aki.to_numpy()-mu)-pen@b);b+=step
  if abs(step).max()<1e-9:break
 assert np.max(np.abs(Z.T@(d.aki.to_numpy()-expit(off+Z@b))-pen@b))<1e-6
 return b
catreps=[]
for repeat in range(100):
 ix,_=train_test_split(np.arange(len(pool)),train_size=300,stratify=pool.aki,random_state=1000+repeat);c=pool.iloc[ix];b=category_fit(c);Z=np.column_stack([np.ones(len(test))]+[(test.surgery_cat.to_numpy()==k).astype(float) for k in range(1,8)]);p=expit(logit(np.clip(test.p,1e-6,1-1e-6))+Z@b);catreps.append(dict(n_cal=300,repeat=repeat,method='category_intercepts',**a.metrics(test.aki,p)))
 if repeat==0:
  assert set(c.subject_id)==set(pd.read_csv(R/'audit/primary_calibration_300.csv').subject_id)
  rows=[a.evaluate('category_intercepts_primary',test.aki,p)];pd.DataFrame(rows).to_csv(R/'results/category_update_performance.csv',index=False);(R/'models/category_intercepts.json').write_text(json.dumps({'coefficients':b.tolist(),'penalty':1,'source_logit_slope_fixed':1,'reference_category':0},indent=2))
pd.DataFrame(catreps).to_csv(R/'results/category_update_repeats.csv',index=False)
splits=[]
for seed in [43,44,45,46,47]:
 po,te=train_test_split(np.arange(len(mim)),test_size=.2,stratify=mim.aki,random_state=seed);p=mim.iloc[po];t=mim.iloc[te];baseline=a.metrics(t.aki,t.p);pr=[]
 for repeat in range(100):
  ix,_=train_test_split(np.arange(len(p)),train_size=300,stratify=p.aki,random_state=1000+repeat);c=p.iloc[ix];b=a.fitcal(c.aki,c.p);pr.append(dict(split_seed=seed,repeat=repeat,**a.metrics(t.aki,a.applycal(t.p,b))))
 splits+=pr
 summary['split_'+str(seed)]={'pool_slope':float(a.fitcal(p.aki,p.p)[1]),'test_slope':float(baseline['cal_slope']),'expected_large_sample_slope':float(baseline['cal_slope']/a.fitcal(p.aki,p.p)[1])}
pd.DataFrame(splits).to_csv(R/'results/repeated_split_sensitivity.csv',index=False)
import subprocess,sys
subprocess.run([sys.executable,str(R/'scripts/18_centered_age.py')],check=True)
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
_font_dir=Path(__file__).resolve().parents[1]/'fonts'
assert (_font_dir/'LiberationSans-Regular.ttf').exists(),'Bundled Liberation Sans fonts missing'
for _font_file in _font_dir.glob('LiberationSans-*.ttf'): font_manager.fontManager.addfont(_font_file)
matplotlib.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'Liberation Sans'})
import matplotlib.pyplot as plt
catdf=pd.DataFrame(category);fig=plt.figure(figsize=(7.2,7.2));gs=fig.add_gridspec(2,2);axes=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])]
names=['Cardiac','Vascular','Thoracic','Neuro','Abdominal','GU','Orthopaedic','Other']
for ax,name in zip(axes[:2],['INSPIRE','MIMIC']):
 g=catdf[catdf.cohort==name].set_index('category').reindex(range(8));ax.plot(range(8),g.observed*100,'o-',label='Observed AKI');ax.plot(range(8),g.predicted*100,'s--',label='Mean predicted');ax.set(title=name,ylabel='AKI risk (%)',ylim=(0,50),xticks=range(8),xticklabels=names);ax.tick_params(axis='x',rotation=60);ax.legend(fontsize=8)
g=pd.DataFrame(splits).groupby('split_seed').cal_slope;median=g.median();low=g.quantile(.025);high=g.quantile(.975);axes[2].errorbar(median.index,median,yerr=[median-low,high-median],fmt='o',label='300-patient median / empirical interval');axes[2].plot(median.index,[summary['split_'+str(k)]['expected_large_sample_slope'] for k in median.index],'s--',label='Test/pool slope ratio');axes[2].axhline(1,color='black',ls=':');axes[2].set(xlabel='Pool/test split seed',ylabel='Test calibration slope',xticks=median.index);axes[2].legend(fontsize=7);fig.tight_layout();fig.savefig(R/'figures/figure5_case_mix.pdf',bbox_inches='tight');fig.savefig(R/'figures/figure5_case_mix.png',dpi=220,bbox_inches='tight');plt.close(fig)
(R/'results/explanatory_summary.json').write_text(json.dumps(summary,indent=2));print('Additional sensitivity analyses complete')
