"""Render all manuscript numbers and formal tables from completed analysis outputs."""
from pathlib import Path
import json,re,shutil
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]; O=R/'manuscript'; T=R/'templates'
LABELS={'age':'Age (years)','sex_female':'Female sex','baseline_creat':'Baseline creatinine (mg/dL)','preop_hb':'Haemoglobin (g/dL)','preop_albumin':'Albumin (g/dL)','preop_bun':'Blood urea nitrogen (mg/dL)','preop_sodium':'Sodium (mmol/L)','preop_potassium':'Potassium (mmol/L)','emergency':'Emergency status / admission proxy','surgery_cat':'Procedure category'}
ML={'auroc':'AUROC','auprc':'AUPRC','brier':'Brier score','cal_intercept':'Joint intercept','cal_slope':'Calibration slope','citl':'CITL','prevalence':'AKI proportion','alpha':'Local intercept','beta':'Local slope coefficient'}
AN={'inspire_raw_test':'INSPIRE uncalibrated test','inspire_calibrated_test':'INSPIRE source-calibrated test','mimic_zero_shot_all':'MIMIC whole cohort, zero-shot','mimic_zero_shot_test':'MIMIC fixed test, zero-shot','mimic_logistic_300':'MIMIC local logistic, illustrative','mimic_isotonic_300':'MIMIC local isotonic, illustrative','mimic_retraining_300':'MIMIC local de novo refit, illustrative','complete_core_labs':'Complete core laboratories','baseline_le8':'Baseline creatinine at most 8 mg/dL','strict_next_day_linkage':'Strict next-day ICU linkage','relative_criterion_only':'Relative-criterion endpoint','stage2plus_creatinine':'Creatinine stage 2 or higher','same_admission_baseline_available':'Same-admission baseline available','inspire_date_aligned_fixed_model':'INSPIRE date-aligned label, fixed model','inspire_original_window_paired':'INSPIRE original label, paired patients','inspire_date_aligned_refit':'INSPIRE date-aligned model, internal test','mimic_date_aligned_source_refit':'Date-aligned source model, MIMIC test','lr_inspire_raw_test':'Logistic baseline, INSPIRE uncalibrated','lr_inspire_calibrated_test':'Logistic baseline, INSPIRE calibrated','lr_mimic_calibrated_test':'Logistic baseline, MIMIC calibrated','cardiac':'Cardiac-coded procedures','noncardiac':'Noncardiac procedures','age_lt65':'Age below 65 years','age_ge65':'Age 65 years or older'}
for k in range(1,5): AN[f'creatinine_Q{k}']=f'Baseline creatinine cutpoint group {k}'
for k,v in enumerate(['Cardiac','Vascular','Thoracic','Neurosurgical','Abdominal','Genitourinary','Orthopaedic','Other']): AN[f'surgery_{k}']=v+' procedures'
for cohort in ['inspire','mimic']:
 for sex in ['male','female']:
  for suffix in ['p','p_logistic']: AN[f'{cohort}_test_{sex}_{suffix}']=f'{cohort.upper()} {sex.title()}, '+('source calibrated' if suffix=='p' else 'local logistic')

def esc(s):
 s=str(s)
 for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#'),('≥',r'$\geq$'),('≤',r'$\leq$')]: s=s.replace(a,b)
 return s

def table(df,caption,name,widths=None):
 d=df.copy().fillna('--')
 for c in d:
  d[c]=d[c].map(lambda x:f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x))
 n=len(d.columns); widths=widths or ([.30]+[.64/(n-1)]*(n-1) if n>1 else [.94])
 target=.88 if n>=7 else .90
 widths=[w*target/sum(widths) for w in widths]
 fmt=''.join(r'>{\raggedright\arraybackslash}p{'+f'{w:.3f}'+r'\linewidth}' for w in widths)
 tex=d.to_latex(index=False,escape=True,longtable=True,column_format=fmt,caption=esc(caption))
 if name.startswith('table2'):
  tex=re.sub(r'\[(-?\d+\.\d{4}, -?\d+\.\d{4})\]',lambda m:r'\mbox{['+m[1]+']}',tex)
 tex=tex.replace(r'\caption[]{',r'\caption*{').replace(r'\caption{',r'\caption*{')
 (O/f'{name}.tex').write_text(r'{\small\setlength{\tabcolsep}{3pt}'+ '\n'+tex+'}\n')
 return '\\input{'+name+'.tex}\n'

def performance(df,caption,name):
 out=''
 for j,metrics in enumerate([['auroc','auprc','brier'],['cal_intercept','cal_slope','citl']]):
  d=pd.DataFrame({'Analysis':df.analysis.map(AN),'Patients':df.n.astype(int),'Events':df.events.astype(int)})
  for k in metrics: d[ML[k]]=[f'{r[k]:.4f} [{r[k+"_lo"]:.4f}, {r[k+"_hi"]:.4f}]' if pd.notna(r[k]) else 'Not estimated' for _,r in df.iterrows()]
  out+=table(d,caption+(' (a). Discrimination and overall prediction error.' if j==0 else ' (b). Calibration intercept, slope and calibration-in-the-large.')+' Estimates [95% bootstrap CI].',name+str(j),([.26,.07,.07,.19,.19,.19] if name=='table2' else [.30,.075,.065,.16,.16,.16]))
 return out

def main():
 O.mkdir(exist_ok=True)
 orig=R/'manuscript_original/submission'
 for f in ['wlscirep.cls','naturemag-doi.bst']:
  source=T/f if (T/f).exists() else orig/f
  if source.resolve()!=(O/f).resolve(): shutil.copy2(source,O/f)
 shutil.copy2(T/'references.bib',O/'references.bib')
 s=json.loads((R/'results/summary.json').read_text()); hp=json.loads((R/'models/calibration.json').read_text())['best_hp']
 ins=pd.read_parquet(R/'data/inspire_predictions.parquet'); mim=pd.read_parquet(R/'data/mimic_predictions.parquet')
 pf=pd.read_csv(R/'results/performance.csv'); explanatory=pd.read_csv(R/'results/explanatory_performance.csv'); aged=pd.concat([pd.read_csv(R/'results/age_centered_performance.csv'),pd.read_csv(R/'results/age_support_performance.csv')],ignore_index=True); exsum=json.loads((R/'results/explanatory_summary.json').read_text()); sens=pd.read_csv(R/'results/sensitivity.csv'); lr=pd.read_csv(R/'results/logistic_baseline.csv'); sex=pd.read_csv(R/'results/sex_subgroups.csv'); extra=pd.read_csv(R/'results/additional_subgroups.csv'); allperf=pd.concat([pf,sens,lr,sex,extra,explanatory,aged]).set_index('analysis')
 su=pd.read_csv(R/'tables/table4_sample_size.csv'); cats=pd.read_csv(R/'results/category_update_repeats.csv'); catstats=[]
 for metric in ['brier','cal_slope','citl']:
  x=cats[metric]; catstats.append(dict(n_cal=300,method='category_intercepts',metric=metric,median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75),lo=x.quantile(.025),hi=x.quantile(.975)))
 su=pd.concat([su,pd.DataFrame(catstats)],ignore_index=True); reps=pd.read_csv(R/'results/repeated_adaptation.csv'); times=pd.read_csv(R/'tables/S8_temporal_harmonization.csv').set_index(['cohort','feature']); window=json.loads((R/'results/window_sensitivity_counts.json').read_text())
 nums={k:(f'{v:,}' if isinstance(v,int) else str(v)) for k,v in s.items() if not isinstance(v,list)}
 agecomposition=json.loads((R/'results/age_support_summary.json').read_text())['above90_composition']
 nums['age_anchor91']=str(agecomposition['anchor_age_91']); nums['age_offset_above90']=str(agecomposition['anchor_age_at_most89_with_year_offset'])
 nums['age_above90_all']=str(int(mim.age.gt(90).sum())); nums['age_above90_test']=str(int((mim.age.gt(90)&mim.partition.eq('test')).sum()))
 def ci(label,metric):
  r=allperf.loc[label]; return f'{r[metric]:.3f} ({r[metric+"_lo"]:.3f}, {r[metric+"_hi"]:.3f})'
 mapping={'internal':'inspire_calibrated_test','external':'mimic_zero_shot_test','local':'mimic_logistic_300','lr_internal':'lr_inspire_calibrated_test','lr_external':'lr_mimic_calibrated_test','paired':'inspire_original_window_paired','aligned_fixed':'inspire_date_aligned_fixed_model','aligned_refit':'inspire_date_aligned_refit','aligned_external':'mimic_date_aligned_source_refit','strict':'strict_next_day_linkage','relative':'relative_criterion_only','stage2':'stage2plus_creatinine','same_admission':'same_admission_baseline_available','male':'mimic_test_male_p','female':'mimic_test_female_p','cardiac':'cardiac','noncardiac':'noncardiac','q4':'creatinine_Q4','denovo':'mimic_retraining_300','relative_internal':'relative_inspire_test','relative_external':'relative_mimic_test','age_centered':'mimic_age_centered_test','age_centered_all':'mimic_age_centered_all','whole':'mimic_zero_shot_all','age_support_test':'mimic_age_le90_test','age_support_all':'mimic_age_le90_all'}
 for prefix,label in mapping.items():
  for metric in ['auroc','auprc','brier','cal_slope','citl']:
   key='slope' if metric=='cal_slope' else metric
   nums[f'{prefix}_{key}_ci']=ci(label,metric); nums[f'{prefix}_{key}']=f'{allperf.loc[label,metric]:.3f}'
  nums[prefix+'_n']=f'{int(allperf.loc[label,"n"]):,}'
 for prefix,d in [('ins',ins),('mim',mim)]:
  for key,col in [('female','sex_female'),('emergency','emergency'),('prevalence','aki')]: nums[prefix+'_'+key]=f'{d[col].mean()*100:.1f}'
  nums[prefix+'_cardiac']=f'{(d.surgery_cat==0).mean()*100:.1f}'; nums[prefix+'_age']=f'{d.age.median():.0f}'; nums[prefix+'_events']=f'{int(d.aki.sum()):,}'
  nums[prefix+'_albumin_missing']=f'{d.preop_albumin.isna().mean()*100:.1f}'
  for k in range(1,4): nums[f'{prefix}_stage{k}']=f'{int((d.aki_stage==k).sum()):,}'
  for key,mask in [('absolute_only',(d.aki_absolute==1)&(d.aki_relative==0)),('relative_only',(d.aki_relative==1)&(d.aki_absolute==0)),('both',(d.aki_relative==1)&(d.aki_absolute==1))]: nums[prefix+'_'+key]=f'{int(mask.sum()):,}'
  for key,feature in [('na','preop_sodium'),('k','preop_potassium')]: nums[prefix+'_'+key+'_hours']=f'{times.loc[("inspire" if prefix=="ins" else "mimic",feature),"hours_median"]:.1f}'
 for key in ['same','other','missing']: nums['mim_baseline_'+key]=f'{int((mim.baseline_hadm_relation==key).sum()):,}'
 nums.update({k:f'{v:g}' for k,v in hp.items()}); nums['trees']=str(hp['n_estimators']); nums['depth']=str(hp['max_depth']); nums['inspire_alpha']=f'{s["inspire_alpha"]:.3f}'; nums['inspire_beta']=f'{s["inspire_beta"]:.3f}'
 local=reps[(reps.n_cal==300)&(reps.repeat==0)&(reps.method=='logistic')].iloc[0]; nums['local_alpha']=f'{local.alpha:.3f}'; nums['local_beta']=f'{local.beta:.3f}'
 paired=reps[reps.n_cal==300].pivot(index='repeat',columns='method',values='brier')
 for method in ['isotonic','retraining']: nums['wins_'+method]=str(int((paired.logistic<paired[method]).sum()))
 nums['wins_retraining_over_logistic']=str(int((paired.retraining<paired.logistic).sum()))
 for method in ['logistic','retraining','isotonic']:
  for metric in ['brier','cal_slope','auroc']:
   nums[method+'_median_'+metric]=f'{reps[(reps.n_cal==300)&(reps.method==method)][metric].median():.3f}'
 for n in [300,2000]:
  row=su[(su.method=='logistic')&(su.n_cal==n)&(su.metric=='cal_slope')].iloc[0]; nums[f'slope{n}_median']=f'{row["median"]:.3f}'; nums[f'slope{n}_interval']=f'{row.lo:.3f}--{row.hi:.3f}'
 for k,v in {'aligned_n':'date_aligned_n_same_records','aligned_lost':'lost_followup','paired_events':'primary_events_in_paired_records','aligned_events':'date_aligned_events','positive_to_negative':'positive_to_negative','negative_to_positive':'negative_to_positive'}.items(): nums[k]=f'{window[v]:,}'
 nums['aligned_prevalence']=f'{window["date_aligned_events"]/window["date_aligned_n_same_records"]*100:.1f}'; boundary=json.loads((R/'results/isotonic_boundaries.json').read_text()); nums['iso_zeros']=str(boundary['zeros']); nums['iso_ones']=str(boundary['ones'])
 qrows=extra[extra.analysis.str.startswith('creatinine_Q')]; nums['qgroup_sizes']=', '.join(str(int(x)) for x in qrows.n.iloc[:-1])+' and '+str(int(qrows.n.iloc[-1])); nums['qgroup_auroc_range']=f'{qrows.auroc.min():.3f}--{qrows.auroc.max():.3f}'
 carefile=R/'tables/icu_careunits.csv'; care=pd.read_csv(carefile if carefile.exists() else R/'tables/icu_careunits_public.csv'); care=care[care.careunit!='Other units (each fewer than 10)'].set_index('careunit'); care.n=pd.to_numeric(care.n); total_icu=json.loads((R/'results/cohort_flow.json').read_text())['mimic_source_icu']; nums['mim_source_icu']=f'{total_icu:,}'; nums['micu_n']=f'{int(care.loc["Medical Intensive Care Unit (MICU)","n"]):,}'; nums['micu_pct']=f'{care.loc["Medical Intensive Care Unit (MICU)","n"]/total_icu*100:.1f}' 
 ir=reps[(reps.n_cal==300)&(reps.method=='isotonic')]; ip=ir.loc[ir.repeat==0,'cal_slope'].iloc[0]; nums['iso_primary_slope']=f'{ip:.3f}'; nums['iso_primary_percentile']=f'{(ir.cal_slope<ip).mean()*100:.0f}'
 for prefix,name in [('ins','inspire'),('mim','mimic')]:
  cd=pd.read_parquet(R/f'data/{name}_candidate_audit.parquet'); excluded=int(cd.reason_excluded.eq('missing_preoperative_creatinine').sum()); nums[prefix+'_baseline_excluded']=f'{excluded:,}'; nums[prefix+'_baseline_candidates']=f'{len(cd):,}'; nums[prefix+'_baseline_exclusion_pct']=f'{excluded/len(cd)*100:.1f}'
 splits=pd.read_csv(R/'results/repeated_split_sensitivity.csv').groupby('split_seed').cal_slope.median(); nums['split_slope_min']=f'{splits.min():.2f}'; nums['split_slope_max']=f'{splits.max():.2f}'; nums['category_median_slope']=f'{cats.cal_slope.median():.3f}'; nums['category_slope_interval']=f'{cats.cal_slope.quantile(.025):.3f}--{cats.cal_slope.quantile(.975):.3f}'; cp=pd.read_csv(R/'results/category_update_performance.csv').iloc[0]; nums['category_primary_percentile']=f'{(cats.citl<cp.citl).mean()*100:.0f}'
 age=json.loads((R/'results/age_centered_summary.json').read_text()); nums['age_changed_pct']=f'{age["test"]["changed_pct"]:.1f}'; nums['ins_age_le60_pct']=f'{ins.age.le(60).mean()*100:.1f}'; eligible=pd.read_parquet(R/'data/inspire_candidate_audit.parquet'); eligible=eligible[eligible.reason_excluded=='']; nums['ins_eligible_age_le60_pct']=f'{eligible.age.le(60).mean()*100:.1f}'
 nums['category_median_auroc']=f'{cats.auroc.median():.3f}'; nums['category_median_brier']=f'{cats.brier.median():.4f}'; nums['category_adjusted_ci']='--'.join(f'{x:.3f}' for x in exsum['descriptive_category_adjusted_slope_ci'])
 nums.update({key:f'{exsum[key]:.3f}' for key in ['pool_slope','slope_ratio']}); nums['primary_percentile']=f'{exsum["primary_percentile"]:.0f}'; nums['category_adjusted_slope']=f'{exsum["descriptive_category_adjusted_slope"]:.3f}'; nums['whole_target_slope']=f'{allperf.loc["mimic_zero_shot_all","cal_slope"]:.3f}'
 nums['whole_slope_ci_short']=f'{allperf.loc["mimic_zero_shot_all","cal_slope_lo"]:.3f}--{allperf.loc["mimic_zero_shot_all","cal_slope_hi"]:.3f}'
 def render(text):
  return re.sub(r'<<([a-zA-Z0-9_]+)>>',lambda m:nums[m[1]],text)
 body=render((T/'main_body.tex').read_text()); paragraphs={}
 def paragraph(m):
  key,content=m[1],m[2]; paragraphs[key]=content
  return r'\linelabel{'+key+'-start}'+content+r'\linelabel{'+key+'-end}'
 body=re.sub(r'@@(\w+)@@\n(.*?)(?=\n\n|\Z)',paragraph,body,flags=re.S)
 title='External transportability and recalibration of a surgical ICU acute kidney injury model from INSPIRE to MIMIC-IV'
 abstract=render(r'''Transport of postoperative acute kidney injury (AKI) models depends on predictor timing, outcome definitions and calibration. We developed XGBoost using <<n_inspire_total>> INSPIRE surgical ICU patients and calibrated it in an independent validation partition. Internal test AUROC was <<internal_auroc_ci>> and calibration slope <<internal_slope_ci>>; parentheses denote 95\% patient-bootstrap confidence intervals. In all <<n_mimic_total>> MIMIC-IV patients, zero-shot AUROC was <<whole_auroc_ci>> and slope <<whole_slope_ci>>. The patient-disjoint fixed test (n=<<n_external_test>>) was reserved for comparing updates fitted in a separate adaptation pool; its zero-shot AUROC was <<external_auroc_ci>> and slope <<external_slope_ci>>. Across 100 repeated 300-patient samples, logistic recalibration gave median fixed-test slope <<slope300_median>> (empirical 95\% interval <<slope300_interval>>). Across five target splits, median slopes ranged from <<split_slope_min>> to <<split_slope_max>>. Local de novo refitting had a similar observed median Brier score but a slope further from one. A date-aligned source endpoint improved external discrimination and slope while increasing average underprediction. Source calibration did not ensure external calibration; local updating varied with adaptation sampling and outcome definitions. Independent evaluation of temporal comparability and calibration remains necessary before clinical use.''')

 pre=r'''\documentclass[fleqn,10pt]{wlscirep}
\usepackage[T1]{fontenc}
\usepackage{etoolbox}
\AtBeginEnvironment{thebibliography}{\raggedright}
\usepackage{amsmath,amssymb,lineno,longtable,booktabs,graphicx,pdflscape,array,caption,xcolor,xurl}
\providecommand{\JournalTitle}[1]{#1}
\title{TITLE}
\author[1,*]{Ge Gao}
\affil[1]{Department of Anesthesiology, The First Affiliated Hospital, Zhejiang University School of Medicine, Hangzhou, Zhejiang, China}
\affil[*]{Corresponding author: gaoge2018@zju.edu.cn}
\begin{abstract}
ABSTRACT
\end{abstract}
\begin{document}
\maketitle
\linenumbers
'''.replace('TITLE',title).replace('ABSTRACT',abstract)
 main=pre+body+'\n\\bibliography{references}\n\\clearpage\n'
 main+=table(pd.read_csv(R/'tables/table1_display.csv',dtype=str).fillna('0.0'),'Table 1. Cohort characteristics. Values are n (%) or observed-only median [IQR]. Missing percentages use the full cohort denominator. Procedure category is completely observed. INSPIRE age medians and quartiles are computed from released five-year bin labels using empirical median and linearly interpolated quartiles. The publisher excluded ages below 18 and above 90 before binning; label 20 therefore covers released ages 18--22. Exact ages are unavailable. The median label changes from 65 in the final patient cohort to 60 in laboratory-eligible encounters because the fractions with labels at most 60 are 49.8% and 50.2%, respectively.','table1',[.30,.22,.09,.22,.09])
 main+='\\clearpage\n\\begin{landscape}\n'; main+=performance(pf,'Table 2. Internal and external performance','table2'); main+='\\end{landscape}\n\\clearpage\n'
 for n,dd in [(3,su[(su.n_cal==300)&su.metric.isin(['brier','cal_slope','citl'])]),(4,su[(su.method=='logistic')&su.metric.isin(['brier','cal_slope','citl'])])]:
  d=pd.DataFrame({'Local n':dd.n_cal,'Method':dd.method.replace({'logistic':'Logistic','isotonic':'Isotonic','retraining':'Local de novo refit','category_intercepts':'Category intercepts'}),'Measure':dd.metric.map(ML),'Median [IQR]':[f'{r["median"]:.4f} [{r.q25:.4f}, {r.q75:.4f}]' for _,r in dd.iterrows()],'95% empirical interval':[f'{r.lo:.4f}, {r.hi:.4f}' for _,r in dd.iterrows()]})
  main+=table(d,f'Table {n}. '+('Comparison of local adaptation methods at 300 patients.' if n==3 else 'Logistic recalibration stability across sample sizes.')+' 100 stratified repetitions; intervals reflect local-sample variability conditional on the fixed test.','table'+str(n),[.075,.17,.18,.255,.24])
 caps={'figure5_case_mix':'Procedure-category observed and mean predicted risk in each whole cohort (source includes development patients), and logistic updating across five different 80/20 target splits. Error bars show empirical intervals across 100 adaptation samples per split; the slope ratio is descriptive. GU denotes genitourinary and Neuro denotes neurosurgical procedures. These post hoc analyses do not identify a causal mechanism.', 'figure1_flow':'Participant flow and sequential exclusions. Source and intermediate units are operations or ICU stays; the final cohorts contain one encounter per patient. Steps may apply multiple eligibility conditions as labelled.','figure2_roc':'Receiver operating characteristic curves for the source-calibrated model in independent internal and external test patients.','figure3_calibration':'Calibration in internal and external test patients. Curves are descriptive cubic-logit-spline estimates over the 2nd--98th prediction percentiles; shading denotes pointwise 95 percent intervals from 1,000 patient bootstraps. Points show quantile-bin observed fractions; lower panels show prediction distributions. External updating uses the illustrative 300-patient sample. Logit-based isotonic summaries use clipping at $10^{-6}$; boundary sensitivity is in Supplementary Table S13.','figure4_sample_size':'Logistic recalibration stability. Lines show medians; shaded regions show empirical 2.5th--97.5th percentiles from 100 local samples. The independent MIMIC test set is fixed. The slope panels show all sample sizes with full intervals and a separate view for n at least 200. Dashed lines denote reference slope 1 and CITL 0.'}
 caps={**{k:v for k,v in caps.items() if k!='figure5_case_mix'},'figure5_case_mix':caps['figure5_case_mix']}
 for name,cap in caps.items(): main+=f'\\begin{{figure}}[p]\\centering\\includegraphics[width=\\textwidth,height=.87\\textheight,keepaspectratio]{{../figures/{name}.pdf}}\\caption{{{cap}}}\\end{{figure}}\n'
 main+='\\end{document}\n'; (O/'main.tex').write_text(main)
 (R/'results/prose_values.json').write_text(json.dumps(nums,indent=2)); (R/'results/manuscript_paragraphs.json').write_text(json.dumps(paragraphs,indent=2))
 reported={**s,**{k:nums[k] for k in ['internal_auroc','external_auroc','external_slope','local_slope','external_brier','local_brier']}}; (R/'results/manuscript_numbers.json').write_text(json.dumps(reported,indent=2))
 supp=r'''\documentclass[10pt]{article}
\usepackage[margin=1.6cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{longtable,booktabs,graphicx,hyperref,pdflscape,caption,array}
\begin{document}
\title{Supplementary information}
\author{Ge Gao}
\date{}
\maketitle
This supplement accompanies the patient-level analysis. Unless stated otherwise, performance intervals are 95\% percentile intervals from 1,000 patient bootstrap resamples, conditional on the fitted model. Repeated-adaptation sample sizes count patients, not records. Intervals are empirical 2.5th--97.5th percentiles across 100 local samples evaluated on a fixed independent test; they exclude uncertainty from resampling the test set and are not confidence intervals for a population parameter. Valid repetition counts and failed fits are reported in Table S9. No equivalence margin was prespecified for Brier comparisons.
\section*{Table S1. TRIPOD+AI reporting map}
The map uses the official 27-item, 52-subitem numbering (Collins et al., BMJ 2024;385:e078378; doi:10.1136/bmj-2023-078378). Short topic labels below are navigation aids; the full official wording is available at \url{https://www.tripod-statement.org/wp-content/uploads/2024/04/TRIPODAI-Supplement.pdf}. Limitations and unmet archive requirements are identified explicitly.
'''
 tripod=pd.read_csv(T/'tripod_map.csv'); assert len(tripod)==52; tripod.to_csv(R/'tables/S1_reporting_map.csv',index=False); supp+=table(tripod,'TRIPOD+AI item mapping.','S1_reporting_map',[.07,.16,.71])
 supp+='\\clearpage\\section*{Table S2. Differential predictor missingness}\n'
 miss=pd.read_csv(R/'results/missingness.csv'); miss.feature=miss.feature.map(LABELS); 
 for col in miss.columns[1:]: miss[col]=miss[col].map(lambda x:f'{x:.1f}')
 miss.columns=['Predictor','INSPIRE missing (%)','MIMIC missing (%)','MIMIC minus INSPIRE (percentage points)']; supp+=table(miss,'Missing values in the final cohorts.','S2_missingness')
 supp+='\\clearpage\\section*{Table S3. Development and hyperparameter search}\nFive-fold cross-validation used training patients only. Selection minimised mean log loss. The validation partition fitted source calibration, and the test partition evaluated frozen predictions. No extra early-stopping split was used. All configurations used row and column subsampling 0.8 and histogram tree construction.\n'
 split=[]
 for name,d in [('INSPIRE',ins),('MIMIC',mim)]:
  for part,g in sorted(d.groupby('partition'),key=lambda item: ['train','validation','adaptation','adaptation_pool','test'].index(item[0])): split.append({'Cohort':name,'Partition':part.title(),'Patients':len(g),'AKI events':int(g.aki.sum())})
 pd.DataFrame(split).to_csv(R/'tables/partition_events.csv',index=False); supp+=table(pd.DataFrame(split),'Patient partitions and outcome events.','S3_partitions')
 cv=pd.read_csv(R/'results/cv.csv'); grid=cv.groupby('hp').first()[['n_estimators','max_depth','learning_rate','min_child_weight','reg_lambda','reg_alpha']].reset_index(); grid.columns=['Configuration','Trees','Depth','Learning rate','Child weight','L2','L1']; supp+=table(grid,'Candidate configurations (zero-based identifiers).','S3_grid',[.15]+[.13]*6)
 c=cv[['hp','fold','log_loss','auroc','brier']].copy(); c.columns=['Configuration','Fold','Log loss','AUROC','Brier']; supp+=table(c,'All training cross-validation results.','S3_cv',[.18,.10,.22,.22,.22])
 supp+='\\clearpage\\section*{Table S4. Sex-specific outcomes and performance}\nCriterion components are mutually exclusive. Stages use creatinine only and do not constitute full KDIGO staging. No formal between-sex hypothesis test or causal fairness inference was performed.\n'
 ph=pd.read_csv(R/'tables/S4_outcome_components.csv'); ph.sex=ph.sex.str.title(); d=ph[['cohort','sex','n','baseline_creatinine_median','absolute_only','relative_only','both','aki']].copy(); d.columns=['Cohort','Sex','Patients','Baseline median (mg/dL)','Absolute only','Relative criterion alone','Both','AKI']; supp+=table(d,'Sex-specific baseline and AKI components.','S4_components',[.11,.09,.10,.14,.13,.13,.10,.10])
 d=ph[['cohort','sex','n','stage1','stage2','stage3']].copy(); d.columns=['Cohort','Sex','Patients','Stage 1','Stage 2','Stage 3']; supp+=table(d,'Creatinine stage distribution.','S4_stages',[.15,.13,.16,.16,.16,.16]); supp+=performance(sex,'Sex-specific test performance','S4_sex')
 prev=sex[['analysis','n','events','prevalence','prevalence_lo','prevalence_hi']].copy(); prev['analysis']=prev.analysis.map(AN); prev.columns=['Analysis','Patients','Events','AKI proportion','Lower CI','Upper CI']; supp+=table(prev,'Sex-specific prevalence and uncertainty.','S4_prevalence')
 supp+='\\clearpage\\section*{Table S5. Model explanation}\nMean absolute TreeSHAP contributions are in raw XGBoost margin units. They do not explain a causal mechanism or the subsequent calibration transformation. Procedure indicators were summed within each patient before taking absolute values.\n'
 sh=pd.read_csv(R/'tables/S5_SHAP.csv'); sh.feature=sh.feature.map(LABELS); sh.cohort=sh.cohort.replace({'INSPIRE_test':'INSPIRE test','MIMIC_test':'MIMIC test'}); sh.columns=['Cohort','Predictor','Mean absolute SHAP']; supp+=table(sh,'Frozen source model contributions.','S5_SHAP')
 supp+='\\clearpage\\section*{Table S6. Predictor and procedure definitions}\n'
 feature_rows=[]
 for f,label in LABELS.items():
  if f.startswith('preop_') or f=='baseline_creat': rule='Latest positive numeric result before anaesthesia in INSPIRE or before procedure-date midnight in MIMIC. Missing non-creatinine predictors retained.'
  elif f=='age': rule='INSPIRE age recorded as centred five-year labels (20, 25, ..., 90; label 50 denotes 47.5--52.4); MIMIC continuous anchor age plus procedure-year minus anchor year. Older age remains de-identified.'
  elif f=='sex_female': rule='Recorded female sex indicator; other recorded binary category is the reference.'
  elif f=='emergency': rule='INSPIRE emergency-operation indicator; MIMIC EW EMER. or DIRECT EMER. admission type.'
  else: rule='Indexed procedure body-system category, eight binary indicators; same mapping in both cohorts.'
  feature_rows.append({'Predictor':label,'Definition':rule})
 supp+=table(pd.DataFrame(feature_rows),'Clinical inputs.','S6_features',[.28,.66])
 cats=[('02','Cardiac'),('03, 04, 05, 06','Vascular'),('0B','Thoracic'),('00','Neurosurgical'),('0D, 0F, 0W','Abdominal'),('0T, 0U, 0V','Genitourinary'),('0P, 0Q, 0R, 0S, 0N','Orthopaedic'),('Remaining eligible codes','Other')]
 cat=pd.DataFrame(cats,columns=['First two ICD-10-PCS characters','Model category']); cat.to_csv(R/'tables/S6_procedure_mapping.csv',index=False); supp+=table(cat,'Procedure body-system mapping, used identically in both databases.','S6_mapping',[.45,.49])
 supp+='Eligible root-operation third characters are 1, 3, 4, 5, 6, 7, 8, B, C, D, F, G, K, L, M, N, P, Q, R, S, T, U, V, W and X in section 0. Insertion (H), including airway and vascular access procedures, is excluded before indexing in both cohorts. This is a broad procedure proxy rather than a validated operative taxonomy. In particular, body-system categories do not identify individual surgical techniques.\n'
 supp+='\\clearpage\\section*{Table S7. Sensitivity analyses}\nRelative-criterion endpoint and stage 2-or-higher analyses reuse primary predictions with different outcome labels. They are not separately developed models. The same-admission subset requires availability, but keeps the patient-level selected baseline. Date-aligned fits use the original partitions and source-selected configuration. Whole-cohort sensitivities are labelled separately from fixed-test evaluations.\n'; supp+=performance(sens,'Sensitivity performance','S7_sensitivity')
 w=pd.DataFrame([['Original INSPIRE cohort',window['primary_n'],window['primary_events']],['Date-aligned follow-up available',window['date_aligned_n_same_records'],window['date_aligned_events']],['Original label in paired records',window['date_aligned_n_same_records'],window['primary_events_in_paired_records']]],columns=['Population / endpoint','Patients','AKI events']); supp+=table(w,'Window-alignment counts.','S7_windows')
 supp+=render('Date alignment removed <<aligned_lost>> patients without follow-up. In retained records, <<positive_to_negative>> labels changed from positive to negative and <<negative_to_positive>> from negative to positive.\n')
 supp+='\\clearpage\\section*{Table S8. Temporal harmonisation}\nD denotes midnight starting the MIMIC procedure date. Conservative boundaries avoid using potentially postoperative predictors, but do not establish exact surgery--ICU ordering or equal outcome coverage.\n'
 timing=pd.DataFrame([['Index event','Recorded operation start','Recorded ICD procedure date D'],['Predictors','Operation start minus 7 days to strictly before anaesthesia','D minus 6 days to strictly before D'],['Baseline','Latest creatinine in predictor window','Latest patient-level creatinine in predictor window, any admission identifier'],['ICU linkage','Entry at/after operation end, within 24 hours','Entry on D or next day; same-day order unknown'],['Outcome start','Strictly after operation end','From the next calendar day (timestamps > D + 1 day)'],['Outcome end','Earlier of operation start plus 7 days or discharge','Midnight starting D+7 (last calendar day D+6), or discharge; maximum 144 h']],columns=['Element','INSPIRE','MIMIC-IV']); supp+=table(timing,'Time anchors used in the primary analysis.','S8_definitions',[.16,.39,.39])
 tt=times.reset_index(); d=pd.DataFrame({'Cohort':tt.cohort.str.upper(),'Laboratory':tt.feature.map(LABELS),'Observed n':tt.n_observed,'Hours before reference, median [IQR]':[f'{r.hours_median:.2f} [{r.hours_q25:.2f}, {r.hours_q75:.2f}]' for _,r in tt.iterrows()],'Hours before cutoff, median':tt.hours_before_cutoff_median}); supp+=table(d,'Reference is operation start in INSPIRE and procedure-date midnight in MIMIC; cutoff is anaesthesia start in INSPIRE.','S8_timing',[.105,.25,.10,.29,.19])
 qc=pd.read_csv(R/'tables/temporal_violations.csv'); qc.cohort=qc.cohort.str.upper(); qc.columns=['Cohort','Patients','Baseline violations','Outcome start violations','Outcome end violations','No outcome measurement']; supp+=table(qc,'Independent timing checks; all retained feature timestamps additionally satisfy their prediction cutoff.','S8_qc',[.14,.10,.17,.17,.17,.17])
 supp+='\\clearpage\\section*{Table S9. Full recalibration stability results}\nAll empirical distributions are conditional on the fixed MIMIC test set. AUROC/AUPRC rows are omitted for positive-slope logistic recalibration because ranking is unchanged; full machine-readable outputs retain them. Local coefficients refer to recalibration of the already source-calibrated probability. The three originally compared methods had 1,200 completed repeated fits with finite core metrics (zero failed fits); the exploratory category update also completed all 100 fits. All Table 2 metrics had 1,000 valid bootstrap replicates (zero failed fits). Valid repetitions are reported explicitly; coefficients do not apply to isotonic regression or local de novo refitting.\n'
 for method in ['logistic','isotonic','retraining']:
  ss=su[(su.method==method)&(~su.metric.isin(['auroc','auprc']) if method=='logistic' else True)]; d=pd.DataFrame({'Local n':ss.n_cal,'Measure':ss.metric.map(ML),'Valid repeats':ss.valid_repeats.astype(int),'Median [IQR]':[f'{r["median"]:.4f} [{r.q25:.4f}, {r.q75:.4f}]' for _,r in ss.iterrows()],'95% empirical interval':[f'{r.lo:.4f}, {r.hi:.4f}' for _,r in ss.iterrows()]}); supp+=table(d,{'logistic':'Logistic recalibration','isotonic':'Isotonic regression','retraining':'Local de novo refit'}[method]+' repeated-sample distributions.','S9_'+method,[.09,.21,.12,.27,.25])
 supp+='\\clearpage\\section*{Table S10. Penalised logistic-regression baseline}\nTraining-only median imputation and scaling; fixed C=0.1. Source calibration is fitted on the independent validation partition.\n'; supp+=performance(lr,'Logistic-regression baseline','S10_logistic')
 supp+='\\clearpage\\section*{Table S11. Additional external-test subgroups}\nAll estimates use frozen source-calibrated predictions. Categories are based on indexed procedure codes. Metrics were withheld below 30 patients or below five observations in either outcome class. No formal comparison or multiple-testing claim is made.\n'; supp+=performance(extra,'External subgroups','S11_subgroups')
 edges=json.loads((R/'results/creatinine_quartile_boundaries.json').read_text())['cutpoints']; supp+=f'Full external-cohort creatinine quartile cutpoints were {edges[0]:.2f}, {edges[1]:.2f} and {edges[2]:.2f} mg/dL, with ties placed in the lower interval. An attenuated cutpoint-group AUROC may reflect case mix, restricted ranges, or unmeasured factors; its cause was not established.\n'
 supp+='\\clearpage\\section*{Table S12. Detailed participant flow and follow-up}\n'
 st=pd.read_csv(R/'tables/source_cohort_flow.csv'); st.stage=st.stage.str.replace('anesthesia','anaesthesia'); st.columns=['Cohort','Selection stage','Remaining records']; supp+=table(st,'Source selection stages.','S12_source',[.13,.64,.17])
 fl=pd.read_csv(R/'tables/detailed_cohort_flow.csv'); fl.cohort=fl.cohort.str.upper(); fl.stage=fl.stage.replace({'dated_eligible_candidates':'Dated eligible candidates','no_labs':'No available laboratories','missing_preoperative_creatinine':'No eligible preoperative creatinine','missing_postoperative_creatinine':'No eligible outcome creatinine','first_eligible_encounter_per_patient':'First eligible encounter per patient'}); fl.columns=['Cohort','Stage','Remaining','Removed at step']; supp+=table(fl,'Laboratory exclusions and patient selection.','S12_exclusions',[.12,.51,.14,.17])
 cu=pd.read_csv(R/'tables/icu_careunits_public.csv'); cu.columns=['Initial ICU care unit','Source stays']; supp+=table(cu,'Complete MIMIC source careunit aggregates. Withholding applies to detailed ICD-specific frequency tables, which are excluded from the public archive; broad careunit, cohort-flow and subgroup counts are reported without a universal small-cell suppression rule.','S12_units',[.72,.22])
 follow=[]
 for label,d in [('INSPIRE',ins),('MIMIC',mim)]:
  for name,v in [('Observed creatinine measurements',d.n_outcome_labs),('Hours from outcome start to last recorded creatinine',(d.last_outcome_time-d.outcome_start)/60),('Hours from outcome start to window end',(d.outcome_end-d.outcome_start)/60)]: follow.append({'Cohort':label,'Quantity':name,'Median [IQR]':f'{v.median():.2f} [{v.quantile(.25):.2f}, {v.quantile(.75):.2f}]'})
 selection=pd.read_csv(R/'tables/baseline_availability_selection.csv',dtype=str); supp+=table(selection,'Available characteristics before patient deduplication: encounters excluded for missing baseline versus laboratory-eligible encounters. This compares recorded covariates, not unobserved AKI outcomes.','S12_baseline_selection',[.12,.25,.31,.26])
 supp+=table(pd.DataFrame(follow),'Observed follow-up is distinct from the permitted observation window.','S12_followup',[.13,.53,.28])
 iso=pd.read_csv(R/'results/isotonic_logit_sensitivity.csv'); iso.analysis=iso.logit_epsilon.map(lambda x:'Isotonic logit epsilon '+str(x)); AN.update(dict(zip(iso.analysis,iso.analysis))); supp+='\\clearpage\\section*{Table S13. Isotonic boundary sensitivity}\nRaw probabilities are retained for discrimination and Brier score. Only logit-based calibration estimates use the stated clipping epsilon. Exact boundary probabilities make these estimates sensitive to clipping.\n'; supp+=performance(iso,'Isotonic logit-clipping sensitivity','S13_isotonic')
 AN.update({'adaptation_pool':'Frozen model, adaptation pool','fixed_test':'Frozen model, fixed test','relative_inspire_test':'Relative endpoint, INSPIRE test','relative_mimic_test':'Relative endpoint, MIMIC test','category_intercepts_primary':'Category intercepts, illustrative fit','mimic_age_centered_test':'Centred ages, fixed target test','mimic_age_centered_all':'Centred ages, whole target cohort','mimic_age_le90_test':'Age at most 90, fixed target test','mimic_age_le90_all':'Age at most 90, whole target cohort'})
 supp+='\\clearpage\\section*{Table S14. Adaptation and test sampling}\n'; supp+=performance(explanatory,'Sampling and relative-endpoint evaluations','S14_performance')
 rr=pd.read_csv(R/'results/repeated_split_sensitivity.csv'); sr=rr.groupby('split_seed').agg(slope_median=('cal_slope','median'),slope_lo=('cal_slope',lambda x:x.quantile(.025)),slope_hi=('cal_slope',lambda x:x.quantile(.975)),brier_median=('brier','median')).reset_index(); sr['Pool slope']=sr.split_seed.map(lambda k:exsum['split_'+str(k)]['pool_slope']); sr['Test slope']=sr.split_seed.map(lambda k:exsum['split_'+str(k)]['test_slope']); sr['Test/pool ratio']=sr.split_seed.map(lambda k:exsum['split_'+str(k)]['expected_large_sample_slope']); sr.columns=['Split seed','Median slope','Lower','Upper','Median Brier','Pool slope','Test slope','Test/pool ratio']; supp+=table(sr,'Five 80/20 splits; 100 stratified 300-patient logistic fits per split. Intervals are conditional empirical distributions.','S14_splits',[.07,.14,.1,.1,.14,.13,.13,.13])
 supp+='\\clearpage\\section*{Table S15. Procedure-category risk and exploratory updating}\nThe descriptive category-adjusted slope is fitted and assessed on the entire target cohort and is not an external performance estimate. Category updates below are fitted exclusively in adaptation samples: frozen logit coefficient 1, one global intercept and seven category deviations. The objective is the maximised summed Bernoulli log likelihood minus one half the sum of squared deviations (lambda 1); the global intercept is unpenalised and cardiac is reference. The penalty was specified without test tuning.\n'; supp+=render('Descriptive common logit slope <<category_adjusted_slope>>; Wald 95\\% interval <<category_adjusted_ci>>.\n'); risk=pd.read_csv(R/'tables/category_observed_predicted.csv'); risk.category=risk.category.map(dict(enumerate(['Cardiac','Vascular','Thoracic','Neurosurgical','Abdominal','Genitourinary','Orthopaedic','Other']))); risk.observed=risk.observed.map(lambda x:f'{x*100:.1f}'); risk.predicted=risk.predicted.map(lambda x:f'{x*100:.1f}'); risk.columns=['Cohort','Procedure category','Patients','Events','Observed AKI (%)','Mean predicted (%)']; supp+=table(risk,'Observed and mean frozen predicted risk by category.','S15_risks',[.12,.24,.1,.1,.19,.19]); supp+=render("The illustrative fit's CITL exceeds that in <<category_primary_percentile>>\\% of repeated fits; repeated summaries are the principal exploratory results.\n"); supp+=performance(pd.read_csv(R/'results/category_update_performance.csv'),'Illustrative category update','S15_primary')
 cr=pd.read_csv(R/'results/category_update_repeats.csv'); cs=cr[['brier','auroc','cal_slope','citl']].agg(['median',lambda x:x.quantile(.25),lambda x:x.quantile(.75),lambda x:x.quantile(.025),lambda x:x.quantile(.975)]).T.reset_index(); cs.columns=['Measure','Median','Q25','Q75','P2.5','P97.5']; cs.Measure=cs.Measure.map(ML); supp+=table(cs,'Category updating over the same 100 local samples.','S15_repeated')
 supp+='\\clearpage\\section*{Table S16. Target-age harmonisation and support}\nOfficial centred bins: 5 times floor((age+2.5)/5), bounded to 20--90. The source model and calibration are frozen; each estimate has 1,000 patient-bootstrap replicates. Calculated-age-at-most-90 rows retain original frozen predictions and patient partitions, with 1,000 patient bootstraps; they address the source upper age-support limit. MIMIC older-age de-identification prevents recovery of exact chronological age.\n'; supp+=render('Among the <<age_above90_all>> patients with calculated age above 90, <<age_anchor91>> had anchor\_age=91, the de-identified group for ages over 89 at the anchor year; <<age_offset_above90>> had anchor\_age at most 89 and exceeded 90 after the procedure-year offset. These fields do not establish exact chronological age.\n'); supp+=performance(aged,'Target-age measurement and support sensitivities','S16_centered_age')
 for num,name,cap in [(1,'Sfigure1_SHAP','Mean absolute grouped TreeSHAP contributions to the raw source model margin. These are descriptive explanations, not causal effects.'),(2,'Sfigure2_decision_curve','Exploratory decision curves in the fixed MIMIC test set. All local methods use the illustrative 300-patient sample. Shading shows pointwise 95 percent bootstrap intervals; no clinical intervention or threshold was evaluated.')]: supp+=f'\\begin{{figure}}[p]\\centering\\includegraphics[width=.95\\textwidth]{{../figures/{name}.pdf}}\\caption*{{Supplementary Figure S{num}. {cap}}}\\end{{figure}}\n'
 supp+='\\end{document}\n'; (O/'supplementary.tex').write_text(supp)
 print('Generated clean manuscript, formal supplement, linked prose values and paragraph map')
if __name__=='__main__': main()
