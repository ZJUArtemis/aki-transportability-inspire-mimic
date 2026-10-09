from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]
rows=[]
for label,name in [('INSPIRE','inspire'),('MIMIC','mimic')]:
 d=pd.read_parquet(R/f'data/{name}_candidate_audit.parquet'); groups=[('Missing baseline',d[d.reason_excluded=='missing_preoperative_creatinine']),('Laboratory eligible',d[d.reason_excluded==''])]
 for group,g in groups:
  for feature in ['age','sex_female','emergency','surgery_cat']:
   if feature=='surgery_cat':value=f'{(g.surgery_cat==0).sum():,} ({(g.surgery_cat==0).mean()*100:.1f}%)';feature_label='Cardiac-coded'
   elif feature in ['sex_female','emergency']:value=f'{int(g[feature].sum()):,} ({g[feature].mean()*100:.1f}%)';feature_label={'sex_female':'Female','emergency':'Emergency status/proxy'}[feature]
   else:value=f'{g.age.median():.0f} [{g.age.quantile(.25):.0f}, {g.age.quantile(.75):.0f}]';feature_label='Age label/value, median [IQR]'
   rows.append({'Cohort':label,'Group (encounters)':f'{group}, n={len(g):,}','Characteristic':feature_label,'Summary':value})
pd.DataFrame(rows).to_csv(R/'tables/baseline_availability_selection.csv',index=False)
