from pathlib import Path
import os,pandas as pd
R=Path(__file__).resolve().parents[1]
source=R/'tables/icu_careunits.csv'
if source.exists():d=pd.read_csv(source)
else:
 base=Path(os.environ['VITALDB_ROOT']);d=pd.read_csv(base/'mimic/data/physionet.org/files/mimiciv/3.1/icu/icustays.csv.gz',usecols=['first_careunit']).first_careunit.value_counts().rename_axis('careunit').reset_index(name='n')
# Broad source careunit totals are disclosed completely; ICD-specific frequencies are withheld.
public=d.copy()
public.to_csv(R/'tables/icu_careunits_public.csv',index=False)
