from pathlib import Path
import os,subprocess,sys
R=Path(__file__).resolve().parent
if not os.environ.get('VITALDB_ROOT'): raise SystemExit('Set VITALDB_ROOT to the parent of inspire/ and mimic/')
for name in ['audit','logs','data','results','models','figures','tables','manuscript']: (R/name).mkdir(exist_ok=True)
for name in ['01_rebuild.py','02_analyse.py','15_explanatory.py','17_selection_summary.py','18_centered_age.py','19_public_careunits.py','23_revision_audit.py','03_outputs.py','06_extra_audit.py','04_manuscript.py','check_calibration.py','validate_manuscript_numbers.py']:
 subprocess.run([sys.executable,str(R/'scripts'/name)],check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','MPLCONFIGDIR':str(R/'logs/mpl')})
