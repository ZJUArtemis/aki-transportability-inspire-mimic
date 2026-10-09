"""Independent numerical reference check for calibration fitting."""
import importlib.util
from pathlib import Path
import numpy as np
import statsmodels.api as sm
from scipy.special import expit,logit
p=Path(__file__).with_name('02_analyse.py'); spec=importlib.util.spec_from_file_location('analysis',p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng=np.random.default_rng(53); z=rng.normal(-1,1,2000); y=rng.binomial(1,expit(.4+.7*z))
b=m.fitcal(y,expit(z)); ref=sm.GLM(y,sm.add_constant(z),family=sm.families.Binomial()).fit().params
np.testing.assert_allclose(b,ref,atol=1e-6)
a=m.fitcal(y,expit(z),False)[0]; refa=sm.GLM(y,np.ones((len(y),1)),offset=z,family=sm.families.Binomial()).fit().params[0]
np.testing.assert_allclose(a,refa,atol=1e-6); print('Calibration joint fit and CITL offset agree with independent statsmodels GLM')
