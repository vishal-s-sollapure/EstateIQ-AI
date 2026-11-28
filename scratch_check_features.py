import sys, types
from unittest.mock import MagicMock
for mod_name in ['scipy.interpolate._rgi', 'scipy.interpolate._rgi_cython']:
    m = types.ModuleType(mod_name)
    m.RegularGridInterpolator = MagicMock()
    m.evaluate_linear_2d = MagicMock()
    m.find_indices = MagicMock()
    sys.modules[mod_name] = m

import joblib, pandas as pd, numpy as np

model = joblib.load("models/estateiq_advanced_model.joblib")
base_pipe = model.regressor_
preprocessor = base_pipe.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()
print("Total feature names:", len(feature_names))
print("Index 102 feature:", feature_names[102])
print("Index 241 feature:", feature_names[241])
print("First 10 feature names:", feature_names[:10])
print("Last 10 feature names:", feature_names[-10:])
