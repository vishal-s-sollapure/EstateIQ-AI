import sys, types
from unittest.mock import MagicMock

# Mock cython modules that Smart App Control blocks
for mod_name in ['scipy.interpolate._rgi', 'scipy.interpolate._rgi_cython']:
    m = types.ModuleType(mod_name)
    m.RegularGridInterpolator = MagicMock()
    m.evaluate_linear_2d = MagicMock()
    m.find_indices = MagicMock()
    sys.modules[mod_name] = m

import joblib, pandas as pd, numpy as np

model = joblib.load('models/estateiq_advanced_model.joblib')
print('SUCCESS! Model loaded:', type(model))

inputs = {'total_sqft': 1420.0, 'bhk': 2, 'bath': 2.0, 'balcony': 2.0, 'location': 'Hoodi', 'area_type': 'Super built-up  Area'}
pred = model.predict(pd.DataFrame([inputs]))[0]
print(f'PREDICTION: {pred:.2f} Lakhs')
