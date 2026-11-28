import pickle
import io
from pathlib import Path

class DummyObject:
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        self.__dict__.update(state)
    def __repr__(self):
        return f"Dummy({getattr(self, '__dict__', {})})"

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # We allow standard builtins, numpy arrays, etc.
        if module in ("numpy", "numpy.core.multiarray", "numpy._core.multiarray"):
            import numpy
            if hasattr(numpy, name):
                return getattr(numpy, name)
            import numpy.core.multiarray as ma
            if hasattr(ma, name):
                return getattr(ma, name)
        # For sklearn and xgboost classes, return a DummyObject type
        # so pickle reconstructs the exact attributes without importing the real modules!
        return type(name, (DummyObject,), {"__module__": module})

with open("models/estateiq_advanced_model.joblib", "rb") as f:
    unpickler = SafeUnpickler(f)
    model = unpickler.load()

print("Safe Unpickler Succeeded!")
print("Model attributes:", list(model.__dict__.keys()))

reg = model.regressor_
print("Regressor attributes:", list(reg.__dict__.keys()))

pipe_steps = reg.named_steps
print("Pipeline steps:", list(pipe_steps.keys()))

prep = pipe_steps["preprocessor"]
print("Preprocessor attributes:", list(prep.__dict__.keys()))

xgb_est = pipe_steps["regressor"]
print("XGBoost Estimator attributes:", list(xgb_est.__dict__.keys()))

# Check XGBoost booster
booster_data = None
for k in ["_Booster", "booster_", "_booster"]:
    if hasattr(xgb_est, k):
        print(f"Found booster attribute: {k}")
        booster_data = getattr(xgb_est, k)

# Inspect num transformer
num_trans = prep.named_transformers_["num"]
num_imp = num_trans.named_steps["imputer"]
print("Num imputer statistics:", getattr(num_imp, "statistics_", None))

# Inspect cat transformer
cat_trans = prep.named_transformers_["cat"]
cat_imp = cat_trans.named_steps["imputer"]
cat_ohe = cat_trans.named_steps["ohe"]
print("Cat imputer fill_value:", getattr(cat_imp, "fill_value", None))
print("Cat OHE categories_ count:", [len(c) for c in getattr(cat_ohe, "categories_", [])])
print("First 5 location categories:", cat_ohe.categories_[0][:5])
print("Area type categories:", cat_ohe.categories_[1])
