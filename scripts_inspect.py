from joblib.numpy_pickle import NumpyPickler, NumpyUnpickler

class DummyObject:
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple):
            for item in state:
                if isinstance(item, dict):
                    self.__dict__.update(item)
    def __repr__(self):
        return f"Dummy({getattr(self, '__dict__', {})})"

class SafeNumpyUnpickler(NumpyUnpickler):
    def find_class(self, module, name):
        if module in ("numpy", "numpy.core.multiarray", "numpy._core.multiarray", "_codecs"):
            import numpy
            if hasattr(numpy, name):
                return getattr(numpy, name)
            import numpy.core.multiarray as ma
            if hasattr(ma, name):
                return getattr(ma, name)
        # Handle builtins
        if module == "builtins":
            import builtins
            return getattr(builtins, name)
        # For everything else, return a dummy class
        return type(name, (DummyObject,), {"__module__": module})

with open("models/estateiq_advanced_model.joblib", "rb") as f:
    unpickler = SafeNumpyUnpickler("models/estateiq_advanced_model.joblib", f, None, False)
    model = unpickler.load()

print("Safe NumpyUnpickler Succeeded!")
print("Model attributes:", list(model.__dict__.keys()))

reg = model.regressor_
print("Regressor attributes:", list(reg.__dict__.keys()))

pipe_steps = reg.named_steps
print("Pipeline steps:", list(pipe_steps.keys()))

prep = pipe_steps["preprocessor"]
print("Preprocessor attributes:", list(prep.__dict__.keys()))

xgb_est = pipe_steps["regressor"]
print("XGBoost Estimator attributes:", list(xgb_est.__dict__.keys()))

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
print("Area type categories:", list(cat_ohe.categories_[1]))

# Check booster attributes
print("XGBoost estimator keys:", dir(xgb_est))
if hasattr(xgb_est, "_Booster"):
    b = getattr(xgb_est, "_Booster")
    print("Found _Booster:", type(b), dir(b))
