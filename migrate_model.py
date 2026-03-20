"""
Re-saves the XGBoost model in the current XGBoost native format
to fix the version mismatch warning that corrupts predict_proba outputs.
"""
import joblib
import xgboost as xgb
import os

print("Loading old XGBoost model from pickle...")
old_model = joblib.load("models/xgb_model.pkl")

# Get the underlying Booster from the sklearn wrapper
booster = old_model.get_booster()

# Save in new native XGBoost format (JSON)
booster.save_model("models/xgb_booster.json")
print("Saved booster to models/xgb_booster.json")

# Also save the full sklearn wrapper in the new way via the booster
new_model = xgb.XGBClassifier()
new_model.load_model("models/xgb_booster.json")
joblib.dump(new_model, "models/xgb_model_v2.pkl")
print("Saved updated sklearn XGBClassifier to models/xgb_model_v2.pkl")
print("Done! Re-migration complete.")
