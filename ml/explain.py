"""SHAP values in the estimator's natural output space."""
import numpy as np
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier, DMatrix

class XGBNativeExplainer:
    """Exact tree-path-dependent TreeSHAP from the fitted XGBoost booster."""
    def __init__(self, model):
        self.booster=model.get_booster()
    def explain(self, matrix):
        values=self.booster.predict(DMatrix(matrix),pred_contribs=True,approx_contribs=False)
        return values[:,:-1],values[:,-1]

def make_explainer(model,background):
    if isinstance(model,LogisticRegression):
        return shap.LinearExplainer(model,background)
    if isinstance(model,XGBClassifier):
        return XGBNativeExplainer(model)
    if isinstance(model,RandomForestClassifier):
        return shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    raise ValueError("Unsupported explanation estimator")

def explain_with(explainer, matrix):
    if isinstance(explainer,XGBNativeExplainer):
        return explainer.explain(matrix)
    explanation=explainer(matrix,check_additivity=False) if isinstance(explainer,shap.TreeExplainer) else explainer(matrix)
    values=np.array(explanation.values)
    base=np.array(explanation.base_values)
    if values.ndim==3: # sklearn binary class probability, choose failure class
        values=values[:,:,1]
        base=base[:,1] if base.ndim==2 else base[1]
    return values,np.broadcast_to(base,(len(matrix),))

def explain_matrix(model,background,matrix):
    return explain_with(make_explainer(model,background),matrix)
