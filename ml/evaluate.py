"""Metrics for rare event classification; choose threshold on validation only."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    average_precision_score, roc_auc_score, confusion_matrix, balanced_accuracy_score,
    precision_recall_curve, roc_curve, brier_score_loss)

def choose_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f2 = (5*precision[:-1]*recall[:-1])/(4*precision[:-1]+recall[:-1]+1e-15)
    # Prefer the largest threshold among numerical ties (fewer alerts).
    ids = np.flatnonzero(np.isclose(f2, f2.max(), atol=1e-9, rtol=0))
    return float(thresholds[ids[-1]])

def metrics(y, score, threshold):
    p = np.asarray(score) >= threshold
    tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
    return {"accuracy":float(accuracy_score(y,p)), "precision":float(precision_score(y,p,zero_division=0)),
        "recall":float(recall_score(y,p,zero_division=0)), "f1":float(f1_score(y,p,zero_division=0)),
        "f2":float(fbeta_score(y,p,beta=2,zero_division=0)), "balanced_accuracy":float(balanced_accuracy_score(y,p)),
        "average_precision":float(average_precision_score(y,score)), "roc_auc":float(roc_auc_score(y,score)),
        "brier":float(brier_score_loss(y,score)), "threshold":float(threshold),
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"support":int(len(y)),
        "alert_rate":float(p.mean())}

def curves(y,score):
    pr,rc,_ = precision_recall_curve(y,score)
    fpr,tpr,_ = roc_curve(y,score)
    # compact enough for JSON but preserve the actual curve
    return {"pr":{"recall":rc.tolist(),"precision":pr.tolist()},"roc":{"fpr":fpr.tolist(),"tpr":tpr.tolist()}}
