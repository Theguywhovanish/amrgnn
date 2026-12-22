import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix, f1_score
import sys, os

def tune_threshold(abx, outdir):
    csv_path = f"{outdir}/prediction_results.csv"
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    
    y_true_col = [c for c in df.columns if "True AST" in c][0]
    y_prob_col = "Predicted probability"
    
    # Map 'Resistant' to 1 and 'Susceptible' to 0
    y_true = df[y_true_col].apply(lambda x: 1 if "Resistant" in str(x) else 0).values
    y_proba = df[y_prob_col].values
    
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    J = tpr - fpr
    opt_idx = np.argmax(J)
    opt_thresh = thresholds[opt_idx]
    
    y_pred_opt = (y_proba >= opt_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_opt).ravel()
    
    sens = tp / (tp + fn) if (tp+fn)>0 else 0
    spec = tn / (tn + fp) if (tn+fp)>0 else 0
    f1 = f1_score(y_true, y_pred_opt)
    
    print(f"--- {abx.upper()} (Tuned) ---")
    print(f"Optimal Threshold: {opt_thresh:.4f}")
    print(f"Sensitivity: {sens:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"F1-score:    {f1:.4f}")
    print(f"Confusion:   TP={tp}, FN={fn}, TN={tn}, FP={fp}\n")

antibiotics = ["ciprofloxacin", "ceftriaxone", "meropenem", "gentamicin"]
for abx in antibiotics:
    tune_threshold(abx, f"experiments/kpn_{abx}_200")
