import argparse
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
import warnings

def main():
    # Suppress pyarrow deprecation warning
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    
    parser = argparse.ArgumentParser(description="Evaluate prediction results against ground truth.")
    parser.add_argument('--results_csv', type=str, default='experiments/results/prediction_results.csv', help='Path to prediction_results.csv')
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.results_csv)
    except FileNotFoundError:
        print(f"Error: Could not find {args.results_csv}")
        return

    # Dynamically find the columns for True and Predicted AST
    true_cols = [c for c in df.columns if c.startswith('True AST')]
    pred_cols = [c for c in df.columns if c.startswith('Predicted AST')]
    
    if not true_cols or not pred_cols:
        print("Error: Could not find True AST or Predicted AST columns in the CSV.")
        return

    true_col = true_cols[0]
    pred_col = pred_cols[0]
    
    y_true = (df[true_col] == 'Resistant').astype(int)
    y_pred = (df[pred_col] == 'Resistant').astype(int)
    
    if 'Predicted probability' not in df.columns:
        print("Error: Could not find 'Predicted probability' column.")
        return
        
    y_proba = df['Predicted probability']

    auroc = roc_auc_score(y_true, y_proba)
    f1 = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    vme = fn / (tp + fn) if (tp + fn) > 0 else 0
    me = fp / (tn + fp) if (tn + fp) > 0 else 0

    antimicrobial = true_col.replace('True AST (', '').replace(')', '')
    print(f"Metrics for {antimicrobial}:")
    print("-" * 35)
    print(f"AUROC:       {auroc:.4f}")
    print(f"F1-score:    {f1:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"VME:         {vme:.4f} ({vme*100:.2f}%)")
    print(f"ME:          {me:.4f} ({me*100:.2f}%)")
    print("-" * 35)
    print(f"Confusion Matrix: TP={tp}, FN={fn}, TN={tn}, FP={fp}")

if __name__ == "__main__":
    main()
