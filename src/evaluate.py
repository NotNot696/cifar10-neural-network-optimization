import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def evaluate_model(model, X, y_cat, name="Model"):
    y_pred_proba = model.predict(X)
    y_pred_label = np.argmax(y_pred_proba, axis=1)
    y_true = np.argmax(y_cat, axis=1)

    acc = accuracy_score(y_true, y_pred_label)
    f1 = f1_score(y_true, y_pred_label, average="macro")
    auc = roc_auc_score(y_true, y_pred_proba, multi_class="ovr", average="macro")

    print(f"{name} - Acc: {acc:4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
    return {"accuracy": acc, "f1_score": f1, "roc_auc": auc}

def evaluate_and_save(model, X_train, y_train, X_val, y_val, X_test, y_test, save_path="outputs/evaluation_results.csv"):
    results = {}
    results["Train"] = evaluate_model(model, X_train, y_train, "Train")
    results["Validation"] = evaluate_model(model, X_val, y_val, "Validation")
    results["Test"] = evaluate_model(model, X_test, y_test, "Test")

    df = pd.DataFrame(results).T
    df.to_csv(save_path)
    print("\n Final Results:")
    print(df.round(4))
    return df