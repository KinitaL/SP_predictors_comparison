import csv
import os

import pandas as pd
import numpy as np
import pickle, gzip
from sklearn import svm
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, confusion_matrix, PrecisionRecallDisplay, accuracy_score, matthews_corrcoef, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.cm as cm
import math
from config import config

def svm_pipeline(C, gamma):
    return Pipeline([('scaler', StandardScaler()),
        ("svm", SVC(kernel="rbf", C=C, gamma=gamma, random_state=42))
    ])

def grid_search(C_grid, gamma_grid, X_train, Y_train, X_toeval, Y_toeval):
  best_mcc = -1
  best_par = None
  for C in C_grid:
        for gamma in gamma_grid:
            model = svm_pipeline(C, gamma)
            model = model.fit(X_train, Y_train)                 # fit on TRAIN
            pred_val = model.predict(X_toeval)
            val_mcc = matthews_corrcoef(Y_toeval, pred_val)   # evaluate on VALIDATION
            if val_mcc > best_mcc:
                best_mcc = val_mcc
                best_par = {"C": C, "gamma": gamma}
  return best_mcc, best_par

def plot_confusion_matrix(y_true, y_pred, title):
    cm_ = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm_.ravel()
    plot_cm = np.array([[TP, FP],
                        [FN, TN]])

    cell_colors = np.array([['#fde725ff', '#483677ff'],
                            ['#2d708eff', '#3cbb75ff']])

    fig, ax = plt.subplots(figsize=(5, 4))
    for r in range(2):
        for c in range(2):
            ax.add_patch(plt.Rectangle((c, 1-r), 1, 1, color=cell_colors[r, c],
                                       edgecolor=None, linewidth=0))
            text_color = 'black' if (r, c) == (0, 0) else 'white'
            ax.text(c + 0.5, 1.5 - r, plot_cm[r, c],
                    ha='center', va='center', fontsize=12,
                    fontfamily='Liberation Serif', color=text_color)

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(['True Positive', 'True Negative'], fontname='Liberation Serif')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', which='both', length=0)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(['Predicted Negative', 'Predicted Positive'],
                       rotation=90, va='center', fontname='Liberation Serif')

    ax.set_title(f'Confusion Matrix: {title}',
                 fontsize=14, fontfamily='Liberation Serif', pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{config.config['svm_dir']}/confusion_matrix_{title}.pdf", dpi=1000, format="pdf", bbox_inches="tight", pad_inches=0.2)
    plt.clf()


def main():
    os.makedirs(config.config["svm_dir"], exist_ok=True)

    C_grid = [0.1, 1, 10, 100]
    gamma_grid = ["scale", 0.01, 0.1, 1.0]

    X_train = np.load(f"{config.config['feature_selection_dir']}/x_train_all_features.npy")
    X_test = np.load(f"{config.config['feature_selection_dir']}/x_test_all_features.npy")

    Xtr = np.load(f"{config.config['feature_selection_dir']}/x_train.npy")
    Xva = np.load(f"{config.config['feature_selection_dir']}/x_validation.npy")
    Xte = np.load(f"{config.config['feature_selection_dir']}/x_test.npy")

    Y_train = np.load(f"{config.config['feature_selection_dir']}/y_train.npy")
    Y_val = np.load(f"{config.config['feature_selection_dir']}/y_validation.npy")
    Y_test = np.load(f"{config.config['feature_selection_dir']}/y_test.npy")

    # Grid search restricted to the selected features
    mcc_sel, mcc_selp = grid_search(C_grid, gamma_grid, Xtr, Y_train, Xva, Y_val)

    # Train final model on TRAIN+VAL with best params (optional) or just TRAIN; here we keep TRAIN only as per your outline
    final_model = svm_pipeline(mcc_selp["C"], mcc_selp["gamma"])
    final_model = final_model.fit(Xtr, Y_train)
    pickle.dump(final_model, gzip.open(f"{config.config['svm_dir']}/model.pkl.gz", "w"))

    # Load the model
    # model = None
    # with gzip.open(f"{config.config['svm_dir']}/model.pkl.gz", 'rb') as f:
    #     model = pickle.load(f)

    # Testing the model
    predmcc_test = final_model.predict(Xte)
    predictions_df = pd.DataFrame({'Prediction': predmcc_test})
    test_df = pd.read_csv(f"{config.config['pswm_dir']}/test.tsv", sep="\t")
    test_df_w_prediction = pd.concat([test_df, predictions_df], axis=1)
    test_df_w_prediction.to_csv(
        f"{config.config['svm_dir']}/test_df_w_prediction.tsv",
        sep='\t',
        quoting=csv.QUOTE_NONE,
        index=False,
    )

    test_mcc = matthews_corrcoef(Y_test, predmcc_test)

    plot_confusion_matrix(Y_test, predmcc_test, "Selected features")
    metrics_mcc_values = {
        'MCC': test_mcc,
        'Precision': precision_score(Y_test, predmcc_test),
        'Recall':recall_score(Y_test, predmcc_test),
        'Accuracy': accuracy_score(Y_test, predmcc_test),
        'F1 score':   f1_score(Y_test, predmcc_test)
    }
    pd.DataFrame(metrics_mcc_values.items(), columns=["Metric", "Value"]).to_csv(
        f"{config.config['svm_dir']}/test_df_metrics.tsv",
        sep='\t',
        quoting=csv.QUOTE_NONE,
    )

    # Comparison with all features case
    baseline_model = svm_pipeline(mcc_selp["C"], mcc_selp["gamma"])
    baseline_model.fit(X_train, Y_train)
    pickle.dump(baseline_model, gzip.open(f"{config.config['svm_dir']}/baseline_model.pkl.gz", 'w'))

    baseline_predtest = baseline_model.predict(X_test)
    test_mcc_all = matthews_corrcoef(Y_test, baseline_predtest)

    plot_confusion_matrix(Y_test, baseline_predtest, "All Features")
    metrics_mcc_all_values = [test_mcc_all, precision_score(Y_test, baseline_predtest),
                              recall_score(Y_test, baseline_predtest), accuracy_score(Y_test, baseline_predtest),
                              f1_score(Y_test, baseline_predtest)]
    pickle.dump(metrics_mcc_all_values, gzip.open(f"{config.config['svm_dir']}/all_metrics_mcc.pkl.gz", "w"))

if __name__ == "__main__":
    main()