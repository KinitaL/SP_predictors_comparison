import csv
import json
import os
import random

import torch.nn as nn
from sklearn.metrics import confusion_matrix, accuracy_score, matthews_corrcoef, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch import optim

from config import config

def set_seed(seed=42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
    plt.savefig(f"{config.config['nn_dir']}/confusion_matrix_{title}.pdf", dpi=1000, format="pdf", bbox_inches="tight", pad_inches=0.2)
    plt.clf()

def grid_search(
        X,
        Y,
        hidden_sizes,
        nums_of_layers,
        act_funcs,
        num_of_epochs,
        play_with_size,
        pos_weights,
):
  best_mcc = -1
  best_params = None

  # Use StratifiedKFold for robust validation
  # n_splits=5 means we train 5 times for every parameter combo
  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

  for size in hidden_sizes:
        for num_of_layers in nums_of_layers:
            for act_func in act_funcs:
                for play in play_with_size:
                    for pos_weight_val in pos_weights:
                        for num_epoch in num_of_epochs:

                            fold_mccs = []

                            # Define loss function for this iteration
                            loss_weight = torch.tensor([pos_weight_val]).double()
                            loss_function = nn.BCEWithLogitsLoss(pos_weight=loss_weight)

                            for fold, (train_index, val_index) in enumerate(skf.split(X, Y)):
                                X_train_fold, X_val_fold = X[train_index], X[val_index]
                                Y_train_fold, Y_val_fold = Y[train_index], Y[val_index]

                                model = SPPredFFNN(
                                    np.shape(X)[1],
                                    size,
                                    1,
                                    num_of_layers,
                                    act_func,
                                    play,
                                    dropout_prob=0.3,
                                )
                                # Adam is generally more stable/faster than SGD
                                optimizer = optim.Adam(model.parameters(), lr=0.001)

                                # Training
                                model.train()
                                input_tensor = torch.from_numpy(X_train_fold).double()
                                target_tensor = torch.from_numpy(Y_train_fold).double().unsqueeze(1)

                                # Training
                                for epoch in range(num_epoch):
                                    # forward
                                    out = model(input_tensor)
                                    loss = loss_function(out, target_tensor)

                                    # backward
                                    optimizer.zero_grad()
                                    loss.backward()
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Clip gradients here too
                                    optimizer.step()

                                    if epoch % 10 == 0:
                                        print(f"Grid Search."
                                              f"Hidden Layer Size: {size},"
                                              f"Number of Layers: {num_of_layers},"
                                              f"Activation Function: {act_func},"
                                              f"Epoch Number: {num_epoch},"
                                              f"Play with size: {play},"
                                              f"Positive Weight: {pos_weight_val},"
                                              f"Epoch {epoch}, Loss: {loss.item()}")

                                # Evaluation
                                model.eval()
                                with torch.no_grad():
                                    test_input = torch.from_numpy(X_val_fold).double()
                                    target_val = torch.from_numpy(Y_val_fold).double().unsqueeze(1)
                                    output = model(test_input)

                                    if torch.isnan(output).any():
                                        fold_mccs.append(0)  # Penalize NaNs
                                        continue

                                    val_mcc = matthews_corrcoef(target_val.detach().cpu().numpy(),
                                                                output.detach().cpu().numpy())

                                    fold_mccs.append(val_mcc)

                            # Average MCC across folds
                            avg_mcc = np.mean(fold_mccs)
                            print(
                                f"Config: H={size}, L={num_of_layers}, Act={act_func}, Ep={num_epoch}, W={pos_weight_val:.2f} -> Avg MCC: {avg_mcc:.4f}")

                            if avg_mcc > best_mcc:
                                best_mcc = avg_mcc
                                best_params = {
                                    "hidden_size": size,
                                    "num_of_hidden_layers": num_of_layers,
                                    "activation_f_name": act_func,
                                    "num_of_epochs": num_epoch,
                                    "play_with_size": play,
                                    "pos_weight_val": pos_weight_val,
                                }
  return best_mcc, best_params

class SPPredFFNN(nn.Module):
    def __init__(
            self,
            input_size,
            hidden_size,
            output_size,
            num_of_hidden_layers,
            activation_f_name,
            play_with_size,
            dropout_prob=0.3
    ):
        super(SPPredFFNN, self).__init__()

        self.dropout = nn.Dropout(dropout_prob)

        layers = []
        layers.append(nn.Linear(input_size, hidden_size, bias=True))
        layers.append(self._pick_activation_func(activation_f_name))
        layers.append(self.dropout)  # Add dropout

        layers = layers + self._return_hidden_layers(num_of_hidden_layers, hidden_size, activation_f_name, play_with_size, dropout_prob)

        layers.append(nn.Linear(hidden_size, output_size, bias=True))

        self.layers = nn.Sequential(*layers)
        self.double()

    def forward(self, x):
        out = self.layers(x)

        # During training, return raw logits (linear output) for BCEWithLogitsLoss
        if self.training:
            return out

        # During inference, apply Sigmoid to get probability [0,1], then round
        return torch.round(torch.sigmoid(out))

    def _pick_activation_func(self, name):
        match name:
            case 'sigmoid':
                return nn.Sigmoid()
            case 'relu':
                return nn.ReLU()
            case 'leaky_relu':
                return nn.LeakyReLU()

    def _return_hidden_layers(
            self,
            number,
            hidden_size,
            activation_f_name,
            play_with_size,
            dropout_prob,
    ):
        layers = []
        if number >= 2 and play_with_size:
            for n in range(number):
                if n == 0:
                    layers.append(nn.Linear(hidden_size, hidden_size*2, bias=True))
                    layers.append(self._pick_activation_func(activation_f_name))
                    layers.append(nn.Dropout(dropout_prob))  # Add dropout
                elif n == 1:
                    layers.append(nn.Linear(hidden_size*2, hidden_size, bias=True))
                    layers.append(self._pick_activation_func(activation_f_name))
                    layers.append(nn.Dropout(dropout_prob))  # Add dropout
                else:
                    layers.append(nn.Linear(hidden_size, hidden_size, bias=True))
                    layers.append(self._pick_activation_func(activation_f_name))
                    layers.append(nn.Dropout(dropout_prob))  # Add dropout
        else:
            for n in range(number):
                layers.append(nn.Linear(hidden_size, hidden_size, bias=True))
                layers.append(self._pick_activation_func(activation_f_name))
                layers.append(nn.Dropout(dropout_prob))  # Add dropout
        return layers

def main():
    set_seed(42)  # Ensure reproducibility
    os.makedirs(config.config["nn_dir"], exist_ok=True)

    Xtr = np.load(f"{config.config['feature_selection_dir']}/x_train.npy")
    Xte = np.load(f"{config.config['feature_selection_dir']}/x_test.npy")

    Y_train = np.load(f"{config.config['feature_selection_dir']}/y_train.npy")
    Y_test = np.load(f"{config.config['feature_selection_dir']}/y_test.npy")

    # Scale Data
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)

    # Calculate pos_weight (Negatives / Positives)
    # This weights the positive class higher in the loss function
    num_pos = np.sum(Y_train == 1)
    num_neg = np.sum(Y_train == 0)

    if num_pos > 0:
        # Dampened weighting using sqrt to avoid over-correcting
        pos_weight_val = np.sqrt(num_neg / num_pos)
    else:
        pos_weight_val = 1.0


    # Grid Search
    hidden_size_params = [8, 16, 32, 64]
    num_of_hidden_layers = [1,2,3,4]
    activation_f_name = ["sigmoid", "relu"]
    num_of_epochs = [100, 500,]
    play_with_size = [True, False]
    pos_weights = [1.0, 1.2, pos_weight_val]
    best_mcc, best_params = grid_search(
        Xtr,
        Y_train,
        hidden_size_params,
        num_of_hidden_layers,
        activation_f_name,
        num_of_epochs,
        play_with_size,
        pos_weights,
    )
    print("Best Params:", best_params)
    json.dump(best_params, open(f"{config.config['nn_dir']}/model_params.json", 'w'))

    pos_weight = torch.tensor([best_params["pos_weight_val"]]).double()
    print(f"Training Info: {len(Xtr)} samples. Pos: {num_pos}, Neg: {num_neg}. Weight: {pos_weight_val:.2f}")
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = SPPredFFNN(
        np.shape(Xtr)[1],
        best_params["hidden_size"],
        1,
        best_params["num_of_hidden_layers"],
        best_params["activation_f_name"],
        best_params["play_with_size"],
        dropout_prob=0.3,
    )

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training
    for epoch in range(best_params["num_of_epochs"]):
        # cast input to Double to match model.double()
        input = torch.from_numpy(Xtr).double()

        # unsqueeze(1): Reshapes (6417,) to (6417, 1) to match model output
        target = torch.from_numpy(Y_train).double().unsqueeze(1)

        # forward
        out = model(input)
        loss = loss_function(out, target)

        # backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Clip gradients here too
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item()}")


    # save the model
    torch.save(model.state_dict(), f"{config.config['nn_dir']}/model.pth")
    # switch to evaluation mode
    model.eval()
    dummy_input = torch.from_numpy(Xtr[:10]).double()
    torch.onnx.export(
        model,
        dummy_input,
        f"{config.config['nn_dir']}/model.onnx",
        input_names=['Sequence'],
        output_names=['Class'],
    )

    # model.load_state_dict(torch.load(f"{config.config['nn_dir']}/model.pth", weights_only=True))
    # model.eval()

    # predicting
    test_input = torch.from_numpy(Xte).double()
    target = torch.from_numpy(Y_test).double().unsqueeze(1)
    output = model(test_input)
    # loss = loss_function(output, target)

    # metrics
    test_df = pd.read_csv(f"{config.config['pswm_dir']}/test.tsv", sep="\t")
    numpy_arr_output = output[:, 0].detach().numpy().astype(np.int64)
    predictions_df = pd.DataFrame({'Prediction': numpy_arr_output})
    test_df_w_prediction = pd.concat([test_df, predictions_df], axis=1)
    test_df_w_prediction.to_csv(
        f"{config.config['nn_dir']}/test_df_w_prediction.tsv",
        sep='\t',
        quoting=csv.QUOTE_NONE,
        index=False,
    )
    test_mcc = matthews_corrcoef(Y_test, numpy_arr_output)

    plot_confusion_matrix(Y_test, numpy_arr_output, "FFNN")
    metrics_mcc_values = {
        'MCC': test_mcc,
        'Precision': precision_score(Y_test, numpy_arr_output),
        'Recall': recall_score(Y_test, numpy_arr_output),
        'Accuracy': accuracy_score(Y_test, numpy_arr_output),
        'F1 score': f1_score(Y_test, numpy_arr_output),
    }
    print(metrics_mcc_values)
    pd.DataFrame(metrics_mcc_values.items(), columns=["Metric", "Value"]).to_csv(
        f"{config.config['nn_dir']}/test_df_metrics.tsv",
        sep='\t',
        quoting=csv.QUOTE_NONE,
    )

if __name__ == '__main__':
    main()