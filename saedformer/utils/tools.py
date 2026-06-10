import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def lat_np(j, num_lat):
    return 90 - j * 180 / (num_lat - 1)


def latitude_weighting_factor(j, num_lat, normalizer):
    return num_lat * np.cos(np.pi / 180.0 * lat_np(j, num_lat)) / normalizer


def weighted_rmse(pred, target):
    if len(pred.shape) == 2:
        pred = np.expand_dims(pred, 0)
    if len(target.shape) == 2:
        target = np.expand_dims(target, 0)

    num_lat = pred.shape[1]
    num_lon = target.shape[2]
    normalizer = np.sum(np.cos(np.pi / 180.0 * lat_np(np.arange(num_lat), num_lat)))
    weight = np.expand_dims(latitude_weighting_factor(np.arange(num_lat), num_lat, normalizer), -1)

    rmse = 0.0
    for i in range(pred.shape[0]):
        rmse += np.sqrt(np.sum(weight * (pred[i] - target[i]) ** 2) / (num_lat * num_lon))
    return rmse / pred.shape[0]


def weighted_acc(pred, target):
    if len(pred.shape) == 2:
        pred = np.expand_dims(pred, 0)
    if len(target.shape) == 2:
        target = np.expand_dims(target, 0)

    num_lat = pred.shape[1]
    normalizer = np.sum(np.cos(np.pi / 180.0 * lat_np(np.arange(num_lat), num_lat)))
    weight = np.expand_dims(latitude_weighting_factor(np.arange(num_lat), num_lat, normalizer), -1)

    pred_anomaly = pred - np.mean(pred, axis=(0, 1, 2))
    target_anomaly = target - np.mean(target, axis=(0, 1, 2))
    numerator = np.sum(weight * pred_anomaly * target_anomaly, axis=(1, 2))
    denominator = np.sqrt(
        np.sum(weight * pred_anomaly ** 2, axis=(1, 2))
        * np.sum(weight * target_anomaly ** 2, axis=(1, 2))
    )
    return np.mean(numerator / (denominator + 1e-8))


class EarlyStoppingDist:
    def __init__(self, patience=7, verbose=False, delta=0.0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path, rank=0):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, rank)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose and rank == 0:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, rank)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path, rank=0):
        if rank != 0:
            return
        if self.verbose:
            print(
                f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ..."
            )
        os.makedirs(path, exist_ok=True)
        state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        torch.save(state_dict, os.path.join(path, "checkpoint.pth"))
        self.val_loss_min = val_loss


EarlyStopping_dist = EarlyStoppingDist


def _to_numpy_prediction(dataset, pred, true):
    pred_np = pred.detach().to(torch.float32).cpu().numpy()
    true_np = true.detach().to(torch.float32).cpu().numpy()
    if dataset.scale:
        if pred_np.shape[-1] != true_np.shape[-1]:
            raise ValueError(f"Shape mismatch pred={pred_np.shape}, true={true_np.shape}")
        pred_np = dataset.inverse_transform(pred_np)
        true_np = dataset.inverse_transform(true_np)
    return pred_np, true_np


def _channel_metrics(pred, true):
    channel_losses = []
    channel_accs = []
    for ch in range(true.shape[1]):
        step_losses = []
        step_accs = []
        for step in range(true.shape[2]):
            step_losses.append(weighted_rmse(pred[:, ch, step], true[:, ch, step]))
            step_accs.append(weighted_acc(pred[:, ch, step], true[:, ch, step]))
        channel_losses.append(float(np.mean(step_losses)))
        channel_accs.append(float(np.mean(step_accs)))
    return channel_losses, channel_accs


def autoregressive_rollout(model, batch_x, output_timesteps):
    input_x = batch_x
    outputs = []
    for _ in range(output_timesteps):
        step_output, _ = model(input_x)
        outputs.append(step_output)
        input_x = torch.cat([input_x[:, :, 1:, :, :], step_output], dim=2)
    return torch.cat(outputs, dim=2)


def vali(model, vali_data, vali_loader, criterion, args, device, itr):
    del criterion, itr
    total_loss = []
    total_acc = []

    model.eval()
    with torch.no_grad():
        for batch_x, batch_y in tqdm(vali_loader, total=len(vali_loader)):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)

            outputs = autoregressive_rollout(model, batch_x, args.output_timesteps)
            target = batch_y[:, :, -args.output_timesteps :, :, :]
            pred_np, true_np = _to_numpy_prediction(vali_data, outputs, target)
            channel_loss, channel_acc = _channel_metrics(pred_np, true_np)
            total_loss.append(channel_loss)
            total_acc.append(channel_acc)

    model.train()
    return float(np.mean(total_loss)), np.mean(total_loss, axis=0), np.mean(total_acc, axis=0)


def test(model, test_data, test_loader, args, device, itr):
    del itr
    total_loss = []
    total_acc = []
    total_mae = 0.0
    total_rmse = 0.0
    n_batches = 0

    model.eval()
    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, total=len(test_loader)):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)

            outputs = autoregressive_rollout(model, batch_x, args.output_timesteps)
            target = batch_y[:, :, -args.output_timesteps :, :, :]
            pred_np, true_np = _to_numpy_prediction(test_data, outputs, target)
            channel_loss, channel_acc = _channel_metrics(pred_np, true_np)

            total_loss.append(channel_loss)
            total_acc.append(channel_acc)
            total_mae += np.abs(pred_np - true_np).mean()
            total_rmse += np.sqrt(((pred_np - true_np) ** 2).mean())
            n_batches += 1

    return (
        total_rmse / n_batches,
        total_mae / n_batches,
        float(np.mean(total_loss)),
        np.mean(total_loss, axis=0),
        np.mean(total_acc, axis=0),
    )


def convert_tsf_to_dataframe(full_file_path_and_name, replace_missing_vals_with="NaN", value_column_name="series_value"):
    """Minimal TSF reader retained for older dataset utilities."""
    rows = []
    with open(full_file_path_and_name, "r", encoding="cp1252") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("@"):
                continue
            rows.append(line.split(":"))

    if not rows:
        raise ValueError("Empty TSF file or missing data section.")

    values = [row[-1].replace("?", replace_missing_vals_with).split(",") for row in rows]
    return pd.DataFrame({value_column_name: values}), None, None, None, None
