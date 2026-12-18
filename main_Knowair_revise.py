"""KnowAir 主实验，按气象变量和月份构建源域，迁移到 12 月的 PM2.5 域。"""

import copy
import csv
import datetime
import json
import math
import os
import pickle

import arrow
import numpy as np
import torch
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter

from util import config, file_dir
from graph import Graph
from dataset_per_channel_month import few_shot_sample, get_channel_month_2d_loaders
from utils.logging import get_logger
from utils.utils import calculate_layer_updates, freeze_layers, get_flat_grad
from tools.gradient_compute import compute_gradient_air, my_sigmoid, sort_by_original_gradient
from tools.cluster_ST import clustering_2d_list, get_cluster_average
from model.DQN import DQNAgent
from model_air.MLP import MLP
from model_air.LSTM import LSTM
from model_air.GRU import GRU
from model_air.GC_LSTM import GC_LSTM
from model_air.nodesFC_GRU import nodesFC_GRU
from model_air.PM25_GNN import PM25_GNN

from visualize_kepler import save_station_coords, visualize_predictions_kepler, visualize_domain_comparison
from visualize_leaflet import visualize_predictions_leaflet

proj_dir = os.path.dirname(os.path.abspath(__file__))
dataset = 'Knowair'
writer_dir = f'Writer/BrainAI/{dataset}'
small_threshold = 0.1
big_threshold = 1 - small_threshold

writer = SummaryWriter(writer_dir)

torch.set_num_threads(1)
use_cuda = torch.cuda.is_available()
device = torch.device('cuda' if use_cuda else 'cpu')

graph = Graph()
city_num = graph.node_num
batch_size = config['train']['batch_size']
epochs = config['train']['epochs']
hist_len = config['train']['hist_len']
pred_len = config['train']['pred_len']
weight_decay = config['train']['weight_decay']
early_stop = config['train']['early_stop']
lr = config['train']['lr']
dataset_num = config['experiments']['dataset_num']
exp_model = config['experiments']['model']
exp_repeat = config['train']['exp_repeat']
save_npy = config['experiments']['save_npy']
metero_use = config['experiments']['metero_use']

STATION_COORDS_FILE = os.path.join(proj_dir, 'data', 'station_info.csv')
ACTIVE_RUN_RESULT_DIR = None


# ========================= 通用工具函数 ========================= #
def ensure_dir(path):
    if path is not None and path != "":
        os.makedirs(path, exist_ok=True)


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float16, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int8, np.int16, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, ensure_ascii=False, indent=2)


def save_pickle(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def append_csv_row(csv_path, fieldnames, row):
    ensure_dir(os.path.dirname(csv_path))
    file_exists = os.path.exists(csv_path)
    row = to_builtin(row)
    filtered_row = {field: row.get(field, '') for field in fieldnames}
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        if not file_exists:
            writer_csv.writeheader()
        writer_csv.writerow(filtered_row)


def make_result_dir(dataset_name, backbone_name, now_str):
    result_dir = os.path.join(
        "results", "BrainAI", dataset_name, backbone_name, "full_model", now_str
    )
    ensure_dir(result_dir)
    return result_dir


def compute_prediction_metrics(predict, label):
    diff = predict - label
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    mape = float(np.mean(np.abs(diff) / (np.abs(label) + 1e-8)) * 100)
    return {'mae': mae, 'rmse': rmse, 'mape': mape}


def save_prediction_artifacts(output_dir, predict, label, time_array, metadata, logger=None):
    ensure_dir(output_dir)
    np.save(os.path.join(output_dir, 'predict.npy'), predict)
    np.save(os.path.join(output_dir, 'label.npy'), label)
    np.save(os.path.join(output_dir, 'time.npy'), time_array)

    metrics = compute_prediction_metrics(predict, label)
    metadata = dict(metadata)
    metadata.update({
        'result_dir': output_dir,
        'predict_file': os.path.join(output_dir, 'predict.npy'),
        'label_file': os.path.join(output_dir, 'label.npy'),
        'time_file': os.path.join(output_dir, 'time.npy'),
        'predict_shape': list(predict.shape),
        'label_shape': list(label.shape),
        'time_shape': list(time_array.shape) if hasattr(time_array, 'shape') else [],
        'metrics': metrics,
    })
    save_json(metadata, os.path.join(output_dir, 'prediction_metadata.json'))
    save_json(metrics, os.path.join(output_dir, 'prediction_metrics.json'))

    append_csv_row(
        os.path.join(output_dir, 'prediction_summary.csv'),
        fieldnames=[
            'phase', 'domain_channel', 'domain_month', 'domain_name',
            'result_dir', 'mae', 'rmse', 'mape', 'predict_shape', 'label_shape'
        ],
        row={
            'phase': metadata.get('phase', ''),
            'domain_channel': metadata.get('domain_channel', ''),
            'domain_month': metadata.get('domain_month', ''),
            'domain_name': metadata.get('domain_name', ''),
            'result_dir': output_dir,
            'mae': metrics['mae'],
            'rmse': metrics['rmse'],
            'mape': metrics['mape'],
            'predict_shape': metadata['predict_shape'],
            'label_shape': metadata['label_shape'],
        }
    )
    if logger is not None:
        logger.info(f" Prediction artifacts saved → {output_dir} | MAE={metrics['mae']:.4f}")
    return metadata


def append_domain_prediction_index(index_dir, metadata):
    append_csv_row(
        os.path.join(index_dir, 'domain_prediction_index.csv'),
        fieldnames=[
            'phase', 'domain_channel', 'domain_month', 'domain_name',
            'result_dir', 'predict_file', 'label_file', 'time_file',
            'mae', 'rmse', 'mape', 'predict_shape', 'label_shape'
        ],
        row={
            'phase': metadata.get('phase', ''),
            'domain_channel': metadata.get('domain_channel', ''),
            'domain_month': metadata.get('domain_month', ''),
            'domain_name': metadata.get('domain_name', ''),
            'result_dir': metadata.get('result_dir', ''),
            'predict_file': metadata.get('predict_file', ''),
            'label_file': metadata.get('label_file', ''),
            'time_file': metadata.get('time_file', ''),
            'mae': metadata.get('metrics', {}).get('mae', ''),
            'rmse': metadata.get('metrics', {}).get('rmse', ''),
            'mape': metadata.get('metrics', {}).get('mape', ''),
            'predict_shape': metadata.get('predict_shape', []),
            'label_shape': metadata.get('label_shape', []),
        }
    )


def export_history_tables(exp_dir, history):
    train_loss = history.get('train_loss', []) if isinstance(history, dict) else []
    val_loss = history.get('val_loss', []) if isinstance(history, dict) else []
    activate_freq = history.get('activate_freq_history', []) if isinstance(history, dict) else []
    actions = history.get('rl_action_history', []) if isinstance(history, dict) else []

    curve_rows = []
    max_len = max(len(train_loss), len(val_loss), len(actions), len(activate_freq), 0)
    for idx in range(max_len):
        action = actions[idx] if idx < len(actions) and isinstance(actions[idx], dict) else {}
        curve_rows.append({
            'epoch': idx,
            'train_loss': train_loss[idx] if idx < len(train_loss) else '',
            'val_loss': val_loss[idx] if idx < len(val_loss) else '',
            'activate_freq': activate_freq[idx] if idx < len(activate_freq) else '',
            'action_idx': action.get('action_idx', ''),
            'freeze_scale': action.get('freeze_scale', ''),
            'freeze_count': action.get('freeze_count', ''),
            'total_layers': action.get('total_layers', ''),
        })
    if len(curve_rows) > 0:
        with open(os.path.join(exp_dir, 'training_curve.csv'), 'w', newline='', encoding='utf-8') as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(to_builtin(curve_rows))

    h_history = history.get('H_matrix_history', []) if isinstance(history, dict) else []
    save_json(h_history, os.path.join(exp_dir, 'h_matrix_history.json'))
    h_rows = []
    for epoch, h_matrix in enumerate(h_history):
        if not isinstance(h_matrix, dict):
            continue
        for layer_name, value in h_matrix.items():
            h_rows.append({'epoch': epoch, 'layer': layer_name, 'h_value': value})
    if len(h_rows) > 0:
        with open(os.path.join(exp_dir, 'h_matrix_history_long.csv'), 'w', newline='', encoding='utf-8') as f:
            writer_csv = csv.DictWriter(f, fieldnames=['epoch', 'layer', 'h_value'])
            writer_csv.writeheader()
            writer_csv.writerows(to_builtin(h_rows))

    save_json(history.get('frozen_layers_history', []), os.path.join(exp_dir, 'frozen_layers_history.json'))
    save_json(actions, os.path.join(exp_dir, 'freeze_action_history.json'))


def init_history_dict():
    return {
        'train_loss': [],
        'val_loss': [],
        'test_mae': 0.0,
        'layer_update_norms': {},
        'layer_relative_changes': {},
        'H_matrix_history': [],
        'frozen_layers_history': [],
        'rl_action_history': [],
        'activate_freq_history': [],
        'visualization_saved': False,
        'domain_info': {},
    }


def record_layer_changes(history, model, prev_params, updates):
    if history is None:
        return
    history.setdefault('layer_update_norms', {})
    history.setdefault('layer_relative_changes', {})
    param_dict = dict(model.named_parameters())
    for name, update_val in updates.items():
        history['layer_update_norms'].setdefault(name, []).append(float(update_val))
        if name in prev_params and name in param_dict:
            old_param = prev_params[name].detach()
            new_param = param_dict[name].detach()
            delta = new_param - old_param
            rel_change = torch.norm(delta).item() / (torch.norm(old_param).item() + 1e-12)
            history['layer_relative_changes'].setdefault(name, []).append(float(rel_change))


def record_rl_state(history, epoch, H_matrix=None, layers_to_freeze=None,
                    action_idx=None, scale=None, freeze_count=None,
                    total_layers=None, activate_freq=None):
    if history is None:
        return
    history.setdefault('H_matrix_history', [])
    history.setdefault('frozen_layers_history', [])
    history.setdefault('rl_action_history', [])
    history.setdefault('activate_freq_history', [])
    if H_matrix is not None:
        history['H_matrix_history'].append({str(k): float(v) for k, v in H_matrix.items()})
    if layers_to_freeze is not None:
        history['frozen_layers_history'].append([str(x) for x in layers_to_freeze])
    history['rl_action_history'].append({
        'epoch': int(epoch) if epoch is not None else None,
        'action_idx': int(action_idx) if action_idx is not None else None,
        'freeze_scale': float(scale) if scale is not None else None,
        'freeze_count': int(freeze_count) if freeze_count is not None else None,
        'total_layers': int(total_layers) if total_layers is not None else None,
    })
    if activate_freq is not None:
        history['activate_freq_history'].append(float(activate_freq))


def save_experiment_results(result_dir, experiment_idx, dataset_name, backbone_name,
                            target_subject, model_name, test_mae, history, logger=None):
    target_subject_i = target_subject[0]
    target_subject_j = target_subject[1]
    exp_dir = os.path.join(result_dir, f"exp_{experiment_idx}")
    ensure_dir(exp_dir)
    save_json(history, os.path.join(exp_dir, "history.json"))
    save_pickle(history, os.path.join(exp_dir, "history.pkl"))
    export_history_tables(exp_dir, history)
    train_loss = history.get('train_loss', []) if isinstance(history, dict) else []
    val_loss = history.get('val_loss', []) if isinstance(history, dict) else []
    exp_summary = {
        'experiment_idx': int(experiment_idx),
        'dataset': str(dataset_name),
        'backbone': str(backbone_name),
        'model_name': str(model_name),
        'target_subject_i': int(target_subject_i),
        'target_subject_j': int(target_subject_j),
        'test_rmse': float(history.get('rmse', 0.0)),
        'test_mae': float(test_mae),
        'test_mape': float(history.get('mape', 0.0)),
        'final_train_loss': float(train_loss[-1]) if len(train_loss) > 0 else 0.0,
        'final_val_loss': float(val_loss[-1]) if len(val_loss) > 0 else 0.0,
        'num_h_matrix_steps': int(len(history.get('H_matrix_history', []))),
        'num_freeze_actions': int(len(history.get('rl_action_history', []))),
        'visualization_saved': bool(history.get('visualization_saved', False)),
    }
    save_json(exp_summary, os.path.join(exp_dir, "experiment_summary.json"))
    append_csv_row(
        os.path.join(result_dir, "summary.csv"),
        fieldnames=[
            'experiment_idx', 'dataset', 'backbone',
            'model_name', 'target_subject_i', 'target_subject_j',
            'test_rmse', 'test_mae', 'test_mape', 'final_train_loss', 'final_val_loss',
            'num_h_matrix_steps', 'num_freeze_actions', 'visualization_saved'
        ],
        row=exp_summary
    )
    if logger is not None:
        logger.info(f"Saved experiment {experiment_idx} results to: {exp_dir}")
    return exp_summary


def save_loop_history(result_dir, experiment_idx, phase, domain, history, metrics,
                      circle_index=None, logger=None):
    domain_i, domain_j = domain
    circle_part = f"circle_{circle_index}" if circle_index is not None else "no_circle"
    history_dir = os.path.join(
        result_dir, 'learning_loop_histories', f'exp_{experiment_idx}',
        str(phase), circle_part, f'domain_{domain_i}_{domain_j}'
    )
    ensure_dir(history_dir)
    save_json(history, os.path.join(history_dir, 'history.json'))
    save_pickle(history, os.path.join(history_dir, 'history.pkl'))
    export_history_tables(history_dir, history)

    summary = {
        'experiment_idx': int(experiment_idx),
        'phase': str(phase),
        'circle_index': int(circle_index) if circle_index is not None else '',
        'domain_channel': int(domain_i),
        'domain_month': int(domain_j),
        'domain_name': f'meteo{domain_i}_month{domain_j}',
        'history_dir': history_dir,
        'rmse': float(metrics.get('rmse', 0.0)),
        'mae': float(metrics.get('mae', 0.0)),
        'mape': float(metrics.get('mape', 0.0)),
        'num_train_loss_steps': int(len(history.get('train_loss', []))),
        'num_h_matrix_steps': int(len(history.get('H_matrix_history', []))),
        'num_freeze_actions': int(len(history.get('rl_action_history', []))),
    }
    save_json(summary, os.path.join(history_dir, 'history_summary.json'))
    append_csv_row(
        os.path.join(result_dir, 'learning_loop_history_index.csv'),
        fieldnames=[
            'experiment_idx', 'phase', 'circle_index',
            'domain_channel', 'domain_month', 'domain_name', 'history_dir',
            'rmse', 'mae', 'mape', 'num_train_loss_steps',
            'num_h_matrix_steps', 'num_freeze_actions'
        ],
        row=summary
    )
    if logger is not None:
        logger.info(f"Saved learning-loop history → {history_dir}")
    return summary


def save_overall_summary(result_dir, dataset_name, backbone_name, all_test_acc, logger=None):
    all_test_acc = [float(x) for x in all_test_acc]
    overall_summary = {
        'dataset': str(dataset_name),
        'backbone': str(backbone_name),
        'num_experiments': int(len(all_test_acc)),
        'all_test_acc': all_test_acc,
        'mean_acc': float(np.mean(all_test_acc)) if len(all_test_acc) > 0 else 0.0,
        'std_acc': float(np.std(all_test_acc)) if len(all_test_acc) > 0 else 0.0,
        'min_acc': float(np.min(all_test_acc)) if len(all_test_acc) > 0 else 0.0,
        'max_acc': float(np.max(all_test_acc)) if len(all_test_acc) > 0 else 0.0,
    }
    save_json(overall_summary, os.path.join(result_dir, "overall_summary.json"))
    if logger is not None:
        logger.info(f"Saved overall summary to: {os.path.join(result_dir, 'overall_summary.json')}")
    return overall_summary


now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
log_dir = f'logs/BrainAI/{dataset}/{exp_model}/full_model'
logger = get_logger(log_dir, __name__, f'{now}.log')
logger.info(f'{dataset} | {exp_model} | hist_len={hist_len}, pred_len={pred_len}, repeats={exp_repeat}')
logger.info(f'气象变量 ({len(metero_use)}) {metero_use}')
results_dir = os.path.join(file_dir['results_dir'], now)
VISUALIZATION_OUTPUT_DIR = os.path.join(proj_dir, 'visualization_results', 'full_model', now)

# ======================== 数据加载 ======================== #
logger.info("按变量和月份划分 Domain 并构建 DataLoader...")
(train_loaders, val_loaders, test_loaders, cur_means, cur_stds,
 pm25_mean, pm25_std, wind_mean, wind_std, domain_names, in_dim_per_domain
 ) = get_channel_month_2d_loaders(
    graph, hist_len, pred_len, dataset_num, batch_size, logger=logger
)
channel_num = len(train_loaders)

# The last channel is PM2.5. Use its last observed value for future covariates.
for split in (train_loaders, val_loaders, test_loaders):
    for loader in split[-1]:
        if loader is not None:
            features = loader.dataset.tensors[1]
            features[:, hist_len:, :, :1] = features[:, hist_len - 1:hist_len, :, :1]

if not os.path.exists(STATION_COORDS_FILE):
    logger.info("首次运行，正在提取并保存站点坐标...")
    save_station_coords(graph, STATION_COORDS_FILE)
    logger.info(f"✅ 站点坐标已保存到: {STATION_COORDS_FILE}")
else:
    logger.info(f"✅ 站点坐标文件已存在: {STATION_COORDS_FILE}")

sample_pm25, sample_feat, _ = next(iter(train_loaders[0][0]))
in_dim = 6
logger.info(f"in_dim={in_dim} (feat_dim={sample_feat.shape[-1]}, "
            f"pm25_dim={sample_pm25.shape[-1]})")

criterion = nn.MSELoss()


# ======================== 指标 ======================== #
def get_metric(predict_epoch, label_epoch):
    haze_threshold = 75
    predict_haze = predict_epoch >= haze_threshold
    predict_clear = predict_epoch < haze_threshold
    label_haze = label_epoch >= haze_threshold
    label_clear = label_epoch < haze_threshold
    hit = np.sum(np.logical_and(predict_haze, label_haze))
    miss = np.sum(np.logical_and(label_haze, predict_clear))
    falsealarm = np.sum(np.logical_and(predict_haze, label_clear))
    csi = hit / (hit + falsealarm + miss) if (hit + falsealarm + miss) else 0
    pod = hit / (hit + miss) if (hit + miss) else 0
    far = falsealarm / (hit + falsealarm) if (hit + falsealarm) else 0

    predict = predict_epoch[:, :, :, 0].transpose((0, 2, 1)).reshape(-1, predict_epoch.shape[1])
    label = label_epoch[:, :, :, 0].transpose((0, 2, 1)).reshape(-1, label_epoch.shape[1])
    mae = np.mean(np.mean(np.abs(predict - label), axis=1))
    mape = np.mean(np.mean(np.abs((predict - label) / (label + 1e-8)), axis=1)) * 100
    rmse = np.mean(np.sqrt(np.mean(np.square(predict - label), axis=1)))
    return rmse, mae, mape, csi, pod, far


# ======================== 模型工厂 ======================== #
def get_model():
    if exp_model == 'MLP':
        return MLP(hist_len, pred_len, in_dim)
    elif exp_model == 'LSTM':
        return LSTM(hist_len, pred_len, in_dim, city_num, batch_size, device)
    elif exp_model == 'GRU':
        return GRU(hist_len, pred_len, in_dim, city_num, batch_size, device)
    elif exp_model == 'nodesFC_GRU':
        return nodesFC_GRU(hist_len, pred_len, in_dim, city_num, batch_size, device)
    elif exp_model == 'GC_LSTM':
        return GC_LSTM(hist_len, pred_len, in_dim, city_num, batch_size, device, graph.edge_index)
    elif exp_model == 'PM25_GNN':
        return PM25_GNN(hist_len, pred_len, in_dim, city_num, batch_size, device,
                        graph.edge_index, graph.edge_attr, wind_mean, wind_std)
    else:
        raise Exception('Wrong model name!')


# ======================== 单域 train / val / test ======================== #
def test_model(test_loader, model):
    best_p, best_l, best_t = test_one_city(test_loader, model)
    rmse, mae, mape, csi, pod, far = get_metric(best_p, best_l)
    return rmse, mae, mape, csi, pod, far


def train_one_epoch(loader, model, optimizer):
    model.train()
    total = 0
    for pm25, feature, _ in loader:
        optimizer.zero_grad()
        pm25 = pm25.to(device)
        feature = feature.to(device)
        pred, _ = model(pm25[:, :hist_len], feature)
        loss = criterion(pred, pm25[:, hist_len:])
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def val_one_city(loader, model):
    model.eval()
    total = 0
    with torch.no_grad():
        for pm25, feature, _ in loader:
            pm25 = pm25.to(device)
            feature = feature.to(device)
            pred, _ = model(pm25[:, :hist_len], feature)
            total += criterion(pred, pm25[:, hist_len:]).item()
    return total / len(loader)


def test_one_city(loader, model):
    model.eval()
    preds, labels, times = [], [], []
    with torch.no_grad():
        for pm25, feature, t in loader:
            pm25 = pm25.to(device)
            feature = feature.to(device)
            hist = pm25[:, :hist_len]
            pred, _ = model(hist, feature)
            pred_val = np.concatenate(
                [hist.cpu().numpy(), pred.cpu().numpy()], axis=1
            ) * pm25_std + pm25_mean
            label_val = pm25.cpu().numpy() * pm25_std + pm25_mean
            preds.append(pred_val)
            labels.append(label_val)
            times.append(t.numpy())
    p = np.concatenate(preds)
    p[p < 0] = 0
    return p, np.concatenate(labels), np.concatenate(times)


def compute_state_gradient(model, train_loader, optimizer):
    """用首个批次计算所有参数的梯度，供 DQN 编码当前状态。"""
    model.eval()
    for param in model.parameters():
        param.requires_grad = True
    pm25, feature, _ = next(iter(train_loader))
    optimizer.zero_grad()
    pm25 = pm25.to(device)
    feature = feature.to(device)
    pred, _ = model(pm25[:, :hist_len], feature)
    loss = criterion(pred, pm25[:, hist_len:])
    loss.backward()
    return get_flat_grad(model).detach()


def train_model_RL(model, train_loader, val_loader, test_loader, model_name,
                   logger, cur_mean, cur_std, dqn_agent, action_scale_map,
                   H_matrix, rl_optimizer, batch_size, i, j,
                   write=False, common=True, n_epochs=50,
                   new_domain=False, acc=0, experiment_idx=None):
    """按 DQN 的冻结比例和 H 矩阵的排序选择可更新参数。"""
    model = model.to(device)
    history = init_history_dict()
    history['domain_info'] = {
        'channel': int(i),
        'month': int(j),
        'is_new_domain': bool(new_domain),
        'metero_name': str(metero_use[i]) if i < len(metero_use) else f'meteo_{i}'
    }
    rho_scale = 0.0001
    rho = rho_scale * acc
    logger.info(f'rho value: {rho}')

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val = float('inf')
    cnt = 0
    best_p, best_l, best_t = None, None, None
    current_state_vec = None
    activate_freq = 0.5
    total_loss = 0

    for epoch in range(n_epochs):
        if common and write:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    writer.add_scalar(f'grad_norm/{name}', grad_norm, epoch)
        prev_params = {name: param.data.clone() for name, param in model.named_parameters()}

        # 初始梯度由当前域的训练数据提供，后续使用上一步的状态。
        if current_state_vec is None:
            grad_flat = compute_state_gradient(model, train_loader, optimizer)
            current_state_vec = (grad_flat, cur_mean, cur_std)
        state_batch = tuple(value.unsqueeze(0) for value in current_state_vec)
        action_idx = dqn_agent.select_action(state_batch, new_domain)
        scale = action_scale_map[action_idx]

        # 源域根据上一轮的激活频率调整冻结比例。
        if not new_domain:
            logger.info(f'activate freq:{activate_freq}')
            if activate_freq > big_threshold:
                logger.info('高激活频率，LTP')
                scale /= 0.9
            elif activate_freq < small_threshold:
                logger.info('低激活频率，LTD')
                scale *= 0.9

        logger.info(f'freeze scale:{scale}')
        sorted_layers = sorted(H_matrix.items(), key=lambda item: item[1])
        total_layers = len(sorted_layers)
        freeze_count = int(total_layers * scale)
        layers_to_freeze = [name for name, _ in sorted_layers[:freeze_count]]

        model.train()
        freeze_layers(model, layers_to_freeze)

        # ----------------------------------------------------------
        #  训练一个 epoch
        # ----------------------------------------------------------
        total_freq = 0
        batch_num = 0
        for pm25, feature, _ in train_loader:
            optimizer.zero_grad()
            pm25 = pm25.to(device)
            feature = feature.to(device)
            batch_num += 1
            pred, activate_freq = model(pm25[:, :hist_len], feature)
            total_freq += activate_freq

            label = pm25[:, hist_len:]
            target = (1 - rho) * label + rho * pred

            loss = criterion(pred, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        total_loss /= len(train_loader)
        activate_freq = total_freq / batch_num

        # 更新未冻结层的 H 值，保存选择记录并训练 DQN。
        updates = calculate_layer_updates(model, prev_params)
        record_layer_changes(history, model, prev_params, updates)
        for name, update_val in updates.items():
            if name not in layers_to_freeze:
                H_matrix[name] = 0.9 * H_matrix[name] + 0.1 * update_val

        record_rl_state(
            history=history, epoch=epoch, H_matrix=H_matrix,
            layers_to_freeze=layers_to_freeze, action_idx=action_idx,
            scale=scale, freeze_count=len(layers_to_freeze),
            total_layers=len(H_matrix) if H_matrix else 0,
            activate_freq=activate_freq
        )

        if new_domain:
            next_state_vec = copy.deepcopy(current_state_vec)
        else:
            grad_flat = compute_state_gradient(model, train_loader, optimizer)
            next_state_vec = (grad_flat, cur_mean, cur_std)

        reward = 1 / total_loss
        dqn_agent.memory.append((current_state_vec, action_idx, reward, next_state_vec))
        dqn_agent.train_step(batch_size=batch_size, optimizer=rl_optimizer)
        current_state_vec = copy.deepcopy(next_state_vec)

        # ----------------------------------------------------------
        #  验证 & Early Stopping
        # ----------------------------------------------------------
        va = val_one_city(val_loader, model)
        history['train_loss'].append(total_loss)
        history['val_loss'].append(va)
        if va < best_val:
            best_val = va
            cnt = 0
            best_p, best_l, best_t = test_one_city(test_loader, model)
        else:
            cnt += 1
        logger.info(f" metero {i:3d}, month {j}"
                    f"Ep {epoch+1:3d}/{n_epochs} "
                    f"val={va:.4f} "
                    f"best_val={best_val:.4f} "
                    f"patience={cnt}/{early_stop}")
        if cnt >= early_stop:
            logger.info(f" metero {i:3d}, month {j}"
                        f"→ Early stop at epoch {epoch+1}")
            break

    rmse, mae, mape, csi, pod, far = get_metric(best_p, best_l)
    history['rmse'] = rmse
    history['mae'] = mae
    history['mape'] = mape
    history['csi'] = csi
    history['pod'] = pod
    history['far'] = far
    logger.info(f"\n >>> metero {i:3d}, month {j}"
                f"RMSE={rmse:.4f} MAE={mae:.4f} MAPE={mape:.4f} "
                f"CSI={csi:.4f} POD={pod:.4f} FAR={far:.4f}")

    if save_npy:
        d = os.path.join(
            results_dir,
            f'{exp_model}_full_model_dataset{dataset_num}_metero{i}_month{j}_{now}'
        )
        if new_domain:
            d = os.path.join(d, f'exp_{experiment_idx}')
        metadata = save_prediction_artifacts(
            output_dir=d,
            predict=best_p,
            label=best_l,
            time_array=best_t,
            metadata={
                'phase': 'new_domain' if new_domain else 'continual_training',
                'dataset': dataset,
                'model': exp_model,
                'dataset_num': int(dataset_num),
                'domain_channel': int(i),
                'domain_month': int(j),
                'domain_name': f'meteo{i}_month{j}',
                'metero_name': str(metero_use[i]) if i < len(metero_use) else f'meteo_{i}',
                'is_new_domain': bool(new_domain),
                'hist_len': int(hist_len),
                'pred_len': int(pred_len),
                'pm25_mean': float(pm25_mean),
                'pm25_std': float(pm25_std),
                'created_at': now,
            },
            logger=logger
        )
        append_domain_prediction_index(results_dir, metadata)
        if ACTIVE_RUN_RESULT_DIR is not None:
            append_domain_prediction_index(ACTIVE_RUN_RESULT_DIR, metadata)
        logger.info(f" Saved → {d}")

        vis_dir = os.path.join(d, 'kepler_vis')
        os.makedirs(vis_dir, exist_ok=True)
        norm_params = {
            'pm25_mean': float(pm25_mean),
            'pm25_std': float(pm25_std),
            'hist_len': int(hist_len),
            'pred_len': int(pred_len),
            'domain_channel': int(i),
            'domain_month': int(j),
            'domain_name': f'meteo{i}_month{j}',
        }
        save_json(norm_params, os.path.join(vis_dir, 'norm_params.json'))
        logger.info(f" 可视化参数已保存 → {vis_dir}")

    return rmse, mae, mape, csi, pod, far, model, history


def train_one_city(loader, model, optimizer, epochs):
    model.train()
    losses = []
    for epoch in range(epochs):
        loss = train_one_epoch(loader, model, optimizer)
        losses.append(float(loss))
        logger.info(f'Epoch: {epoch}, Loss: {loss}')
    return losses


# ====================================================================== #
#                           主流程                                         #
# ====================================================================== #
def main():
    new_i = channel_num - 1
    new_j = 11
    few_shot_scale = 0.3
    logger.info(f'few shot scale:{few_shot_scale}')
    logger.info(f'new domain index: {new_i}')
    exp_time = arrow.now().format('YYYYMMDDHHmmss')

    logger.info(f"\n{'='*60}")
    logger.info(f" Model: {exp_model} | city_num: {city_num} | in_dim: {in_dim}")
    logger.info(f" batch_size: {batch_size} | epochs: {epochs} | lr: {lr}")
    logger.info(f"{'='*60}\n")

    global ACTIVE_RUN_RESULT_DIR
    result_dir = make_result_dir(dataset, exp_model, now)
    ACTIVE_RUN_RESULT_DIR = result_dir
    logger.info(f'Result directory: {result_dir}')
    logger.info(f'使用的backbone: {exp_model}')

    n_clusters = 2
    train_loaders[new_i][new_j] = few_shot_sample(train_loaders[new_i][new_j], few_shot_scale)
    for i in range(new_i):
        for j in range(12):
            logger.info(f" metero {i:3d}, month {j}: {metero_use[i]:10s} "
                        f"train={len(train_loaders[i][j].dataset):5d} "
                        f"val={len(val_loaders[i][j].dataset):5d} "
                        f"test={len(test_loaders[i][j].dataset):5d}")

    all_test_mae = []
    all_test_mape = []
    all_test_rmse = []
    all_domain_results = []

    for exp_idx in range(exp_repeat):
        logger.info(f"\n{'='*60} Experiment {exp_idx+1}/{exp_repeat} {'='*60}")
        sum_gradients = []
        cat_gradients = []

        # ==============================================================
        #  第一阶段：Curriculum Learning（计算每个 domain 的梯度）
        # ==============================================================
        logger.info(f"======================== Curriculum learning starts ========================")
        # 最后一个通道是 PM2.5，其余通道的各个月份构成源域。
        for i in range(new_i):
            sum_gradients.append([])
            cat_gradients.append([])
            for j in range(12):
                logger.info(f"======================== Curriculum learning for domain [{i},{j}] starts ========================")

                model = get_model().to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                best_val = float('inf')
                cnt = 0
                best_p, best_l, best_t = None, None, None

                train_loader = train_loaders[i][j]
                val_loader = val_loaders[i][j]
                test_loader = test_loaders[i][j]

                for epoch in range(max(epochs // 10, 1)):
                    tr = train_one_epoch(train_loader, model, optimizer)
                    va = val_one_city(val_loader, model)
                    if va < best_val:
                        best_val = va
                        cnt = 0
                        best_p, best_l, best_t = test_one_city(test_loader, model)
                    else:
                        cnt += 1
                    logger.info(f" metero {i:3d}, month {j}: {metero_use[i]:10s} "
                                f"Ep {epoch+1:3d}/{epochs} "
                                f"train={tr:.4f} val={va:.4f} "
                                f"best_val={best_val:.4f} "
                                f"patience={cnt}/{early_stop}")
                    if cnt >= early_stop:
                        logger.info(f" metero {i:3d}, month {j}: {metero_use[i]:10s} "
                                    f"→ Early stop at epoch {epoch+1}")
                        break

                rmse, mae, mape, csi, pod, far = get_metric(best_p, best_l)
                logger.info(f"\n >>> metero {i:3d}, month {j}: {metero_use[i]:10s} "
                            f"RMSE={rmse:.4f} MAE={mae:.4f} MAPE={mape:.4f} "
                            f"CSI={csi:.4f} POD={pod:.4f} FAR={far:.4f}")

                sum_gradient, cat_gradient = compute_gradient_air(
                    model, val_loader, device, criterion, hist_len
                )
                logger.info(f"sum gradient: {sum_gradient}, cat_grad_len: {len(cat_gradient)}")
                sum_gradients[i].append(sum_gradient)
                cat_gradients[i].append(cat_gradient)

                if save_npy:
                    d = os.path.join(
                        results_dir,
                        f'{exp_model}_full_model_dataset{dataset_num}_metero{i}_{metero_use[i]}_month{j}_{exp_time}'
                    )
                    metadata = save_prediction_artifacts(
                        output_dir=d,
                        predict=best_p,
                        label=best_l,
                        time_array=best_t,
                        metadata={
                            'phase': 'curriculum_gradient',
                            'dataset': dataset,
                            'model': exp_model,
                            'dataset_num': int(dataset_num),
                            'domain_channel': int(i),
                            'domain_month': int(j),
                            'domain_name': f'meteo{i}_month{j}',
                            'metero_name': str(metero_use[i]) if i < len(metero_use) else f'meteo_{i}',
                            'hist_len': int(hist_len),
                            'pred_len': int(pred_len),
                            'pm25_mean': float(pm25_mean),
                            'pm25_std': float(pm25_std),
                            'created_at': exp_time,
                        },
                        logger=logger
                    )
                    append_domain_prediction_index(results_dir, metadata)
                    if ACTIVE_RUN_RESULT_DIR is not None:
                        append_domain_prediction_index(ACTIVE_RUN_RESULT_DIR, metadata)
                    logger.info(f" Saved → {d}")
                    all_domain_results.append({'domain': (i, j), 'result_dir': d})

        # ==============================================================
        #  聚类阶段
        # ==============================================================
        logger.info(f'==============================clustering starts===============================')
        cluster_members = clustering_2d_list(
            n_clusters=n_clusters, tensor_2d_list=cat_gradients, algorithm='kmeans'
        )
        logger.info(f'cluster members: {cluster_members}')
        cluster_grad = get_cluster_average(
            cluster_members=cluster_members, cat_grad_dict=cat_gradients
        )
        logger.info(f'cluster grad: {cluster_grad}')

        sum_gradients_cluster = [sum(cluster_grad[i]) for i in range(len(cluster_grad))]

        # 先按簇梯度排序，再按各域梯度排序。两个训练阶段共用这一顺序。
        ordered_clusters = []
        for cluster_index in sort_by_original_gradient(sum_gradients_cluster):
            cluster = cluster_members[cluster_index]
            gradients = [sum_gradients[i][j] for i, j in cluster]
            order = sort_by_original_gradient(gradients)
            ordered_clusters.append([cluster[index] for index in order])
            logger.info(f'sorted_gradients_list: {ordered_clusters[-1]}')

        p0 = 0.1
        common_model = get_model().to(device)

        # First Step：按课程顺序在各源域上训练共享模型。
        logger.info('==============================first step starts===============================')
        for cluster in ordered_clusters:
            last_channel, last_month = cluster[-1]
            d_max = sum_gradients[last_channel][last_month]
            for i, j in cluster:
                logger.info(f'domain [{i},{j}] start training...')
                train_loader = train_loaders[i][j]
                common_model.dropout = my_sigmoid(p0, sum_gradients[i][j], d_max)
                optimizer = torch.optim.Adam(common_model.parameters(), lr=lr, weight_decay=weight_decay)
                first_step_losses = train_one_city(train_loader, common_model, optimizer, epochs=max(epochs // 10, 1))
                save_loop_history(
                    result_dir=result_dir,
                    experiment_idx=exp_idx + 1,
                    phase='first_step',
                    domain=(i, j),
                    history={
                        'train_loss': first_step_losses,
                        'val_loss': [],
                        'H_matrix_history': [],
                        'frozen_layers_history': [],
                        'rl_action_history': [],
                        'activate_freq_history': [],
                        'domain_info': {'channel': int(i), 'month': int(j)},
                    },
                    metrics={'rmse': 0.0, 'mae': 0.0, 'mape': 0.0},
                    circle_index=0,
                    logger=logger
                )

        # Second Step：使用 DQN 在源域上进行三轮选择性更新。
        logger.info('=======================second step train circle starts===========================')
        num_circles = 3
        total_params = len(cat_gradient)
        action_scale_map = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]

        state_dim = 16
        dqn_agent = DQNAgent(
            grad_dim=total_params, encoding_dim=in_dim, data_dim=in_dim,
            state_dim=state_dim, action_dim=len(action_scale_map),
            device=device, logger=logger
        ).to(device)
        rl_optimizer = optim.Adam(dqn_agent.q_net.parameters(), lr=0.001)
        H_matrix = {name: 0.0 for name, p in common_model.named_parameters()}
        common_model.p = p0
        mape = 1e9
        for circle_index in range(num_circles):
            for cluster in ordered_clusters:
                for i, j in cluster:
                    logger.info(f'domain [{i},{j}] start training...')
                    train_loader = train_loaders[i][j]
                    val_loader = val_loaders[i][j]
                    test_loader = test_loaders[i][j]
                    cur_mean = torch.from_numpy(cur_means[i][j]).float().to(device)
                    cur_std = torch.from_numpy(cur_stds[i][j]).float().to(device)

                    rmse, mae, mape, csi, pod, far, common_model, history = train_model_RL(
                        common_model, train_loader, val_loader, test_loader, exp_model, logger,
                        cur_mean, cur_std, dqn_agent, action_scale_map, H_matrix, rl_optimizer,
                        batch_size=batch_size, i=i, j=j, common=True,
                        n_epochs=epochs, acc=math.exp(-mape), new_domain=False
                    )
                    save_loop_history(
                        result_dir=result_dir,
                        experiment_idx=exp_idx + 1,
                        phase='second_step_train_circle',
                        domain=(i, j),
                        history=history,
                        metrics={'rmse': rmse, 'mae': mae, 'mape': mape},
                        circle_index=circle_index,
                        logger=logger
                    )

        # ==============================================================
        #  新 Domain 训练
        # ==============================================================
        logger.info(f'======================new domain {new_i} starts=============================')
        train_loader = train_loaders[new_i][new_j]
        val_loader = val_loaders[new_i][new_j]
        test_loader = test_loaders[new_i][new_j]
        cur_mean_new = torch.from_numpy(cur_means[new_i][new_j]).float().to(device)
        cur_std_new = torch.from_numpy(cur_stds[new_i][new_j]).float().to(device)

        rmse, mae, mape, csi, pod, far, common_model, history = train_model_RL(
            common_model, train_loader, val_loader, test_loader, exp_model, logger,
            cur_mean_new, cur_std_new, dqn_agent, action_scale_map, H_matrix, rl_optimizer,
            batch_size=batch_size, i=new_i, j=new_j, common=True,
            n_epochs=epochs, acc=0, new_domain=True, experiment_idx=exp_idx + 1
        )

        all_test_rmse.append(rmse)
        all_test_mae.append(mae)
        all_test_mape.append(mape)

        history['visualization_saved'] = True
        save_experiment_results(
            result_dir=result_dir, experiment_idx=exp_idx + 1, dataset_name=dataset,
            backbone_name=exp_model, target_subject=[new_i + 1, new_j + 1],
            model_name='BrainAI', test_mae=mae, history=history, logger=logger
        )
        logger.info(f'===================第{exp_idx+1}/{exp_repeat}次实验结果为==================================')
        logger.info(f'RMSE: {rmse}, MAE: {mae}, MAPE: {mape}')

        # ==============================================================
        #  验证灾难遗忘
        # ==============================================================
        logger.info(f'======================== 验证灾难遗忘 ====================================')
        for i in range(len(train_loaders)):
            for j in range(len(train_loaders[0])):
                if i == new_i and j == new_j:
                    continue
                train_loader = train_loaders[i][j]
                val_loader = val_loaders[i][j]
                test_loader = test_loaders[i][j]
                logger.info(f'======================== 在 domain [{i},{j}] 上验证 ========================')
                rmse, mae, mape, csi, pod, far = test_model(test_loader=test_loader, model=common_model)
                logger.info(f'RMSE: {rmse}, MAE: {mae}, MAPE: {mape}')

    mean_rmse = sum(all_test_rmse) / len(all_test_rmse)
    mean_mae = sum(all_test_mae) / len(all_test_mae)
    mean_mape = sum(all_test_mape) / len(all_test_mape)
    logger.info("======================================================")
    logger.info(f"{exp_repeat} 次主实验的 RMSE : {all_test_rmse}, 平均值: {round(mean_rmse, 5)}")
    logger.info(f"{exp_repeat} 次主实验的 MAE : {all_test_mae}, 平均值: {round(mean_mae, 5)}")
    logger.info(f"{exp_repeat} 次主实验的 MAPE : {all_test_mape}, 平均值: {round(mean_mape, 5)}")
    logger.info("======================================================")

    # 保存总体结果
    save_overall_summary(result_dir, dataset, exp_model, all_test_mae, logger)

    # ==============================================================
    #  生成可视化
    # ==============================================================
    if save_npy and len(all_domain_results) > 0:
        logger.info("\n" + "=" * 60)
        logger.info("开始生成 Kepler.gl 可视化地图...")
        logger.info("=" * 60)

        new_domain_dir = os.path.join(
            results_dir,
            f'{exp_model}_full_model_dataset{dataset_num}_metero{new_i}_month{new_j}_{now}',
            f'exp_{exp_repeat}'
        )
        if os.path.exists(new_domain_dir):
            logger.info(f"正在为新 Domain [{new_i}, {new_j}] 生成可视化...")
            try:
                map_obj = visualize_predictions_kepler(
                    result_dir=new_domain_dir,
                    station_coords_file=STATION_COORDS_FILE,
                    pm25_mean=pm25_mean,
                    pm25_std=pm25_std,
                    hist_len=hist_len,
                    pred_len=pred_len,
                    output_dir=os.path.join(VISUALIZATION_OUTPUT_DIR, f'new_domain_{new_i}_{new_j}'),
                    save_html=True,
                    save_csv=True
                )
                if map_obj is not None:
                    logger.info("新 Domain Kepler 可视化地图已生成")
            except Exception as e:
                logger.error(f"新 Domain Kepler 可视化生成出错: {e}")

            try:
                leaflet_html = visualize_predictions_leaflet(
                    result_dir=new_domain_dir,
                    station_coords_file=STATION_COORDS_FILE,
                    output_dir=os.path.join(
                        VISUALIZATION_OUTPUT_DIR,
                        f'new_domain_{new_i}_{new_j}_leaflet'
                    ),
                    hist_len=hist_len,
                    pred_hour=0,
                    max_points=300,
                    title=f'KnowAir - Domain [{new_i}, {new_j}] PM2.5 预测真实地图',
                    save_csv=True
                )
                logger.info(f"新 Domain Leaflet 真实地图已生成: {leaflet_html}")
            except Exception as e:
                logger.error(f"新 Domain Leaflet 真实地图生成出错: {e}")
        else:
            logger.warning(f"未找到新 Domain 结果目录，跳过可视化: {new_domain_dir}")

        if len(all_domain_results) >= 3:
            logger.info(f"正在生成多 Domain 对比可视化（共 {len(all_domain_results)} 个 Domain）...")
            try:
                sample_domains = all_domain_results[:5]
                map_obj = visualize_domain_comparison(
                    all_results=sample_domains,
                    station_coords_file=STATION_COORDS_FILE,
                    pm25_mean=pm25_mean,
                    pm25_std=pm25_std,
                    output_dir=os.path.join(VISUALIZATION_OUTPUT_DIR, 'domain_comparison'),
                    hist_len=hist_len,
                    pred_len=pred_len
                )
                if map_obj is not None:
                    logger.info("Domain 对比 Kepler 可视化地图已生成")

                for result_info in sample_domains:
                    domain_i, domain_j = result_info['domain']
                    try:
                        leaflet_html = visualize_predictions_leaflet(
                            result_dir=result_info['result_dir'],
                            station_coords_file=STATION_COORDS_FILE,
                            output_dir=os.path.join(
                                VISUALIZATION_OUTPUT_DIR,
                                'domain_comparison_leaflet',
                                f'domain_{domain_i}_{domain_j}'
                            ),
                            hist_len=hist_len,
                            pred_hour=0,
                            max_points=300,
                            title=f'KnowAir - Domain [{domain_i}, {domain_j}] PM2.5 预测真实地图',
                            save_csv=True
                        )
                        logger.info(f"Domain [{domain_i}, {domain_j}] Leaflet 真实地图已生成: {leaflet_html}")
                    except Exception as e:
                        logger.error(f"Domain [{domain_i}, {domain_j}] Leaflet 真实地图生成出错: {e}")
            except Exception as e:
                logger.error(f"Domain 对比可视化生成出错: {e}")

        logger.info("可视化生成完毕！")


if __name__ == '__main__':
    try:
        main()
    except Exception:
        logger.exception('KnowAir 主实验运行失败')
        raise
    finally:
        writer.close()
