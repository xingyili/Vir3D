import numpy as np
import os, random, pickle
import datetime
from tqdm import tqdm
from sklearn.metrics import auc, roc_auc_score, precision_recall_curve, accuracy_score
from sklearn.model_selection import KFold
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import RandomSampler
import torch_geometric
from torch.optim import Adam, AdamW
from torch_geometric.loader import DataLoader
import pandas as pd
from torch.optim.lr_scheduler import StepLR
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import copy
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import MultiStepLR
from torch_geometric.explain import GNNExplainer, Explainer, ModelConfig, ExplainerConfig

from utils.metrics import get_classify_metrics, get_regression_metrics
from utils.utils import save_config_snapshot


def train_single(args, train_loader, valid_loader, model_class = None, split_method = None, fold = 0, cv = 0, time_range = 'full', scale = 1.0):
    # args
    node_input_prot_dim = args.model['input']['prot_trans_dim']
    node_input_geo_dim = args.model['input']['geo_dim']
    seq_len = args.seq_len
    fusion_embed_dim = args.model['fusion_embed_dim']
    edge_input_dim = args.model['edge_input_dim']
    hidden_dim = args.model['hidden_dim']
    layer = args.model['layers']
    dropout = args.model['dropout']
    augment_eps = args.model['augment_eps']
    device = f"cuda:{args.experiment['gpu']}"
    lr = float(args.training['optimizer']['lr'])
    max_epoch=args.training['max_epoch']
    subtype = args.experiment['subtype']
    lr_decay_rate = args.training['optimizer']['lr_decay_rate']
    loss_delta = args.model['loss_delta']
    milestones = args.training['optimizer']['milestones']
    custom_mean = args.training['optimizer']['custom_mean']
    custom_std = args.training['optimizer']['custom_std']

    model = model_class(seq_len, node_input_prot_dim, node_input_geo_dim, fusion_embed_dim, edge_input_dim, hidden_dim, layer, dropout, augment_eps, scale).to(device)
    best_model = model
    best_val_acc = 0
    best_loss = np.inf
    best_acc = 0
    best_val_preds = None
    best_val_labels = None
    loss_function = nn.HuberLoss(delta=loss_delta)
    # loss_function = nn.HuberLoss(delta=loss_delta)
    optimizer = AdamW(model.parameters(), lr = lr) 

    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=lr_decay_rate)
    train_losss, train_accs, train_aucs, val_losss, val_accs, val_aucs = [], [], [], [], [], []

    for epoch in range(max_epoch):
        print("🔴epoch: {epoch}:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        print(f"======Training Epoch:{epoch}======")
        # train
        model.train()
        running_loss = 0
        y_true_train = []
        y_logit_train = []
        for virus1, virus2, label in train_loader:
            optimizer.zero_grad() 
            virus1 = virus1.to(device)
            virus2 = virus2.to(device)
            label = label.to(device)
            output, _, _ = model(virus1, virus2)
            output = output.to(device)
            label = label.reshape(label.shape[0])
            output = output.reshape(output.shape[0])
            loss = loss_function(output, label)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            y_true_train.extend(label.cpu().numpy())
            # 加上尺度缩放
            y_logit_train.extend(output.cpu().detach().numpy())
            # y_logit_train.extend(output.clamp(min=0).cpu().detach().numpy())
        
        running_loss = running_loss/len(y_true_train)
        # 加上尺度缩放
        y_logit_train = [max(0, y * custom_std + custom_mean) for y in y_logit_train]
        y_true_train = [y * custom_std + custom_mean for y in y_true_train]

        # 上面是加上尺度缩放
        scheduler.step()
        y_pred_train = [int(y >= 2.0) for y in y_logit_train]
        y_true_train = [int(y >= 2.0) for y in y_true_train]
        train_acc = accuracy_score(y_true_train, y_pred_train)
        train_auc = roc_auc_score(y_true_train, y_logit_train)
        print(f"Training loss:{running_loss}\tTraining ACC:{train_acc}\tTraining AUC:{train_auc}")
        train_losss.append(running_loss)
        train_accs.append(train_acc)
        train_aucs.append(train_auc)

        # valid
        with torch.no_grad():
            model.eval()
            running_loss = 0
            y_true_valid = []
            y_logit_valid = []
            for virus1, virus2, label in valid_loader:
                virus1 = virus1.to(device)
                virus2 = virus2.to(device)
                label = label.to(device)
                output, _, _ = model(virus1, virus2)
                output = output.to(device)
                label = label.reshape(label.shape[0])
                output = output.reshape(output.shape[0])
                loss = loss_function(output, label)
                running_loss += loss.item()
                y_true_valid.extend(label.cpu().numpy())
                # 加上尺度缩放
                y_logit_valid.extend(output.cpu().detach().numpy())
                # y_logit_valid.extend(output.clamp(min=0).cpu().detach().numpy())
        
        running_loss = running_loss/len(y_true_valid)
        # 加上尺度缩放
        y_logit_valid = [max(0, y * custom_std + custom_mean) for y in y_logit_valid]
        y_true_valid = [y * custom_std + custom_mean for y in y_true_valid]

        # 上面是加上尺度缩放
        y_pred_valid = [int(y >= 2.0) for y in y_logit_valid]
        y_true_valid = [int(y >= 2.0) for y in y_true_valid]
        valid_acc = accuracy_score(y_true_valid, y_pred_valid)
        valid_auc = roc_auc_score(y_true_valid, y_logit_valid)
        print(f"Valid loss:{running_loss}\tValid ACC:{valid_acc}\tValid AUC:{valid_auc}")
        val_losss.append(running_loss)
        val_accs.append(valid_acc)
        val_aucs.append(valid_auc)

        if running_loss < best_loss:
            best_loss = running_loss
            best_acc = valid_acc
            best_model = copy.deepcopy(model)
            best_val_acc = valid_acc
            best_val_labels = y_true_valid
            best_val_preds = y_pred_valid
            print("Model Saved!")   

    # save model
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_tag = args.experiment.get('output_tag')
    save_folder = os.path.join(current_dir, '..', 'outputs', 'models', split_method, subtype, time_range)
    if output_tag:
        save_folder = os.path.join(save_folder, output_tag)
    os.makedirs(save_folder, exist_ok=True)
    save_config_snapshot(args, save_folder)
    checkpoint_name = f"checkpoint_cv{cv}_fold{fold}.pth"
    torch.save(best_model.state_dict(), os.path.join(save_folder, checkpoint_name))
       
    return best_model, best_val_acc

def test_single(test_loader, best_model, device, args, best_threshold = 2.0, metrics = True, mask_1 = None, mask_2 = None, return_attention_weight = True):
    custom_mean = args.training['optimizer']['custom_mean']
    custom_std = args.training['optimizer']['custom_std']
    best_model = best_model.to(device)   
    virus1_name = []
    virus2_name = []
    attn_weights_all = []
    with torch.no_grad():
        best_model.eval()
        y_true_test = []
        y_pred_test = []
        for virus1, virus2, label in tqdm(test_loader, desc="Testing"):
            virus1 = virus1.to(device)
            virus2 = virus2.to(device)
            label = label.to(device)
            virus1_name.extend(virus1.name)
            virus2_name.extend(virus2.name)
            if return_attention_weight:
                output, virus1_mean_attn_weights, virus2_mean_attn_weights = best_model(virus1, virus2, mask_1, mask_2)
                if not metrics and virus1_mean_attn_weights is not None:
                    attn_weights_all.append(virus1_mean_attn_weights.cpu().detach().numpy())
                    attn_weights_all.append(virus2_mean_attn_weights.cpu().detach().numpy())
            else:
                output, _, _ = best_model(virus1, virus2, mask_1, mask_2, return_attention_weight=return_attention_weight)
            output = output.to(device)
            label = label.reshape(label.shape[0])
            output = output.reshape(output.shape[0])
            y_true_test.extend(label.cpu().numpy())
            # 尺度缩放
            y_pred_test.extend(output.cpu().detach().numpy())
        # 加上尺度缩放
        y_pred_test = [max(0, y * custom_std + custom_mean) for y in y_pred_test]
        y_true_test = [y * custom_std + custom_mean for y in y_true_test]

        if not metrics:
            return virus1_name, virus2_name, y_pred_test, y_true_test, attn_weights_all

        # 上面是加上尺度缩放
        y_pred_test = np.array(y_pred_test)
        y_true_test = np.array(y_true_test)
        y_pred_test = y_pred_test.reshape(y_pred_test.shape[0], 1)

        mse, rmse, mae, r2 = get_regression_metrics(y_pred_test, y_true_test)
        acc, auc, auprc, f1score, mcc, rec, precision = get_classify_metrics(y_pred_test, y_true_test, pred_thres=best_threshold, truth_thres=2.0)

        return acc, auc, auprc, f1score, mcc, rec, precision, mse, rmse, mae, r2
