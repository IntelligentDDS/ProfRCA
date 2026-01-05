# -*- coding: utf-8 -*-
import os
import glob
import json
import random
import re
import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
import matplotlib.pyplot as plt
from copy import deepcopy
import argparse

from collections import defaultdict, Counter
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, GINEConv, TransformerConv, GPSConv, GCNConv, global_add_pool
from torch_geometric.utils.convert import from_networkx, to_networkx
from torch.utils.data import random_split
import torch_geometric.utils._subgraph as _subgraph
from sklearn.manifold import TSNE

import graphcl_model
from graphcl_model import evaluate_model

import utils
import graphbuilder
import google.pprof.profile_pb2 as pb
import augmentor
from utils import timestamp
from function_manager import function_manager
from profile_dataset import ProfileDataset
from faults import FaultType


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 服务列表
services = [
    'adservice', 
    'checkoutservice',  
    'emailservice',  
    'frontend',
    'recommendationservice', 
]

# 用于保存所有服务的结果
all_results = defaultdict(dict)

# 超参数设置
embed = True
unsup_batch_size = 4
semi_batch_size = 2
lr = 0.001
unsup_epochs = 20  # 无监督预训练轮数
semi_epochs = 30   # 半监督训练轮数

# 模型参数设置
hidden_dim = 1024
num_gc_layers = 8
global_dim = 0
multi_heads_num = 4
num_bins = 768

# 解析命令行参数
parser = argparse.ArgumentParser(description='Graph Semi-supervised Training')
parser.add_argument('--seed', type=int, default=1458, help='Random seed')
args = parser.parse_args()

utils.setup_seed(args.seed)

fault_types = [
    FaultType.EPOLL_WAIT_DELAY,
    FaultType.FUTEX_DELAY,
    FaultType.READ_DELAY,
    FaultType.WRITE_DELAY,
]

# 创建结果目录
base_dir = f"./results/{len(fault_types)}faults_{timestamp()}"
os.makedirs(base_dir, exist_ok=True)
print(f"Fault types: {fault_types}")

# 对每个服务进行训练
for service in services:
    print(f"\n{'='*50}\nProcessing service: {service}\n{'='*50}")
    
    output_dir = f"{base_dir}/{service}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 正常数据
    data_dir_normal = f'./data_normal/5m/{service}/'
    graph_list_normal, label_list_normal = graphbuilder.load_graph_from_glob_directory(data_dir_normal, 0, generate=False)
    dataset_normal = ProfileDataset(graph_list_normal, label_list_normal, embed=embed, num_bins=num_bins)
    split_index_normal = int(len(dataset_normal) * 0.8)
    dataset_normal_train = dataset_normal[:split_index_normal]
    dataset_normal_test = dataset_normal[split_index_normal:]
    
    # 异常数据
    graph_list_fault_train, label_list_fault_train = [], []
    graph_list_fault_test, label_list_fault_test = [], []

    for fault_type in fault_types:
        data_dir_fault = fault_type.path.format(service)
        graph_list_fault, label_list_fault = graphbuilder.load_graph_from_glob_directory(data_dir_fault, fault_type.code, generate=False)
        
        # 生成随机索引
        total_samples = len(graph_list_fault)
        train_size = int(total_samples * 0.1)
        indices = list(range(total_samples))
        train_indices_list = random.sample(indices, train_size)
        test_indices_list = list(set(indices) - set(train_indices_list))
        
        # 记录该故障类型的训练索引
        all_results[service][fault_type.name] = {
            'train_indices': train_indices_list,
            'test_indices': test_indices_list,
            'train_size': train_size,
            'test_size': total_samples - train_size,
            'total_size': total_samples
        }
        
        graph_list_fault_train.extend([graph_list_fault[i] for i in train_indices_list])
        label_list_fault_train.extend([label_list_fault[i] for i in train_indices_list])
        graph_list_fault_test.extend([graph_list_fault[i] for i in test_indices_list])
        label_list_fault_test.extend([label_list_fault[i] for i in test_indices_list])

    dataset_fault_train = ProfileDataset(graph_list_fault_train, label_list_fault_train, embed=embed, num_bins=num_bins)
    dataset_fault_test = ProfileDataset(graph_list_fault_test, label_list_fault_test, embed=embed, num_bins=num_bins)
    
    # 复制数据集并应用数据增强
    dataset_aug = deepcopy(dataset_normal_train)
    for i, data in enumerate(dataset_aug):
        dataset_aug[i] = augmentor.random_aug(data, 0.5)
        dataset_aug[i].y = torch.tensor([1])
    
    dataloader_normal = DataLoader(dataset_normal_train, batch_size=unsup_batch_size, shuffle=True, drop_last=True)
    dataloader_aug = DataLoader(dataset_aug, batch_size=unsup_batch_size, shuffle=True, drop_last=True)
    
    dataloader_semi_normal = DataLoader(dataset_normal_train, batch_size=semi_batch_size, shuffle=True, drop_last=True)
    dataloader_semi_fault = DataLoader(dataset_fault_train, batch_size=semi_batch_size, shuffle=True, drop_last=True)
    
    dataloader_train = DataLoader(dataset_normal_train + dataset_fault_train, batch_size=1, shuffle=True)
    dataloader_test = DataLoader(dataset_normal_test + dataset_fault_test, batch_size=1, shuffle=True)
    
    
    print(f"train normal: {len(dataset_normal_train)}, test normal: {len(dataset_normal_test)}, "
          f"train fault: {len(dataset_fault_train)}, test fault: {len(dataset_fault_test)}")
    
    
    
    model = graphcl_model.GraphCLModel(
        hidden_dim=hidden_dim, 
        dataset_num_features=dataset_normal[0].x.shape[1], 
        num_edge_features=dataset_normal[0].edge_attr.shape[1], 
        num_gc_layers=num_gc_layers, 
        global_dim=global_dim,
        multi_heads_num=multi_heads_num
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    
    with open(os.path.join(output_dir, f"training_log_{service}.txt"), "w") as f:
        f.write(f"Training log for {service}\n")
        f.write(f"Model parameters: hidden_dim={hidden_dim}, num_gc_layers={num_gc_layers}, global_dim={global_dim}, multi_heads_num={multi_heads_num}\n")
        f.write(f"Training parameters: unsup_batch_size={unsup_batch_size}, semi_batch_size={semi_batch_size}, "
                f"lr={lr}, unsup_epochs={unsup_epochs}, semi_epochs={semi_epochs}\n\n")
        f.write(f"==== 第一阶段: 无监督预训练 ====\n\n")
    
    
    with open(os.path.join(output_dir, f"evaluation_results_{service}.txt"), "w") as f:
        f.write(f"Evaluation results for {service}\n\n")
    
    # ======== 第一阶段: 无监督预训练 ========
    print(f"\n{'='*30}\n第一阶段: 无监督预训练\n{'='*30}")
    
    # 无监督预训练
    for epoch in range(1, unsup_epochs + 1):
        loss_all = 0
        model.train()
        for batch_idx, (data, data_aug) in enumerate(zip(dataloader_normal, dataloader_aug)):
            optimizer.zero_grad()
            data = data.to(device)
            data_aug = data_aug.to(device)

            # 前向传播
            x = model(data)
            x_aug = model(data_aug)

            loss = model.loss_cal(x, x_aug)
            

            loss_all += loss.item() * data.num_graphs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        avg_loss = loss_all / len(dataloader_normal)
        print(f'Unsupervised Pretraining - Epoch {epoch}, Loss {avg_loss:.6f}')
        
        with open(os.path.join(output_dir, f"training_log_{service}.txt"), "a") as f:
            f.write(f'Unsupervised Pretraining - Epoch {epoch}, Loss {avg_loss:.6f}\n')
    
    torch.save(model.state_dict(), os.path.join(output_dir, f"model_unsup_{service}.pt"))
    unsup_results = evaluate_model(model=model, 
                                  dataloader_train=dataloader_train,
                                  dataloader_test=dataloader_test, 
                                  output_dir=output_dir, 
                                  service=service, 
                                  phase="Unsupervised Final")
    
    # ======== 第二阶段: 半监督学习 ========
    print(f"\n{'='*30}\n第二阶段: 半监督学习\n{'='*30}")
    
    with open(os.path.join(output_dir, f"training_log_{service}.txt"), "a") as f:
        f.write(f"\n==== 第二阶段: 半监督学习 ====\n\n")
    
    # 半监督训练
    for epoch in range(1, semi_epochs + 1):
        loss_all = 0
        model.train()
        for batch_idx, (data, data_aug) in enumerate(zip(dataloader_semi_normal, dataloader_semi_fault)):
            optimizer.zero_grad()
            data = data.to(device)
            data_aug = data_aug.to(device)

            x = model(data)
            x_aug = model(data_aug)

            loss = model.loss_cal(x, x_aug)

            loss_all += loss.item() * data.num_graphs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # 打印和记录训练损失
        avg_loss = loss_all / len(dataloader_semi_normal)
        print(f'Semi-Supervised Training - Epoch {epoch}, Loss {avg_loss:.6f}')
        
        with open(os.path.join(output_dir, f"training_log_{service}.txt"), "a") as f:
            f.write(f'Semi-Supervised Training - Epoch {epoch}, Loss {avg_loss:.6f}\n')
    

    torch.save(model.state_dict(), os.path.join(output_dir, f"model_semi_{service}.pt"))
    semi_results = evaluate_model(model=model, 
                                  dataloader_train=dataloader_train,
                                  dataloader_test=dataloader_test, 
                                  output_dir=output_dir, 
                                  service=service, 
                                  phase="Semi-Supervised Final")
    
    # 将所有结果保存到汇总字典
    all_results[service]['unsupervised'] = unsup_results
    all_results[service]['semi_supervised'] = semi_results
    


def plot_all_services_tsne(all_results, output_dir):
    """
    为所有服务绘制综合的t-SNE可视化图
    
    Args:
        all_results: 包含所有服务评估结果的字典
        output_dir: 输出目录
    """
    n_services = len(all_results)
    phases = ['unsupervised', 'semi_supervised']
    
    
    fig_width = 20 
    fig_height = 5 * n_services 
    fig = plt.figure(figsize=(fig_width, fig_height))
    
    plt.subplots_adjust(
        left=0.1,  
        right=0.9, 
        bottom=0.1,
        top=0.9,   
        wspace=0.3,
        hspace=0.4 
    )
    
    for i, (service, results) in enumerate(all_results.items()):
        for j, phase in enumerate(phases):
            phase_key = phase.replace('-', '_') 
            if phase_key in results:
                tsne_data = results[phase_key]['tsne_data']
                emb_2d = tsne_data['emb_2d']
                y_test = tsne_data['y_test']
                
                ax = plt.subplot(n_services, 2, i*2 + j + 1)
                
                colors = ['red', 'green', 'purple', 'orange', 'brown', 'pink', 'cyan']

                normal_mask = y_test == 0
                ax.scatter(emb_2d[normal_mask, 0], emb_2d[normal_mask, 1], 
                           c='blue', label='Normal', alpha=0.6)

                for idx, fault_type in enumerate(fault_types):
                    fault_mask = y_test == fault_type.code
                    color_idx = idx % len(colors)
                    ax.scatter(emb_2d[fault_mask, 0], emb_2d[fault_mask, 1], 
                                c=colors[color_idx], label=fault_type.name, alpha=0.6)
                
                ax.set_title(f'{service} - {phase}', pad=10)
                if i == n_services - 1: 
                    ax.set_xlabel('t-SNE component 1', labelpad=10)
                if j == 0: 
                    ax.set_ylabel('t-SNE component 2', labelpad=10)
                
                if i == 0 and j == 0:
                    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
                
                ax.tick_params(axis='both', which='major', labelsize=8)
                
                ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'all_services_tsne.png'), 
                dpi=300, 
                bbox_inches='tight',
                pad_inches=0.5)
    plt.close()


# 绘制所有服务的综合可视化图
plot_all_services_tsne(all_results, base_dir)

# 保存所有服务的汇总结果
with open(f"{base_dir}/all_services_summary.txt", "w") as f:
    f.write("Summary of results for all services\n\n")
    f.write(f"Fault types: {fault_types}\n\n")
    f.write(f"dataset_normal_train: {len(dataset_normal_train)}\n")
    f.write(f"dataset_normal_test: {len(dataset_normal_test)}\n")
    f.write(f"dataset_fault_train: {len(dataset_fault_train)}\n")
    f.write(f"dataset_fault_test: {len(dataset_fault_test)}\n\n")
    # 添加模型和训练参数信息
    f.write("Model Parameters:\n")
    f.write(f"  hidden_dim={hidden_dim}\n")
    f.write(f"  num_gc_layers={num_gc_layers}\n")
    f.write(f"  global_dim={global_dim}\n")
    f.write(f"  multi_heads_num={multi_heads_num}\n\n")
    f.write(f"  num_bins={num_bins}\n\n")
    f.write("Training Parameters:\n")
    f.write(f"  unsup_batch_size={unsup_batch_size}\n")
    f.write(f"  semi_batch_size={semi_batch_size}\n")
    f.write(f"  lr={lr}\n")
    f.write(f"  unsup_epochs={unsup_epochs}\n")
    f.write(f"  semi_epochs={semi_epochs}\n\n")
    f.write("="*50 + "\n\n")
    
    for service, results in all_results.items():
        f.write(f"Service: {service}\n")
        for fault_type in fault_types:
            f.write(f"  {fault_type.name}:\n")
            f.write(f"    train_indices: {sorted(results[fault_type.name]['train_indices'])}\n\n")
        
        f.write(f"Unsupervised Training Results:\n")
        for model_name, metrics in results['unsupervised']['classification'].items():
            f.write(f"  {model_name}:\n")
            f.write(f"    Test Acc: {metrics['test_acc']:.4f}, Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1 Score: {metrics['f1']:.4f}\n")
        
        f.write(f"\nSemi-Supervised Training Results:\n")
        for model_name, metrics in results['semi_supervised']['classification'].items():
            f.write(f"  {model_name}:\n")
            f.write(f"    Test Acc: {metrics['test_acc']:.4f}, Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1 Score: {metrics['f1']:.4f}\n")
        
        f.write("\n" + "="*50 + "\n\n")
    

def convert_numpy(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(item) for item in obj]
    elif isinstance(obj, (np.int64, np.int32, np.float64, np.float32)):
        return obj.item()
    return obj

with open(f"{base_dir}/all_services_summary.json", "w") as f:
    json.dump(convert_numpy(all_results), f, indent=2)

# 保存模型参数到JSON文件
model_params = {
    "model_parameters": {
        "hidden_dim": hidden_dim,
        "num_gc_layers": num_gc_layers,
        "global_dim": global_dim,
        "multi_heads_num": multi_heads_num,
        "num_bins": num_bins,
        "dataset_num_features": dataset_normal[0].x.shape[1],
        "num_edge_features": dataset_normal[0].edge_attr.shape[1]
    },
    "training_parameters": {
        "unsup_batch_size": unsup_batch_size,
        "semi_batch_size": semi_batch_size,
        "lr": lr,
        "unsup_epochs": unsup_epochs,
        "semi_epochs": semi_epochs
    },
    "dataset_info": {
        "normal_train_size": len(dataset_normal_train),
        "normal_test_size": len(dataset_normal_test),
        "fault_train_size": len(dataset_fault_train),
        "fault_test_size": len(dataset_fault_test)
    },
    "fault_types": [fault_type.name for fault_type in fault_types]
}

with open(f"{base_dir}/model_parameters.json", "w") as f:
    json.dump(model_params, f, indent=2)

function_manager.save()
print(f"\nAll services processed. Results saved to {base_dir}/")



