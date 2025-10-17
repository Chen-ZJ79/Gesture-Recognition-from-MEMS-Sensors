# import os
# import argparse
# import time
# import random
# import torch
# import numpy as np
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from torch.utils.data import DataLoader
# from sklearn.metrics import confusion_matrix
# from sklearn.metrics import f1_score
# from torch.utils.tensorboard import SummaryWriter
#
# from dataset.HAR_dataset import HARDataset
# from utils.logger import initialize_logger, record_result
# from configs import args, dict_to_markdown
# from tqdm import tqdm, trange
# from models.CAGE_Attention import CAGE as DS_SCAN_model
# from sklearn.decomposition import PCA
# import matplotlib.pyplot as plt
#
# use_cuda = torch.cuda.is_available()
# device = torch.device('cuda' if use_cuda else 'cpu')
#
#
# def set_seed(seed, use_cuda=True):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if use_cuda:
#         torch.cuda.manual_seed_all(seed)
#
#
# def get_model(n_feat, n_cls):
#     if args.seed:
#         set_seed(args.seed, use_cuda)
#
#     if args.lambda_ssl > 0:
#         proj_dim = args.proj_dim
#     else:
#         proj_dim = 0
#
#     model = DS_SCAN_model(n_feat // 2, n_cls, proj_dim).to(device)
#     if args.load_model != '':
#         pre_enc = {k: v for k, v in torch.load(args.load_model).items() if k.split('.')[0] != 'classifier'}
#         model.load_state_dict(pre_enc, strict=False)
#
#     optimizer = optim.Adam(params=model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
#     scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
#     return model, optimizer, scheduler
#
#
# def train():
#     train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
#                               num_workers=args.num_workers, pin_memory=True)
#     val_loader = DataLoader(val_set, batch_size=args.batch_size,
#                             num_workers=args.num_workers, pin_memory=True)
#
#     model, optimizer, scheduler = get_model(n_feat, n_cls)
#     criterion_cls = nn.CrossEntropyLoss()
#     best_f1 = 0.0
#     best_epoch = 0
#
#     # 日志初始化
#     result = open(os.path.join(args.save_folder, 'result.txt'), 'w+')
#     writer = SummaryWriter(log_dir=args.save_folder)
#
#     print("==> Start training...")
#     for epoch in trange(args.epochs, desc='Training'):
#         model.train()
#         total_num, total_loss = 0, 0.0
#         cls_gt, cls_pred = [], []
#
#         # 训练阶段
#         for batch_idx, (data, label) in enumerate(train_loader):
#             data = data.to(device).float()
#             label = label.to(device).long()
#
#             # 传感器数据分割
#             n_device = data.shape[1] // 6
#             accel_x = data[:, :3 * n_device, :]
#             gyro_x = data[:, 3 * n_device:, :]
#
#             # 前向传播
#             ssl_logits, cls_output, ssl_labels = model(accel_x, gyro_x)
#
#             # 损失计算
#             cls_loss = criterion_cls(cls_output, label)
#             ssl_loss = F.cross_entropy(ssl_logits, ssl_labels)
#             loss = args.lambda_cls * cls_loss + args.lambda_ssl * ssl_loss
#
#             # 反向传播
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#
#             # 监控指标计算
#             total_loss += loss.item() * len(label)
#             total_num += len(label)
#             _, predicted = torch.max(cls_output, 1)
#             cls_gt.append(label.cpu())
#             cls_pred.append(predicted.cpu())
#
#             # 每20个batch打印信息
#             if batch_idx % 20 == 0:
#                 temp = model.temperature.data.exp().item()
#                 print(f'Epoch: [{epoch}/{args.epochs}], Batch: [{batch_idx}] - '
#                       f'loss: {loss.item():.4f}, temperature: {temp:.4f}')
#
#         # 每个epoch的统计信息
#         avg_loss = total_loss / total_num
#         cls_gt = torch.cat(cls_gt).numpy()
#         cls_pred = torch.cat(cls_pred).numpy()
#         acc_train = (cls_pred == cls_gt).mean() * 100
#         f1_train = f1_score(cls_gt, cls_pred, average='weighted')
#
#         # 记录TensorBoard
#         writer.add_scalar('Train/Loss', avg_loss, epoch)
#         writer.add_scalar('Train/Acc', acc_train, epoch)
#         writer.add_scalar('Train/F1', f1_train, epoch)
#         writer.add_scalar('Hyperparam/Temperature', model.temperature.data.exp().item(), epoch)
#
#         # 验证阶段
#         val_acc, val_f1 = evaluate(model, val_loader, epoch, writer)
#
#         # 保存最佳模型
#         if val_f1 > best_f1:
#             best_f1 = val_f1
#             best_acc = val_acc
#             best_epoch = epoch
#             torch.save(model.state_dict(), os.path.join(args.save_folder, 'best.pth'))
#             c_mat = confusion_matrix(cls_gt, cls_pred)
#
#         # 学习率调度
#         if not args.pretrain:
#             scheduler.step()
#
#         # 日志记录
#         logger.info(f'Epoch [{epoch}/{args.epochs}] - '
#                     f'Loss: {avg_loss:.4f} | '
#                     f'Train Acc: {acc_train:.2f}% | '
#                     f'Train F1: {f1_train:.4f} | '
#                     f'Val Acc: {val_acc:.2f}% | '
#                     f'Val F1: {val_f1:.4f}')
#
#     # 保存最终模型
#     torch.save(model.state_dict(), os.path.join(args.save_folder, 'final.pth'))
#     print(f'Best val F1: {best_f1:.4f} at epoch {best_epoch}')
#     record_result(result, best_epoch, best_acc, best_f1, c_mat)
#     writer.close()
#
#
# def evaluate(model, loader, epoch, writer=None, is_test=False):
#     model.eval()
#     total_loss = 0.0
#     cls_gt, cls_pred = [], []
#
#     with torch.no_grad():
#         for data, label in loader:
#             data = data.to(device).float()
#             label = label.to(device).long()
#
#             n_device = data.shape[1] // 6
#             accel_x = data[:, :3 * n_device, :]
#             gyro_x = data[:, 3 * n_device:, :]
#
#             ssl_logits, cls_output, ssl_labels = model(accel_x, gyro_x)
#
#             # 损失计算
#             cls_loss = F.cross_entropy(cls_output, label)
#             ssl_loss = F.cross_entropy(ssl_logits, ssl_labels)
#             loss = args.lambda_cls * cls_loss + args.lambda_ssl * ssl_loss
#
#             total_loss += loss.item() * len(label)
#             _, predicted = torch.max(cls_output, 1)
#             cls_gt.append(label.cpu())
#             cls_pred.append(predicted.cpu())
#
#     # 统计指标
#     avg_loss = total_loss / len(loader.dataset)
#     cls_gt = torch.cat(cls_gt).numpy()
#     cls_pred = torch.cat(cls_pred).numpy()
#     acc = (cls_pred == cls_gt).mean() * 100
#     f1 = f1_score(cls_gt, cls_pred, average='weighted')
#
#     # TensorBoard记录
#     if writer is not None:
#         mode = 'Test' if is_test else 'Val'
#         writer.add_scalar(f'{mode}/Loss', avg_loss, epoch)
#         writer.add_scalar(f'{mode}/Acc', acc, epoch)
#         writer.add_scalar(f'{mode}/F1', f1, epoch)
#
#     return acc, f1
#
#
# if __name__ == "__main__":
#     # 参数解析与初始化
#     print(dict_to_markdown(vars(args)))
#
#     # 数据加载
#     train_set = HARDataset(dataset=args.dataset, split='train',
#                            window_width=args.window_width,
#                            clean=args.no_clean,
#                            include_null=args.no_null,
#                            use_portion=args.train_portion)
#     val_set = HARDataset(dataset=args.dataset, split='val',
#                          window_width=args.window_width,
#                          clean=args.no_clean,
#                          include_null=args.no_null)
#     test_set = HARDataset(dataset=args.dataset, split='test',
#                           window_width=args.window_width,
#                           clean=args.no_clean,
#                           include_null=args.no_null)
#
#     # 特征归一化
#     if args.normalize:
#         train_set.normalize(train_set.mean, train_set.std)
#         val_set.normalize(train_set.mean, train_set.std)
#         test_set.normalize(train_set.mean, train_set.std)
#
#     n_feat = train_set.feat_dim
#     n_cls = train_set.n_actions
#
#     # 保存路径设置
#     args.save_folder = os.path.join(args.model_path, args.dataset,
#                                     'DS_SCAN_modelention', args.trial)
#     os.makedirs(args.save_folder, exist_ok=True)
#
#     # 日志初始化
#     logger = initialize_logger(os.path.join(args.save_folder, 'train.log'))
#     logger.info(f"Training configuration:\n{dict_to_markdown(vars(args))}")
#
#     # 开始训练
#     train()
#
#     # 最终测试
#     test_loader = DataLoader(test_set, batch_size=args.batch_size,
#                              num_workers=args.num_workers, pin_memory=True)
#     model, _, _ = get_model(n_feat, n_cls)
#     model.load_state_dict(torch.load(os.path.join(args.save_folder, 'best.pth')))
#     test_acc, test_f1 = evaluate(model, test_loader, epoch=0, writer=None, is_test=True)
#     logger.info(f'Final Test Acc: {test_acc:.2f}% | Test F1: {test_f1:.4f}')
#
#     # 可视化代码（保持原有实现不变）
#     # ... [原有的可视化代码部分]
#
#     # ============== 改进的散点图可视化 ==============
#     ##### SSL特征可视化（优化散点图版本） #####
#     # 重新加载最佳模型
#     model.load_state_dict(torch.load(os.path.join(args.save_folder, 'best.pth')))
#     model.eval()
#
#     gesture_names = {
#         0: 'SWIPE_RIGHT', 1: 'SWIPE_LEFT', 2: 'SWIPE_UP', 3: 'SWIPE_DOWN',
#         4: 'SWIPE_UPRIGHT', 5: 'SWIPE_UPLEFT', 6: 'SWIPE_DOWNRIGHT', 7: 'SWIPE_DOWNLEFT',
#         8: 'POKE_RIGHT', 9: 'POKE_LEFT', 10: 'POKE_UP', 11: 'POKE_DOWN',
#         12: 'V_SHAPE', 13: 'X_SHAPE', 14: 'CIR_HOR_CLK', 15: 'CIR_HOR_CCLK',
#         16: 'CIR_VER_CLK', 17: 'CIR_VER_CCLK', 18: 'TWIST_CLK', 19: 'TWIST_CCLK'
#     }
#
#
#     # 定义特征提取函数（保持不变）
#     def extract_ssl_features(model, dataloader):
#         all_features = []
#         all_labels = []
#         with torch.no_grad():
#             for data, labels in tqdm(dataloader):
#                 data = data.to(device).float()
#                 n_device = data.shape[1] // 6  # 自动计算设备数
#                 accel = data[:, :3 * n_device, :]
#                 gyro = data[:, 3 * n_device:, :]
#                 ssl_features, _ = model(accel, gyro)  # 关键：提取SSL特征
#                 all_features.append(ssl_features.cpu().numpy())
#                 all_labels.append(labels.cpu().numpy())
#         return np.concatenate(all_features), np.concatenate(all_labels)
#
#
#     # 提取测试集特征（保持不变）
#     test_loader_viz = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
#     ssl_features, labels = extract_ssl_features(model, test_loader_viz)
#
#     # PCA降维（保持不变）
#     pca = PCA(n_components=2)
#     features_2d = pca.fit_transform(ssl_features)
#
#     # 创建带透明度的颜色映射
#     cmap = plt.cm.tab20
#     color_list = [cmap(i % 20) for i in range(len(gesture_names))]
#
#     plt.figure(figsize=(16, 10))
#
#     # 绘制散点（按类别循环）
#     for label in np.unique(labels):
#         mask = labels == label
#         if sum(mask) < 1: continue
#
#         # 散点参数设置
#         plt.scatter(
#             features_2d[mask, 0],
#             features_2d[mask, 1],
#             c=[color_list[label]],  # 类别颜色
#             alpha=0.4,  # 透明度控制重叠可见性
#             s=30,  # 点大小
#             edgecolor='none',
#             label=gesture_names[label]
#         )
#
#         # 标注类别中心（带样本数）
#         center = np.median(features_2d[mask], axis=0)
#         count = sum(mask)
#         plt.text(
#             center[0], center[1],
#             f'{gesture_names[label]}\n(n={count})',
#             fontsize=8,
#             ha='center',
#             va='center',
#             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2')
#         )
#
#     # 添加统计参考线
#     plt.axhline(0, color='gray', linestyle='--', alpha=0.3)
#     plt.axvline(0, color='gray', linestyle='--', alpha=0.3)
#
#     # 装饰图表
#     plt.xlabel('Principal Component 1', fontsize=12, labelpad=10)
#     plt.ylabel('Principal Component 2', fontsize=12, labelpad=10)
#     plt.title(f'SSL Feature Space Visualization ({args.dataset})\n2D PCA Projection with Class Distribution',
#               fontsize=14, pad=20)
#
#     # 优化图例（显示大类）
#     handles, labels = plt.gca().get_legend_handles_labels()
#     unique_labels = dict(zip(labels, handles))
#     plt.legend(unique_labels.values(), unique_labels.keys(),
#                bbox_to_anchor=(1.05, 1),
#                loc='upper left',
#                frameon=True,
#                framealpha=0.9,
#                title="Gesture Classes")
#
#     plt.grid(alpha=0.2)
#     plt.tight_layout()
#
#     # 保存图像
#     viz_path = os.path.join(args.save_folder, 'ssl_feature_scatter.png')
#     plt.savefig(viz_path, dpi=300, bbox_inches='tight')
#     print(f"=> Scatter visualization saved to {viz_path}")
#     plt.show()
# # #
# # # ============== 新增可视化代码块 ==============
# #     ##### SSL特征可视化（新增部分） #####
# #     # 重新加载最佳模型（确保使用最佳参数）
# #     model.load_state_dict(torch.load(os.path.join(args.save_folder, 'best.pth')))
# #     model.eval()
# #
# #     gesture_names = {
# #         0: 'SWIPE_RIGHT', 1: 'SWIPE_LEFT', 2: 'SWIPE_UP', 3: 'SWIPE_DOWN',
# #         4: 'SWIPE_UPRIGHT', 5: 'SWIPE_UPLEFT', 6: 'SWIPE_DOWNRIGHT', 7: 'SWIPE_DOWNLEFT',
# #         8: 'POKE_RIGHT', 9: 'POKE_LEFT', 10: 'POKE_UP', 11: 'POKE_DOWN',
# #         12: 'V_SHAPE', 13: 'X_SHAPE', 14: 'CIR_HOR_CLK', 15: 'CIR_HOR_CCLK',
# #         16: 'CIR_VER_CLK', 17: 'CIR_VER_CCLK', 18: 'TWIST_CLK', 19: 'TWIST_CCLK'
# #     }
# #
# #
# #     # 定义特征提取函数
# #     def extract_ssl_features(model, dataloader):
# #         all_features = []
# #         all_labels = []
# #         with torch.no_grad():
# #             for data, labels in tqdm(dataloader):
# #                 data = data.to(device).float()
# #                 n_device = data.shape[1] // 6  # 自动计算设备数
# #                 accel = data[:, :3 * n_device, :]
# #                 gyro = data[:, 3 * n_device:, :]
# #                 ssl_features, _ = model(accel, gyro)  # 关键：提取SSL特征
# #                 all_features.append(ssl_features.cpu().numpy())
# #                 all_labels.append(labels.cpu().numpy())
# #         return np.concatenate(all_features), np.concatenate(all_labels)
# #
# #
# #     # 提取测试集特征
# #     test_loader_viz = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)  # 注意shuffle=False
# #     ssl_features, labels = extract_ssl_features(model, test_loader_viz)
# #
# #     # PCA降维
# #     pca = PCA(n_components=2)
# #     features_2d = pca.fit_transform(ssl_features)
# #
# #     # 计算统计量
# #     class_stats = {}
# #     for label in np.unique(labels):
# #         mask = labels == label
# #         if sum(mask) < 2: continue  # 跳过样本不足的类别
# #         class_features = features_2d[mask]
# #         class_stats[label] = {
# #             'mean': np.mean(class_features, axis=0),
# #             'std': np.std(class_features, axis=0),
# #             'count': sum(mask)
# #         }
# #
# #     # 绘制图像
# #     plt.figure(figsize=(14, 8))
# #     colors = plt.cm.tab20(np.linspace(0, 1, len(class_stats)))
# #
# #     for idx, label in enumerate(class_stats):
# #         stats = class_stats[label]
# #         # 绘制95%置信椭圆
# #         ellipse = plt.matplotlib.patches.Ellipse(
# #             xy=stats['mean'],
# #             width=2 * stats['std'][0],
# #             height=2 * stats['std'][1],
# #             angle=0,
# #             color=colors[idx],
# #             alpha=0.2
# #         )
# #         plt.gca().add_patch(ellipse)
# #
# #         # 标注均值点
# #         plt.scatter(stats['mean'][0], stats['mean'][1],
# #                     color=colors[idx],
# #                     edgecolor='black',
# #                     s=100,
# #                     label=f"{gesture_names[label]} (n={stats['count']})")
# #
# #     # 装饰图表
# #     plt.xlabel('Principal Component 1', fontsize=12)
# #     plt.ylabel('Principal Component 2', fontsize=12)
# #     plt.title(f'Self-Supervised Feature Distribution ({args.dataset})\nEllipses show 95% confidence regions',
# #               fontsize=14)
# #     plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
# #     plt.grid(alpha=0.3)
# #
# #     # 保存到模型目录
# #     viz_path = os.path.join(args.save_folder, 'ssl_feature_viz.png')
# #     plt.savefig(viz_path, dpi=300, bbox_inches='tight')
# #     print(f"=> Visualization saved to {viz_path}")
# #     plt.show()
# #
# #
# #
# #
# #
# #
# #

import os
import argparse
import time
import random
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from torch.utils.tensorboard import SummaryWriter

from dataset.HAR_dataset import HARDataset
from utils.logger import initialize_logger, record_result
from configs import args, dict_to_markdown
from tqdm import tqdm, trange
from models.DS_SCAN import DS_SCAN as DS_SCAN_model
from sklearn.decomposition import PCA  # New import
import matplotlib.pyplot as plt


use_cuda = torch.cuda.is_available()
device = torch.device('cuda' if use_cuda else 'cpu')

def set_seed(seed, use_cuda=True):
    # fix seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

def get_model(n_feat, n_cls):
    if args.seed:
        set_seed(args.seed, use_cuda)

    if args.lambda_ssl > 0:
        proj_dim = args.proj_dim
    else:
        proj_dim = 0

    model = DS_SCAN_model(n_feat // 2, n_cls, proj_dim).to(device)
    if args.load_model != '':
        pre_enc = {k: v for k, v in torch.load(args.load_model).items() if k.split('.')[0] != 'classifier'}
        model.load_state_dict(pre_enc, strict=False)

    optimizer = optim.Adam(params=model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    return model, optimizer, scheduler


def compute_contrastive_loss(logits, batch_size):
    """
    Compute enhanced contrastive loss
    logits: [B, 3B] similarity matrix
    """
    device = logits.device

    # Create positive sample mask
    pos_mask = torch.zeros_like(logits, dtype=torch.bool)
    pos_mask[:, :batch_size] = torch.eye(batch_size, dtype=torch.bool, device=device)

    # Compute contrastive loss
    log_prob = F.log_softmax(logits, dim=1)
    loss = - (log_prob[pos_mask].mean())

    # Regularization term to prevent overfitting
    logits_neg = logits.masked_fill(pos_mask, -float('inf'))
    reg_loss = torch.logsumexp(logits_neg, dim=1).mean()

    return loss + 0.1 * reg_loss  # Total loss = contrastive loss + regularization


def train():
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              drop_last=False, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=True,
                            drop_last=False, num_workers=args.num_workers, pin_memory=True)

    # Ensure save directory exists
    os.makedirs(args.save_folder, exist_ok=True)

    model, optimizer, scheduler = get_model(n_feat, n_cls)
    best_f1 = 0.0
    best_epoch = 0
    writer = SummaryWriter(args.save_folder + '/run')

    # Initialize result file
    result = open(os.path.join(args.save_folder, 'result'), 'w+')

    print("==> training...")
    for epoch in trange(args.epochs, desc='Training_epoch'):
        model.train()
        total_loss = 0.0
        cls_gt, cls_pred = [], []
        ssl_gt, ssl_pred = [], []

        for idx, (data, label) in enumerate(train_loader):
            data, label = data.to(device).float(), label.to(device).long()
            batch_size = data.size(0)

            # Split sensor data
            n_device = data.shape[1] // 6
            accel_x = data[:, :3 * n_device, :]
            gyro_x = data[:, 3 * n_device:, :]

            # Forward pass
            ssl_logits, cls_output = model(accel_x, gyro_x)

            # Compute SSL accuracy (without external functions)
            _, ssl_predicted = torch.max(ssl_logits, 1)
            ssl_gt.extend(torch.arange(batch_size, device=device))
            ssl_pred.extend(ssl_predicted)

            # Compute contrastive loss
            ssl_loss = F.cross_entropy(ssl_logits, torch.arange(batch_size, device=device))

            # Classification loss
            cls_loss = F.cross_entropy(cls_output, label)

            # Total loss
            loss = args.lambda_ssl * ssl_loss + args.lambda_cls * cls_loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            # Record metrics
            total_loss += loss.item() * batch_size
            _, predicted = torch.max(cls_output, 1)
            cls_gt.append(label.cpu())
            cls_pred.append(predicted.cpu())

        # === Compute training metrics ===
        # Classification accuracy
        cls_gt = torch.cat(cls_gt).numpy()
        cls_pred = torch.cat(cls_pred).numpy()
        acc_train = (cls_pred == cls_gt).mean() * 100
        f1_train = f1_score(cls_gt, cls_pred, average='weighted')

        # SSL accuracy
        ssl_gt = torch.stack(ssl_gt).cpu().numpy()
        ssl_pred = torch.stack(ssl_pred).cpu().numpy()
        acc_train2 = (ssl_pred == ssl_gt).mean() * 100

        # === Log results ===
        epoch_loss = total_loss / len(train_set)
        logger.info('Epoch: [{}/{}] - loss:{:.4f}, train acc: {:.2f}%, train F1: {:.4f} | ssl acc: {:.2f}%'
                    .format(epoch, args.epochs, epoch_loss, acc_train, f1_train, acc_train2))

        writer.add_scalar('Train/Accuracy_cls', acc_train, epoch)
        writer.add_scalar('Train/F1_cls', f1_train, epoch)
        writer.add_scalar('Train/Accuracy_ssl', acc_train2, epoch)
        writer.add_scalar('Train/Loss', epoch_loss, epoch)

        # === Validation ===
        model.eval()
        val_gt, val_pred = [], []
        with torch.no_grad():
            for data, label in val_loader:
                data = data.to(device).float()
                n_device = data.shape[1] // 6
                accel_x = data[:, :3 * n_device, :]
                gyro_x = data[:, 3 * n_device:, :]

                _, cls_output = model(accel_x, gyro_x)
                _, predicted = torch.max(cls_output, 1)
                val_gt.append(label.cpu())
                val_pred.append(predicted.cpu())

        val_gt = torch.cat(val_gt).numpy()
        val_pred = torch.cat(val_pred).numpy()
        acc_test = (val_pred == val_gt).mean() * 100
        f1_test = f1_score(val_gt, val_pred, average='weighted')

        # === Save model ===
        if f1_test > best_f1 or epoch == 0:  # Force save first epoch
            best_f1 = f1_test
            best_acc = acc_test
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(args.save_folder, 'best.pth'))
            c_mat = confusion_matrix(val_gt, val_pred)

            if epoch == 0:
                print('==> Initial model saved at epoch 0')

        # Periodic save
        if args.pretrain and epoch % 50 == 0:
            torch.save(model.state_dict(), os.path.join(args.save_folder, f'epoch{epoch}.pth'))

        # Update learning rate
        if not args.pretrain:
            scheduler.step()

    # === Final processing ===
    torch.save(model.state_dict(), os.path.join(args.save_folder, 'final.pth'))
    print('Done')
    print('Best performance achieved at epoch {}, best acc: {:.2f}%, best F1: {:.4f}'.format(
        best_epoch, best_acc, best_f1))
    print('Confusion Matrix:')
    print(c_mat)

    # Record results
    record_result(result, best_epoch, best_acc, best_f1, c_mat)
    writer.close()


def evaluate(model, eval_loader, epoch, is_test=True, mode='best'):
    # Load model checkpoint
    if is_test:
        model_path = os.path.join(args.save_folder, f'{mode}.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {model_path} not found!")
        model.load_state_dict(torch.load(model_path))

    model.eval()
    gt, pred = [], []

    with torch.no_grad():
        for data, label in eval_loader:
            data = data.to(device).float()
            n_device = data.shape[1] // 6
            accel_x = data[:, :3 * n_device, :]
            gyro_x = data[:, 3 * n_device:, :]

            _, cls_output = model(accel_x, gyro_x)
            _, predicted = torch.max(cls_output, 1)
            gt.append(label.cpu())
            pred.append(predicted.cpu())

    gt = torch.cat(gt).numpy()
    pred = torch.cat(pred).numpy()

    acc = (pred == gt).mean() * 100
    f1 = f1_score(gt, pred, average='weighted')

    logger.info('=> test acc: {:.2f}%, test F1: {:.4f}'.format(acc, f1))
    return acc, f1

# def train():
#     train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=False,
#                               num_workers=args.num_workers, pin_memory=True)
#     val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=True, drop_last=False,
#                               num_workers=args.num_workers, pin_memory=True)
#
#     model, optimizer, scheduler = get_model(n_feat, n_cls)
#
#     n_device = n_feat // 6 # (accel, gyro) * (x, y, z)
#
#     criterion_cls = nn.CrossEntropyLoss()
#     best_f1 = 0.0
#     best_epoch = 0
#
#     # logging
#     #loss_csv = open(os.path.join(args.save_folder, 'loss.csv'), 'w+')
#     result = open(os.path.join(args.save_folder, 'result'), 'w+')
#
#     print("==> training...")
    # for epoch in trange(args.epochs, desc='Training_epoch'):
    #     model.train()
    #     total_num, total_loss = 0, 0
    #     ssl_gt, ssl_pred, cls_gt, cls_pred = [], [], [], []
    #     for idx, (data, label) in enumerate(train_loader):
    #         data, label = data.to(device).float(), label.to(device).long()
    #
    #         accel_x = data[:, :3 * n_device, :]
    #         gyro_x = data[:, 3 * n_device:, :]
    #         ssl_output, cls_output = model(accel_x, gyro_x)
    #         ssl_label = torch.arange(ssl_output.size(0)).to(device)
    #
    #         ssl_loss = (criterion_cls(ssl_output, ssl_label) + criterion_cls(ssl_output.T, ssl_label)) / 2
    #         cls_loss = criterion_cls(cls_output, label)
    #         loss = ssl_loss * args.lambda_ssl + cls_loss * args.lambda_cls


    #         optimizer.zero_grad()
    #         loss.backward()
    #         optimizer.step()
    #
    #         total_loss = total_loss + loss.item() * len(label)
    #         _, ssl_predicted = torch.max(ssl_output, 1)
    #         _, cls_predicted = torch.max(cls_output, 1)
    #         ssl_gt.append(ssl_label)
    #         ssl_pred.append(ssl_predicted)
    #         cls_gt.append(label)
    #         cls_pred.append(cls_predicted)
    #         total_num = total_num + len(label)
    #         if idx % 20 == 0:
    #             print('Epoch: [{}/{}], Batch: [{}] - loss:{:.4f}, temperature:{:.4f}'.format(epoch, args.epochs, idx + 1, loss.item(), float(model.temperature.data)))
    #
    #     if not args.pretrain:
    #         scheduler.step()
    #     total_loss = total_loss / total_num
    #     label = torch.cat(cls_gt).cpu().detach().numpy()
    #     predicted = torch.cat(cls_pred).cpu().detach().numpy()
    #     acc_train = (predicted == label).sum() * 100.0 / total_num
    #     f1_train = f1_score(label, predicted, average='weighted')
    #     label2 = torch.cat(ssl_gt).cpu().detach().numpy()
    #     predicted2 = torch.cat(ssl_pred).cpu().detach().numpy()
    #     acc_train2 = (predicted2 == label2).sum() * 100.0 / len(label2)
    #     logger.info('Epoch: [{}/{}] - loss:{:.4f}, train acc: {:.2f}%, train F1: {:.4f} | ssl acc: {:.2f}%'.format(epoch, args.epochs, total_loss / len(train_set), acc_train, f1_train, acc_train2))
    #
    #     writer.add_scalar('Train/Accuracy_cls', acc_train, epoch)
    #     writer.add_scalar('Train/F1_cls', f1_train, epoch)
    #     writer.add_scalar('Train/Accuracy_ssl', acc_train2, epoch)
    #     writer.add_scalar('Train/Loss', total_loss, epoch)
    #     acc_test, f1_test = evaluate(model, val_loader, epoch, is_test=False)
    #     if args.pretrain and epoch % 50 == 0:
    #         torch.save(model.state_dict(), os.path.join(args.save_folder, f'epoch{epoch}.pth'))
    #
    #     if f1_test > best_f1:
    #         best_f1 = f1_test
    #         best_acc = acc_test
    #         best_epoch = epoch
    #         torch.save(model.state_dict(), os.path.join(args.save_folder, 'best.pth'))
    #         # calculate confusion matrix
    #         c_mat = confusion_matrix(label, predicted)
    #
    # # save final model
    # torch.save(model.state_dict(), os.path.join(args.save_folder, 'final.pth'))
    # print('Done')
    # print('Best performance achieved at epoch {}, best acc: {:.2f}%, best F1: {:.4f}'.format(best_epoch, best_acc, best_f1))
    # print(c_mat)
    # record_result(result, best_epoch, best_acc, best_f1, c_mat)
    # writer.close()

# def evaluate(model, eval_loader, epoch, is_test=True, mode='best'):
#     # Validation
#     if is_test:
#         model.load_state_dict(torch.load(os.path.join(args.save_folder, mode + '.pth')), strict=False)
#     model.eval()
#
#     criterion_cls = nn.CrossEntropyLoss()
#     n_device = n_feat // 6 # (accel, gyro) * (x, y, z)
#
#     total_num, ssl_total_loss, cls_total_loss = 0, 0, 0
#     ssl_gt, ssl_pred, cls_gt, cls_pred = [], [], [], []
#     with torch.no_grad():
#         for idx, (data, label) in enumerate(eval_loader):
#             data, label = data.to(device).float(), label.to(device).long()
#
#             accel_x = data[:, :3 * n_device, :]
#             gyro_x = data[:, 3 * n_device:, :]
#             ssl_output, cls_output = model(accel_x, gyro_x)
#             ssl_label = torch.arange(ssl_output.size(0)).to(device)
#
#             ssl_loss = (criterion_cls(ssl_output, ssl_label) + criterion_cls(ssl_output.T, ssl_label)) / 2
#             cls_loss = criterion_cls(cls_output, label)
#             ssl_total_loss = ssl_total_loss + ssl_loss * len(label)
#             cls_total_loss = cls_total_loss + cls_loss * len(label)
#
#             _, ssl_predicted = torch.max(ssl_output, 1)
#             _, cls_predicted = torch.max(cls_output, 1)
#             ssl_gt.append(ssl_label)
#             ssl_pred.append(ssl_predicted)
#             cls_gt.append(label)
#             cls_pred.append(cls_predicted)
#             total_num = total_num + len(label)
#
#     ssl_total_loss = ssl_total_loss / total_num
#     cls_total_loss = cls_total_loss / total_num
#     label = torch.cat(cls_gt).cpu().detach().numpy()
#     predicted = torch.cat(cls_pred).cpu().detach().numpy()
#     acc_test = (predicted == label).sum() * 100.0 / total_num
#     f1_test = f1_score(label, predicted, average='weighted')
#     label2 = torch.cat(ssl_gt).cpu().detach().numpy()
#     predicted2 = torch.cat(ssl_pred).cpu().detach().numpy()
#     acc_test2 = (predicted2 == label2).sum() * 100.0 / len(label2)
#
#     if is_test:
#         print('=> test acc: {:.2f}%, test F1: {:.4f} / ssl acc: {:.2f}%'.format(acc_test, f1_test, acc_test2))
#         logger.info('=> test acc: {:.2f}%, test F1: {:.4f} / ssl acc: {:.2f}%'.format(acc_test, f1_test, acc_test2))
#         c_mat = confusion_matrix(label, predicted)
#         result = open(os.path.join(args.save_folder, 'result'), 'a+')
#         record_result(result, epoch, acc_test, f1_test, c_mat)
#
#     else:
#         logger.info('=> val acc (cls): {:.2f}%, val F1 (cls): {:.4f} / val acc (ssl): {:.2f}%'.format(acc_test, f1_test, acc_test2))
#         logger.info('=> cls_loss: {:.4f} / ssl_loss: {:.4f}'.format(cls_total_loss, ssl_total_loss))
#         # save loss
#         writer.add_scalar('Validation/Accuracy_cls', acc_test, epoch)
#         writer.add_scalar('Validation/F1_cls', f1_test, epoch)
#         writer.add_scalar('Validation/Accuracy_ssl', acc_test2, epoch)
#         writer.add_scalar('Validation/Loss_cls', cls_total_loss, epoch)
#         writer.add_scalar('Validation/Loss_ssl', ssl_total_loss, epoch)
#
#     return acc_test, f1_test

if __name__ == "__main__":
    print(dict_to_markdown(vars(args)))

    # get set
    train_set = HARDataset(dataset=args.dataset, split='train', window_width=args.window_width, clean=args.no_clean, include_null=args.no_null, use_portion=args.train_portion)
    val_set = HARDataset(dataset=args.dataset, split='val', window_width=args.window_width, clean=args.no_clean, include_null=args.no_null)
    test_set = HARDataset(dataset=args.dataset, split='test', window_width=args.window_width, clean=args.no_clean, include_null=args.no_null)
    if args.normalize:
        train_set.normalize(train_set.mean, train_set.std)
        val_set.normalize(train_set.mean, train_set.std)
        test_set.normalize(train_set.mean, train_set.std)

    n_feat = train_set.feat_dim
    n_cls = train_set.n_actions

    args.save_folder = os.path.join(args.model_path, args.dataset, 'DS_SCAN', args.trial)
    #if not args.no_clean:
    #    args.save_folder = os.path.join(args.model_path, args.dataset + '_Xclean', 'CAGE', args.trial)
    if not os.path.isdir(args.save_folder):
        os.makedirs(args.save_folder)

    # logging
    log_dir = os.path.join(args.save_folder, 'train.log')
    logger = initialize_logger(log_dir)
    writer = SummaryWriter(args.save_folder + '/run')

    #train
    train()

    # test
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=True, drop_last=False,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=True, drop_last=False,
                              num_workers=args.num_workers, pin_memory=True)
    model, _, _ = get_model(n_feat, n_cls)
    evaluate(model, test_loader, -1, mode='best')
    evaluate(model, test_loader, -2, mode='final')
    evaluate(model, val_loader, -3, mode='final')


    print("\n==> Final Evaluation <==")
    test_loader = DataLoader(test_set, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    # Test best model
    print("Testing best model:")
    model, _, _ = get_model(n_feat, n_cls)
    evaluate(model, test_loader, mode='best')

    # Test final model
    print("\nTesting final model:")
    evaluate(model, test_loader, mode='final')


# ============== Enhanced Scatter Plot Visualization ==============
    ##### SSL Feature Visualization (Optimized Scatter Plot Version) #####
    # Reload best model
    model.load_state_dict(torch.load(os.path.join(args.save_folder, 'best.pth')))
    model.eval()

    gesture_names = {
        0: 'SWIPE_RIGHT', 1: 'SWIPE_LEFT', 2: 'SWIPE_UP', 3: 'SWIPE_DOWN',
        4: 'SWIPE_UPRIGHT', 5: 'SWIPE_UPLEFT', 6: 'SWIPE_DOWNRIGHT', 7: 'SWIPE_DOWNLEFT',
        8: 'POKE_RIGHT', 9: 'POKE_LEFT', 10: 'POKE_UP', 11: 'POKE_DOWN',
        12: 'V_SHAPE', 13: 'X_SHAPE', 14: 'CIR_HOR_CLK', 15: 'CIR_HOR_CCLK',
        16: 'CIR_VER_CLK', 17: 'CIR_VER_CCLK', 18: 'TWIST_CLK', 19: 'TWIST_CCLK'
    }

# Define feature extraction function (unchanged)
    def extract_ssl_features(model, dataloader):
        all_features = []
        all_labels = []
        with torch.no_grad():
            for data, labels in tqdm(dataloader):
                data = data.to(device).float()
                n_device = data.shape[1] // 6  # Automatically calculate device count
                accel = data[:, :3 * n_device, :]
                gyro = data[:, 3 * n_device:, :]
                ssl_features, _ = model(accel, gyro)  # Key: extract SSL features
                all_features.append(ssl_features.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        return np.concatenate(all_features), np.concatenate(all_labels)


    # Extract test set features (unchanged)
    test_loader_viz = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    ssl_features, labels = extract_ssl_features(model, test_loader_viz)

    # PCA dimensionality reduction (unchanged)
    pca = PCA(n_components=2)
    features_2d = pca.fit_transform(ssl_features)

    # Create color mapping with transparency
    cmap = plt.cm.tab20
    color_list = [cmap(i % 20) for i in range(len(gesture_names))]

    plt.figure(figsize=(16, 10))

    # Plot scatter points (loop by class)
    for label in np.unique(labels):
        mask = labels == label
        if sum(mask) < 1: continue

        # Scatter point parameter settings
        plt.scatter(
            features_2d[mask, 0],
            features_2d[mask, 1],
            c=[color_list[label]],  # Class color
            alpha=0.4,  # Transparency controls overlap visibility
            s=30,  # Point size
            edgecolor='none',
            label=gesture_names[label]
        )

        # Annotate class centers (with sample count)
        center = np.median(features_2d[mask], axis=0)
        count = sum(mask)
        plt.text(
            center[0], center[1],
            f'{gesture_names[label]}\n(n={count})',
            fontsize=8,
            ha='center',
            va='center',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2')
        )

    # Add statistical reference lines
    plt.axhline(0, color='gray', linestyle='--', alpha=0.3)
    plt.axvline(0, color='gray', linestyle='--', alpha=0.3)

    # Decorate chart
    plt.xlabel('Principal Component 1', fontsize=12, labelpad=10)
    plt.ylabel('Principal Component 2', fontsize=12, labelpad=10)
    plt.title(f'SSL Feature Space Visualization ({args.dataset})\n2D PCA Projection with Class Distribution',
              fontsize=14, pad=20)

    # Optimize legend (show major classes)
    handles, labels = plt.gca().get_legend_handles_labels()
    unique_labels = dict(zip(labels, handles))
    plt.legend(unique_labels.values(), unique_labels.keys(),
               bbox_to_anchor=(1.05, 1),
               loc='upper left',
               frameon=True,
               framealpha=0.9,
               title="Gesture Classes")

    plt.grid(alpha=0.2)
    plt.tight_layout()

    # Save image
    viz_path = os.path.join(args.save_folder, 'ssl_feature_scatter.png')
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    print(f"=> Scatter visualization saved to {viz_path}")
    plt.show()
# #
# # ============== 新增可视化代码块 ==============
#     ##### SSL特征可视化（新增部分） #####
#     # 重新加载最佳模型（确保使用最佳参数）
#     model.load_state_dict(torch.load(os.path.join(args.save_folder, 'best.pth')))
#     model.eval()
#
#     gesture_names = {
#         0: 'SWIPE_RIGHT', 1: 'SWIPE_LEFT', 2: 'SWIPE_UP', 3: 'SWIPE_DOWN',
#         4: 'SWIPE_UPRIGHT', 5: 'SWIPE_UPLEFT', 6: 'SWIPE_DOWNRIGHT', 7: 'SWIPE_DOWNLEFT',
#         8: 'POKE_RIGHT', 9: 'POKE_LEFT', 10: 'POKE_UP', 11: 'POKE_DOWN',
#         12: 'V_SHAPE', 13: 'X_SHAPE', 14: 'CIR_HOR_CLK', 15: 'CIR_HOR_CCLK',
#         16: 'CIR_VER_CLK', 17: 'CIR_VER_CCLK', 18: 'TWIST_CLK', 19: 'TWIST_CCLK'
#     }
#
#
#     # 定义特征提取函数
#     def extract_ssl_features(model, dataloader):
#         all_features = []
#         all_labels = []
#         with torch.no_grad():
#             for data, labels in tqdm(dataloader):
#                 data = data.to(device).float()
#                 n_device = data.shape[1] // 6  # 自动计算设备数
#                 accel = data[:, :3 * n_device, :]
#                 gyro = data[:, 3 * n_device:, :]
#                 ssl_features, _ = model(accel, gyro)  # 关键：提取SSL特征
#                 all_features.append(ssl_features.cpu().numpy())
#                 all_labels.append(labels.cpu().numpy())
#         return np.concatenate(all_features), np.concatenate(all_labels)
#
#
#     # 提取测试集特征
#     test_loader_viz = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)  # 注意shuffle=False
#     ssl_features, labels = extract_ssl_features(model, test_loader_viz)
#
#     # PCA降维
#     pca = PCA(n_components=2)
#     features_2d = pca.fit_transform(ssl_features)
#
#     # 计算统计量
#     class_stats = {}
#     for label in np.unique(labels):
#         mask = labels == label
#         if sum(mask) < 2: continue  # 跳过样本不足的类别
#         class_features = features_2d[mask]
#         class_stats[label] = {
#             'mean': np.mean(class_features, axis=0),
#             'std': np.std(class_features, axis=0),
#             'count': sum(mask)
#         }
#
#     # 绘制图像
#     plt.figure(figsize=(14, 8))
#     colors = plt.cm.tab20(np.linspace(0, 1, len(class_stats)))
#
#     for idx, label in enumerate(class_stats):
#         stats = class_stats[label]
#         # 绘制95%置信椭圆
#         ellipse = plt.matplotlib.patches.Ellipse(
#             xy=stats['mean'],
#             width=2 * stats['std'][0],
#             height=2 * stats['std'][1],
#             angle=0,
#             color=colors[idx],
#             alpha=0.2
#         )
#         plt.gca().add_patch(ellipse)
#
#         # 标注均值点
#         plt.scatter(stats['mean'][0], stats['mean'][1],
#                     color=colors[idx],
#                     edgecolor='black',
#                     s=100,
#                     label=f"{gesture_names[label]} (n={stats['count']})")
#
#     # 装饰图表
#     plt.xlabel('Principal Component 1', fontsize=12)
#     plt.ylabel('Principal Component 2', fontsize=12)
#     plt.title(f'Self-Supervised Feature Distribution ({args.dataset})\nEllipses show 95% confidence regions',
#               fontsize=14)
#     plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
#     plt.grid(alpha=0.3)
#
#     # 保存到模型目录
#     viz_path = os.path.join(args.save_folder, 'ssl_feature_viz.png')
#     plt.savefig(viz_path, dpi=300, bbox_inches='tight')
#     print(f"=> Visualization saved to {viz_path}")
#     plt.show()
#
#
#
#
#
#
#
#
#
