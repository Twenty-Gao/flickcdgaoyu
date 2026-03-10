import numpy as np
import logging
import matplotlib.pyplot as plt
import torch
import numpy as np
import os
import seaborn as sns  # 如果没有安装，pip install seaborn，或者用 plt.imshow 替代


def visualize_vid_details(save_dir, batch_idx, epoch_id, scale_idx, vid_data):
    """可视化 VID 细节（mu / diff_sq / var）。"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # VID 数据 (取 Batch 中第 0 张图)
    mu = vid_data['mu'][0].detach().cpu().mean(dim=0).numpy()  # [H, W] (通道取平均)
    var = vid_data['var'].detach().cpu().squeeze().numpy()  # [C] (通道方差向量)
    diff = vid_data['diff_sq'][0].detach().cpu().mean(dim=0).numpy()  # [H, W] (空间误差)

    fig = plt.figure(figsize=(16, 4))
    plt.suptitle(f"VID Analysis - Batch {batch_idx} - Scale {scale_idx}", fontsize=14)

    # --- 图 1: VID 空间回归效果 (mu) ---
    ax1 = plt.subplot(2, 3, 1)
    im1 = ax1.imshow(mu, cmap='viridis')
    ax1.set_title(f"Student Regressed Feature (Mean)\n(VID mu)")
    plt.colorbar(im1, ax=ax1)

    # --- 图 2: VID 空间误差 (Diff) ---
    ax2 = plt.subplot(2, 3, 2)
    im2 = ax2.imshow(diff, cmap='inferno')
    ax2.set_title(f"Regression Error (Spatial)\n((t - mu)^2)")
    plt.colorbar(im2, ax=ax2)

    # --- 图 3: VID 通道方差 (Variance) ---
    ax3 = plt.subplot(2, 3, 3)
    # 你的 var 是 [1, C, 1, 1]，这里画成柱状图
    ax3.bar(range(len(var)), var, color='skyblue')
    ax3.set_title(f"Channel Uncertainty (Variance)\n(High bar = Ignore this channel)")
    ax3.set_xlabel("Channel Index")
    ax3.set_ylabel("Variance Value")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"vid_vis_e{epoch_id}_b{batch_idx}_s{scale_idx}.png"))
    plt.close()


def visualize_relation_details(save_dir, batch_idx, epoch_id, scale_idx, relation_data):
    """可视化 Relation 矩阵细节（sim_s / sim_t / diff）。"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    sim_s = relation_data['sim_s'][0].detach().cpu().numpy()
    sim_t = relation_data['sim_t'][0].detach().cpu().numpy()
    diff_rel = np.abs(sim_s - sim_t)

    fig = plt.figure(figsize=(15, 4))
    plt.suptitle(f"Relation Analysis - Batch {batch_idx} - Scale {scale_idx}", fontsize=14)

    ax1 = plt.subplot(1, 3, 1)
    sns.heatmap(sim_s, cmap='coolwarm', ax=ax1, cbar=True, vmin=-1, vmax=1)
    ax1.set_title("Student Relation")

    ax2 = plt.subplot(1, 3, 2)
    sns.heatmap(sim_t, cmap='coolwarm', ax=ax2, cbar=True, vmin=-1, vmax=1)
    ax2.set_title("Teacher Relation")

    ax3 = plt.subplot(1, 3, 3)
    sns.heatmap(diff_rel, cmap='Reds', ax=ax3, cbar=True)
    ax3.set_title("|Student - Teacher|")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"relation_vis_e{epoch_id}_b{batch_idx}_s{scale_idx}.png"))
    plt.close()


def visualize_distillation_details(save_dir, batch_idx, epoch_id, scale_idx, vid_data, relation_data):
    """兼容旧调用：同时输出 VID 与 Relation 两类图。"""
    visualize_vid_details(save_dir, batch_idx, epoch_id, scale_idx, vid_data)
    visualize_relation_details(save_dir, batch_idx, epoch_id, scale_idx, relation_data)


def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])


    fh = logging.FileHandler(filename, "a")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger

class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2, dtype=np.longlong)

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int64') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class ** 2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def Pixel_F1_score(self):
        assert self.confusion_matrix.shape[0] == 2
        Rec = self.Pixel_Recall_Rate()
        Pre = self.Pixel_Precision_Rate()
        F1 = 2 * Rec * Pre / (Rec + Pre + 1e-8)
        return F1

    def Pixel_Accuracy(self):
        Acc = np.diag(self.confusion_matrix).sum() / (self.confusion_matrix.sum() + 1e-8)
        return Acc

    def Pixel_Recall_Rate(self):
        assert self.confusion_matrix.shape[0] == 2
        Rec = self.confusion_matrix[1, 1] / (self.confusion_matrix[1, 0] + self.confusion_matrix[1, 1] + 1e-8)
        return Rec

    def Pixel_Precision_Rate(self):
        assert self.confusion_matrix.shape[0] == 2
        Pre = self.confusion_matrix[1, 1] / (self.confusion_matrix[0, 1] + self.confusion_matrix[1, 1] + 1e-8)
        return Pre

    def Intersection_over_Union(self):
        IoU = self.confusion_matrix[1, 1] / (
            self.confusion_matrix[0, 1] + self.confusion_matrix[1, 0] + self.confusion_matrix[1, 1] + 1e-8)
        return IoU

    def Kappa_coefficient(self):
        num_total = np.sum(self.confusion_matrix)
        observed_accuracy = np.trace(self.confusion_matrix) / (num_total + 1e-8)
        expected_accuracy = np.sum(
            np.sum(self.confusion_matrix, axis=0) / (num_total + 1e-8) * np.sum(self.confusion_matrix, axis=1) / (num_total + 1e-8))

        # Calculate Cohen's kappa
        kappa = (observed_accuracy - expected_accuracy) / (1 - expected_accuracy + 1e-8)
        return kappa