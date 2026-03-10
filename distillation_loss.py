import torch
import torch.nn as nn
import torch.nn.functional as F
import math

"""
Distillation Loss Functions for FlickCD Model

This module contains all loss functions used in the distillation training process.

1. Hard Loss (硬损失 - 任务监督)
组成: BCEWithLogitsLoss + DiceLoss
计算: 对3个尺度的学生模型输出掩码分别计算BCE和Dice损失，然后求和并除以3
作用: 确保学生模型能正确预测ground truth

2. Relation Loss (关系损失 - 特征关联蒸馏)
组成: 使用DISTLoss.forward_relation()方法
计算: 对每个特征尺度计算学生和教师特征之间的关系损失，然后求和
作用: 蒸馏特征间的关联关系

3. Logit Loss (Logit损失 - 响应蒸馏)
组成: MSE损失在sigmoid概率上
计算: 对3个尺度分别计算学生和教师logits的MSE损失（先sigmoid转概率，再插值对齐尺寸）
作用: 让学生模仿教师的最终预测概率，减少背景噪声

4. DINO Loss (DINO损失 - 自蒸馏)
组成: 使用DINOLoss类
计算: 计算学生和教师DINO头的输出损失
作用: 自监督蒸馏，增强特征表示

5. VID (Variational Information Distillation): Implemented in VIDBlock class.
组成: 变分信息蒸馏，使用回归器预测教师特征，并学习方差参数。
计算: 0.5*log(var) + (t - mu(s))^2/(2*var)，其中mu(s)是学生特征的回归预测，var是学习到的方差。
作用: 通过变分方法蒸馏特征分布，增强学生模型的特征表示能力。

6. DIST (Distillation from Stronger Teacher): Implemented in DISTLoss class.
组成: 基于皮尔逊相关系数的特征蒸馏。
计算: 计算学生和教师特征的空间相关性和通道相关性，使用余弦相似度。
作用: 确保学生学习到教师的特征关联关系，提高模型的泛化能力。


"""

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, w_fg=0.7, w_bg=0.3):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.w_fg = w_fg
        self.w_bg = w_bg

    def forward(self, logits, targets):
        # logits: [B, 1, H, W], targets: [B, 1, H, W]
        preds = torch.sigmoid(logits)

        # 展平 保持Batch维度不变  [B, H*W]
        preds = preds.view(preds.size(0), -1)
        targets = targets.view(targets.size(0), -1).float()

        # 分支1：变化区域 Dice（提升变化区域响应）
        intersection_fg = (preds * targets).sum(1)
        union_fg = preds.sum(1) + targets.sum(1)
        dice_fg = (2. * intersection_fg + self.smooth) / (union_fg + self.smooth)
        loss_fg = 1 - dice_fg.mean()

        # 分支2：非变化区域 Dice（抑制背景误检，保持稳定非负）
        preds_bg = 1.0 - preds
        targets_bg = 1.0 - targets
        intersection_bg = (preds_bg * targets_bg).sum(1)
        union_bg = preds_bg.sum(1) + targets_bg.sum(1)
        dice_bg = (2. * intersection_bg + self.smooth) / (union_bg + self.smooth)
        loss_bg = 1 - dice_bg.mean()

        return (self.w_fg * loss_fg) + (self.w_bg * loss_bg)


def Cal_loss(output, target):
    loss_res = 0
    for res in output:
        loss_res += F.binary_cross_entropy(res, target)
    return loss_res


class VIDBlock(nn.Module):
    """
    Variational Information Distillation block used by the model.
    The forward method implements the negative log likelihood from the VID paper:
      0.5*log(var) + (t - mu(s))**2/(2*var)
    where mu(s) is a regressor predicting teacher features and var is a
    learned variance parameter.
    """
    def __init__(self, in_channels, out_channels, eps=1e-6):
        super(VIDBlock, self).__init__()
        self.eps = eps

        self.regressor = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )
        self.alpha = nn.Parameter(torch.zeros(1, out_channels, 1, 1))

    def forward(self, s_feat, t_feat, return_details=False):
        mu = self.regressor(s_feat)
        if mu.shape[-2:] != t_feat.shape[-2:]:
            mu = F.interpolate(mu, size=t_feat.shape[-2:], mode='bilinear', align_corners=False)
        var = F.softplus(self.alpha) + self.eps
        loss_log_var = 0.5 * torch.log(var)
        diff_sq = (t_feat - mu) ** 2
        loss_mse = diff_sq / (2.0 * var)
        loss = loss_log_var + loss_mse
        if return_details:
            return {
                'loss': loss.mean(),
                'mu': mu,
                'var': var,
                'diff_sq': diff_sq,
            }
        return loss.mean()


class DISTLoss(nn.Module):
    """
    Relation/distillation loss from the "Knowledge Distillation from A Stronger
    Teacher" paper.  Only the forward_relation method is used in this trainer,
    but the full implementation lives here for completeness.
    """
    def __init__(self, beta=1.0, gamma=1.0):
        super(DISTLoss, self).__init__()
        self.beta = beta
        self.gamma = gamma

    def forward_relation(self, s_feat, t_feat, return_details=False):
        B, C, H, W = s_feat.shape
        s_patch = F.adaptive_avg_pool2d(s_feat, (16, 16)).flatten(2).permute(0, 2, 1)
        t_patch = F.adaptive_avg_pool2d(t_feat, (16, 16)).flatten(2).permute(0, 2, 1)
        s_patch = F.normalize(s_patch, p=2, dim=-1)
        t_patch = F.normalize(t_patch, p=2, dim=-1)
        sim_s = torch.bmm(s_patch, s_patch.transpose(1, 2))
        sim_t = torch.bmm(t_patch, t_patch.transpose(1, 2))
        loss_rel = F.mse_loss(sim_s, sim_t)
        if return_details:
            return loss_rel, sim_s, sim_t
        return loss_rel

    def cosine_similarity(self, x, y, dim=-1):
        x_centered = x - x.mean(dim=dim, keepdim=True)
        y_centered = y - y.mean(dim=dim, keepdim=True)
        x_norm = F.normalize(x_centered, p=2, dim=dim, eps=1e-8)
        y_norm = F.normalize(y_centered, p=2, dim=dim, eps=1e-8)
        correlation = (x_norm * y_norm).sum(dim=dim)
        return correlation

    def forward(self, feat_s, feat_t):
        assert feat_s.shape == feat_t.shape, "Student and Teacher features must have the same shape."
        b, c, h, w = feat_s.shape
        flat_s = feat_s.view(b, c, -1)
        flat_t = feat_t.view(b, c, -1)
        spatial_corr = self.cosine_similarity(flat_s, flat_t, dim=2)
        loss_intra = 1.0 - spatial_corr.mean()
        channel_corr = self.cosine_similarity(flat_s, flat_t, dim=1)
        loss_inter = 1.0 - channel_corr.mean()
        total_loss = (self.beta * loss_inter) + (self.gamma * loss_intra)
        return total_loss


def dist_loss(s, t, epoch, warmup_epochs=5):
    """
    简单的 warm-up 式蒸馏损失
    前 warmup_epochs 轮使用纯 MSE，让学生先学会数值范围，避免噪声被放大。
    之后切换为归一化 MSE (Cosine)，让学生学习特征分布。
    """
    if epoch < warmup_epochs:
        # 【热身阶段】纯 MSE
        # 注意：RepViT 的特征数值可能比较小，MSE 可能会很小，
        # 如果发现 Loss 变成了 0.0000x，可以手动乘一个系数，比如 * 100
        return F.mse_loss(s, t) * 100.0
    else:
        # 【正式阶段】归一化 MSE (关注方向/纹理)
        s_norm = F.normalize(s, dim=1)
        t_norm = F.normalize(t, dim=1)
        return F.mse_loss(s_norm, t_norm)


def calculate_distill_loss(s_feats, t_feats, epoch, warmup_epochs=20):
    """
    计算多尺度特征蒸馏损失，支持 warm-up 策略
    
    Args:
        s_feats: 学生特征列表 [S1, S2, S3]
        t_feats: 教师特征列表 [T1, T2, T3]
        epoch: 当前轮次
        warmup_epochs: 热身轮次
        
    Returns:
        loss_distill: 加权的多尺度蒸馏损失
    """
    loss_distill = 0.0
    num_scales = len(s_feats)
    # 深层特征权重更大，或者你可以改成 [1,1,1]
    scale_weights = [0.2, 0.3, 0.5]

    for i in range(num_scales):
        s = s_feats[i]
        t = t_feats[i]

        if epoch < warmup_epochs:
            # 【阶段一：纯 MSE】学习强度 + 方向
            # 直接计算 MSE，不归一化。
            # 乘以一个系数（如 10 或 100）是因为特征图的值通常很小
            loss_layer = F.mse_loss(s, t) * 100.0
        else:
            # 【阶段二：归一化 MSE】精调方向
            s_norm = F.normalize(s, p=2, dim=1)
            t_norm = F.normalize(t, p=2, dim=1)
            loss_layer = F.mse_loss(s_norm, t_norm) * 10.0  # 归一化后值变小了，可能需要调整系数

        loss_distill += loss_layer * scale_weights[i]

    return loss_distill


def compute_soft_hard_losses(masks, s_feats_t1, s_feats_t2, t_feats_t1, t_feats_t2, gt, epoch, warmup_epochs=20):
    """
    计算 Soft Loss (特征蒸馏) 和 Hard Loss (任务监督)
    
    Args:
        masks: 解码器掩码输出列表 [mask1, mask2, mask3]
        s_feats_t1: T1时刻学生特征列表
        s_feats_t2: T2时刻学生特征列表
        t_feats_t1: T1时刻教师特征列表
        t_feats_t2: T2时刻教师特征列表
        gt: Ground truth标签 [B, 1, H, W]
        epoch: 当前轮次
        warmup_epochs: 热身轮次
        
    Returns:
        dict: {'soft': loss_soft, 'hard': loss_hard}
    """
    mse_loss_fn = torch.nn.MSELoss()
    bce_loss_fn = torch.nn.BCEWithLogitsLoss()
    dice_loss_fn = DiceLoss()
    
    # === 1. 计算 Multi-Scale Soft Loss ===
    loss_soft_val = 0.0
    num_scales = len(s_feats_t1)
    scale_weights = [0.2, 0.3, 0.5]
    
    for i in range(num_scales):
        # T1 时刻
        s_norm_t1 = F.normalize(s_feats_t1[i], p=2, dim=1, eps=1e-8)
        t_norm_t1 = F.normalize(t_feats_t1[i], p=2, dim=1, eps=1e-8)
        loss_layer_t1 = mse_loss_fn(s_norm_t1, t_norm_t1)
        
        # T2 时刻
        s_norm_t2 = F.normalize(s_feats_t2[i], p=2, dim=1, eps=1e-8)
        t_norm_t2 = F.normalize(t_feats_t2[i], p=2, dim=1, eps=1e-8)
        loss_layer_t2 = mse_loss_fn(s_norm_t2, t_norm_t2)
        
        # 累加当前尺度的 Loss
        loss_soft_val += (loss_layer_t1 + loss_layer_t2) * scale_weights[i]
    
    # 取平均并放大，保持量级
    loss_soft = (loss_soft_val / num_scales) * 100.0
    
    # === 2. 计算 Hard Loss (任务监督) ===
    # 对解码器输出的三个尺度掩码都计算 BCE + Dice，增强边界和小目标监督。
    loss_bce = 0.0
    loss_dice = 0.0
    for mask in masks:
        loss_bce += bce_loss_fn(mask, gt)
        loss_dice += dice_loss_fn(mask, gt)

    # 与同文件 compute_distillation_losses 保持一致：按尺度平均。
    loss_hard = (loss_bce + loss_dice) / 3.0
    return {
        'soft': loss_soft,
        'hard': loss_hard
    }


def compute_soft_hard_vid_losses_04(masks, s_feats, t_feats, gt, vid_blocks=None, vid_weight=1.0,
                                    scale_weights=(0.2, 0.3, 0.5)):
    """
    适配 train_distillation04 的统一损失计算：
    1) hard: BCE-only（3尺度平均）
    2) soft_base: 与 train_distillation03 一致的双时相多尺度归一化 MSE
        3) vid: 当前 VIDBlock 的变分蒸馏损失（双时相平均）
        4) soft: 兼容字段，默认定义为 soft_base + vid_weight * loss_vid

        说明：
        - 在当前 train_distillation04 训练脚本中，推荐使用
            total = alpha * soft_base + (1 - alpha) * hard + vid_weight * vid
            即在原 soft/hard 基础上，将 VID 作为独立项叠加。
        - 若仍想使用历史写法，也可直接读取本函数返回的 soft 字段。

    Args:
        masks: 学生解码器输出 [mask1, mask2, mask3]
        s_feats: 学生特征列表 [s_t1_l1..s_t1_l3, s_t2_l1..s_t2_l3]
        t_feats: 教师特征列表 [t_t1_l1..t_t1_l3, t_t2_l1..t_t2_l3]
        gt: [B, 1, H, W]
        vid_blocks: ModuleList[VIDBlock] 或 None
        vid_weight: 兼容 soft 字段时使用的 VID 权重（独立叠加时可在外部加权）
        scale_weights: soft_base 的尺度权重

    Returns:
        dict: {'hard', 'soft_base', 'vid', 'soft'}
    """
    bce_loss_fn = torch.nn.BCEWithLogitsLoss()
    mse_loss_fn = torch.nn.MSELoss()

    # Hard loss: BCE-only
    loss_bce = 0.0
    for m in masks:
        loss_bce += bce_loss_fn(m, gt)
    loss_hard = loss_bce / len(masks)

    # Soft base: same strategy as train_distillation03
    assert len(s_feats) == len(t_feats), "s_feats and t_feats must have same length"
    assert len(s_feats) % 2 == 0, "Expected paired T1/T2 features in s_feats"

    num_scales = len(s_feats) // 2
    if len(scale_weights) != num_scales:
        # Fallback to uniform weights if config mismatches feature scales.
        scale_weights = tuple([1.0 / num_scales] * num_scales)

    loss_soft_val = 0.0
    for i in range(num_scales):
        s_norm_t1 = F.normalize(s_feats[i], p=2, dim=1, eps=1e-8)
        t_norm_t1 = F.normalize(t_feats[i], p=2, dim=1, eps=1e-8)
        loss_layer_t1 = mse_loss_fn(s_norm_t1, t_norm_t1)

        s_norm_t2 = F.normalize(s_feats[i + num_scales], p=2, dim=1, eps=1e-8)
        t_norm_t2 = F.normalize(t_feats[i + num_scales], p=2, dim=1, eps=1e-8)
        loss_layer_t2 = mse_loss_fn(s_norm_t2, t_norm_t2)

        loss_soft_val += (loss_layer_t1 + loss_layer_t2) * scale_weights[i]

    loss_soft_base = (loss_soft_val / num_scales) * 100.0

    # VID loss
    loss_vid = torch.tensor(0.0, device=gt.device)
    if vid_blocks is not None and len(vid_blocks) > 0:
        num_vid_scales = min(len(vid_blocks), num_scales)
        for i in range(num_vid_scales):
            loss_vid = loss_vid + vid_blocks[i](s_feats[i], t_feats[i])
        for i in range(num_vid_scales):
            loss_vid = loss_vid + vid_blocks[i](s_feats[i + num_scales], t_feats[i + num_scales])
        loss_vid = loss_vid / (2 * num_vid_scales)

    loss_soft = loss_soft_base + vid_weight * loss_vid

    return {
        'hard': loss_hard,
        'soft_base': loss_soft_base,
        'vid': loss_vid,
        'soft': loss_soft,
    }



def compute_distillation_losses(masks, s_feats, t_feats, t_masks, gt, vid_blocks, dist_loss_fn, dino_loss_fn, use_dino, epoch, device):
    """
    Compute all distillation losses and return a dictionary.

    Args:
        masks: List of student masks [mask1, mask2, mask3]
        s_feats: List of student features [s1, s2, s3, s4, s5, s6] (T1 + T2)
        t_feats: List of teacher features [t1, t2, t3, t4, t5, t6] (T1 + T2)
        t_masks: List of teacher masks [t_mask1, t_mask2, t_mask3]
        gt: Ground truth [B, 1, H, W]
        vid_blocks: ModuleList of VIDBlock instances
        dist_loss_fn: DISTLoss instance
        dino_loss_fn: DINOLoss instance (optional)
        use_dino: Bool, whether to use DINO loss
        epoch: Current epoch for DINO
        device: Torch device

    Returns:
        dict: {'hard': loss_hard, 'relation': loss_relation, 'logit': loss_logit, 'dino': loss_dino, 'vid': loss_vid}
    """
    bce_loss_fn = torch.nn.BCEWithLogitsLoss()

    # 1. Hard Loss (BCE + Dice)
    loss_bce = 0.0
    loss_dice = 0.0
    dice_loss_fn = DiceLoss()
    for m in masks:
        loss_bce += bce_loss_fn(m, gt)
        loss_dice += dice_loss_fn(m, gt)
    loss_hard = (loss_bce + loss_dice) / 3.0

    # 2. Relation Loss (DIST)
    loss_relation = 0.0
    for i in range(len(s_feats)):
        loss_relation += dist_loss_fn.forward_relation(s_feats[i], t_feats[i])
    loss_relation = loss_relation / len(s_feats)  # Average over scales

    # 3. Logit Loss (Response Distillation)
    loss_logit = 0.0
    for i in range(3):
        s_logit = masks[i]
        t_logit = t_masks[i]
        if s_logit.shape[-2:] != t_logit.shape[-2:]:
            t_logit = F.interpolate(t_logit, size=s_logit.shape[-2:], mode='bilinear', align_corners=False)
        s_prob = torch.sigmoid(s_logit)
        t_prob = torch.sigmoid(t_logit)
        loss_logit += F.mse_loss(s_prob, t_prob)
    loss_logit = loss_logit / 3.0

    # 4. DINO Loss (Self-Distillation, optional)
    loss_dino = torch.tensor(0.0).to(device)
    if use_dino:
        # Assuming student_out and teacher_out are passed or computed elsewhere
        # For now, placeholder; in practice, need to get from outputs
        pass  # Will be handled in training loop

    # 5. VID Loss (Variational Information Distillation)
    loss_vid = 0.0
    num_scales = len(vid_blocks)
    # T1 features
    for i in range(num_scales):
        loss_vid += vid_blocks[i](s_feats[i], t_feats[i])
    # T2 features
    for i in range(num_scales):
        loss_vid += vid_blocks[i](s_feats[i + num_scales], t_feats[i + num_scales])
    loss_vid = loss_vid / (2 * num_scales)

    return {
        'hard': loss_hard,
        'relation': loss_relation,
        'logit': loss_logit,
        'dino': loss_dino,
        'vid': loss_vid,
        'dist': 0.0  # Placeholder for dist loss if needed
    }