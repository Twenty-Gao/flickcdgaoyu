import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
("  生成教师模型的特征图和结果图"
"这个是教师模型的推理脚本，加载训练好的教师权重，对单张图像进行推理，并可视化原图、GT、预测结果，"
"以及教师模型的中间特征图（通过叠加热力图的方式展示）。"
"主要功能包括："
"1. 加载教师模型权重并切换到推理模式（融合 BN 层）。"
"2. 对输入图像进行预处理（调整大小、归一化）。"
"3. 执行推理，获取预测掩码和中间特征。"
"4. 生成包含原图、GT、预测结果、以及特征叠加图的综合可视化。"
"5. 额外导出 UCM 差异特征的数值矩阵、热力图，以及叠加在原图上的可视化结果。"
"请确保根据你的项目结构调整模型导入路径，并正确设置权重文件和数据路径。"
)
# --- 1. 导入模型组件 ---
# 请确保这些路径与你的项目结构一致
from model.encoder_distillation03 import repvit_m0
from model.decoder_distillation03 import EnhancedDiffModule, Decoder


# --- 2. 定义教师推理模型类 ---
class FlickCD_Teacher_Inference(nn.Module):
    def __init__(self, window_size=(4, 8, 8), stride=(4, 8, 8)):
        super(FlickCD_Teacher_Inference, self).__init__()
        # 实例化教师 Backbone
        self.backbone = repvit_m0()
        self.dim = 80
        self.ucm = EnhancedDiffModule([40, 80, 160], self.dim)
        self.decoder = Decoder(self.dim, window_size, stride)

    def forward(self, t1, t2, return_features=False, return_attn=False):
        # 提取 Stage 特征
        s1_feats = list(self.backbone(t1))
        s2_feats = list(self.backbone(t2))

        # 提取 UCM 差异增强特征 (Scale 0, 1, 2)
        if return_attn:
            u1, u2, u3, attn_maps = self.ucm(
                s1_feats[0], s1_feats[1], s1_feats[2],
                s2_feats[0], s2_feats[1], s2_feats[2],
                return_attn=True
            )
        else:
            u1, u2, u3 = self.ucm(s1_feats[0], s1_feats[1], s1_feats[2],
                                  s2_feats[0], s2_feats[1], s2_feats[2])

        # 解码得到预测图
        mask1, mask2, mask3 = self.decoder(u1, u2, u3)
        mask1_up = F.interpolate(mask1, scale_factor=4, mode='bilinear')
        pred = torch.sigmoid(mask1_up)

        if return_features:
            # 返回预测图、Backbone特征、以及UCM差异特征
            if return_attn:
                return pred, (s1_feats, s2_feats), (u1, u2, u3), attn_maps
            return pred, (s1_feats, s2_feats), (u1, u2, u3)

        return pred


def tensor_to_rgb_img(t, mean=[0.406, 0.456, 0.485], std=[0.225, 0.224, 0.229]):
    """还原归一化后的 tensor 为 RGB 图像 (numpy)"""
    img = t[0].detach().cpu()
    for c in range(3):
        img[c] = img[c] * std[c] + mean[c]
    img = torch.clamp(img, 0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def create_overlay(feature_tensor, background_img, alpha=0.5):
    """
    将下采样的特征图生成热力图，并叠加在背景图上
    :param feature_tensor: [1, C, h, w] 维度的特征
    :param background_img: [H, W, 3] 维度的 numpy 图像
    :param alpha: 透明度 (0-1)，越大热力图越明显
    """
    # 1. 压缩通道：取平均值或最大值 (这里推荐 mean)
    feat = feature_tensor[0].detach().cpu().max(dim=0)[0].numpy()

    # 2. 归一化到 0-255
    feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
    feat_8bit = np.uint8(255 * feat)
    feat_8bit = cv2.GaussianBlur(feat_8bit, (3, 3), 0)
    # 3. 生成彩色伪彩色图 (Jet 颜色表)
    heatmap = cv2.applyColorMap(feat_8bit, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # 4. 关键：将下采样的热力图缩放至背景图尺寸
    heatmap_resized = cv2.resize(heatmap, (background_img.shape[1], background_img.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)

    # 5. 叠加融合
    overlay = cv2.addWeighted(background_img, 1 - alpha, heatmap_resized, alpha, 0)
    return overlay


def ucm_to_2d_map(feature_tensor, reduce_mode='max'):
    """Convert [1, C, H, W] UCM feature to normalized 2D map in [0, 1]."""
    feat = feature_tensor[0].detach().cpu()
    if reduce_mode == 'mean':
        feat_2d = feat.mean(dim=0).numpy()
    else:
        feat_2d = feat.max(dim=0)[0].numpy()

    feat_min, feat_max = feat_2d.min(), feat_2d.max()
    feat_norm = (feat_2d - feat_min) / (feat_max - feat_min + 1e-8)
    return feat_2d, feat_norm


def save_ucm_outputs(ucm_tensor, t1_tensor, t2_tensor, save_dir, img_id, reduce_mode='max'):
    """Save teacher UCM as raw numbers, text matrix, heatmap, and overlays with original images."""
    os.makedirs(save_dir, exist_ok=True)

    # Original images (denormalized)
    img_t1_rgb = tensor_to_rgb_img(t1_tensor)
    img_t2_rgb = tensor_to_rgb_img(t2_tensor)
    Image.fromarray(img_t1_rgb).save(os.path.join(save_dir, f"{img_id}_original_t1.png"))
    Image.fromarray(img_t2_rgb).save(os.path.join(save_dir, f"{img_id}_original_t2.png"))

    # UCM raw tensor and reduced 2D matrix
    ucm_chw = ucm_tensor[0].detach().cpu().numpy()  # [C, H, W]
    np.save(os.path.join(save_dir, f"{img_id}_ucm_s0_chw.npy"), ucm_chw)

    ucm_2d_raw, ucm_2d_norm = ucm_to_2d_map(ucm_tensor, reduce_mode=reduce_mode)
    np.save(os.path.join(save_dir, f"{img_id}_ucm_s0_2d_raw.npy"), ucm_2d_raw)
    np.save(os.path.join(save_dir, f"{img_id}_ucm_s0_2d_norm.npy"), ucm_2d_norm)

    # Human-readable matrix text (may be large)
    np.savetxt(
        os.path.join(save_dir, f"{img_id}_ucm_s0_2d_raw.txt"),
        ucm_2d_raw,
        fmt='%.6f'
    )

    # Standalone heatmap image
    heat_8 = np.uint8(255 * ucm_2d_norm)
    heat_color = cv2.applyColorMap(heat_8, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(save_dir, f"{img_id}_ucm_s0_heatmap.png"), heat_color)

    # Overlay on original images
    heat_rgb = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
    heat_t1 = cv2.resize(heat_rgb, (img_t1_rgb.shape[1], img_t1_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat_t2 = cv2.resize(heat_rgb, (img_t2_rgb.shape[1], img_t2_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    overlay_t1 = cv2.addWeighted(img_t1_rgb, 0.5, heat_t1, 0.5, 0)
    overlay_t2 = cv2.addWeighted(img_t2_rgb, 0.5, heat_t2, 0.5, 0)
    Image.fromarray(overlay_t1).save(os.path.join(save_dir, f"{img_id}_ucm_s0_overlay_t1.png"))
    Image.fromarray(overlay_t2).save(os.path.join(save_dir, f"{img_id}_ucm_s0_overlay_t2.png"))

    print(f"Saved UCM numeric and heatmap outputs to: {save_dir}")


def save_pre_ucm_feature_2d(feature_tensor, save_dir, img_id, tag, reduce_mode='max'):
    """Save pre-UCM backbone feature as 2D numeric matrices (raw + normalized)."""
    os.makedirs(save_dir, exist_ok=True)

    feat_chw = feature_tensor[0].detach().cpu().numpy()  # [C, H, W]
    np.save(os.path.join(save_dir, f"{img_id}_{tag}_chw.npy"), feat_chw)

    feat_2d_raw, feat_2d_norm = ucm_to_2d_map(feature_tensor, reduce_mode=reduce_mode)
    np.save(os.path.join(save_dir, f"{img_id}_{tag}_2d_raw.npy"), feat_2d_raw)
    np.save(os.path.join(save_dir, f"{img_id}_{tag}_2d_norm.npy"), feat_2d_norm)
    np.savetxt(os.path.join(save_dir, f"{img_id}_{tag}_2d_raw.txt"), feat_2d_raw, fmt='%.6f')
    np.savetxt(os.path.join(save_dir, f"{img_id}_{tag}_2d_norm.txt"), feat_2d_norm, fmt='%.6f')


def save_gdattention_heatmap(attn_2d_tensor, save_dir, img_id, tag):
    """Save a GDattention map as raw/normalized arrays and heatmap image."""
    os.makedirs(save_dir, exist_ok=True)
    arr = attn_2d_tensor[0].detach().cpu().numpy()
    arr_min, arr_max = arr.min(), arr.max()
    arr_norm = (arr - arr_min) / (arr_max - arr_min + 1e-8)

    np.save(os.path.join(save_dir, f"{img_id}_{tag}_raw.npy"), arr)
    np.save(os.path.join(save_dir, f"{img_id}_{tag}_norm.npy"), arr_norm)
    np.savetxt(os.path.join(save_dir, f"{img_id}_{tag}_raw.txt"), arr, fmt='%.6f')

    heat_8 = np.uint8(255 * arr_norm)
    heat = cv2.applyColorMap(heat_8, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(save_dir, f"{img_id}_{tag}_heatmap.png"), heat)


# --- 4. 修改核心可视化函数：改用叠加显示 ---
def plot_seven_results(t1_tensor, t2_tensor, gt_np, final_mask_np, stage_t1, stage_t2, ucm_s0, save_path):
    fig, axes = plt.subplots(2, 4, figsize=(24, 11))

    # 提取原图背景
    img_t1_rgb = tensor_to_rgb_img(t1_tensor)
    img_t2_rgb = tensor_to_rgb_img(t2_tensor)

    # 第一行：基础展示
    axes[0, 0].imshow(img_t1_rgb)
    axes[0, 0].set_title("Original T1", fontsize=15)

    axes[0, 1].imshow(img_t2_rgb)
    axes[0, 1].set_title("Original T2", fontsize=15)

    axes[0, 2].imshow(gt_np, cmap='gray')
    axes[0, 2].set_title("Ground Truth", fontsize=15)

    axes[0, 3].imshow(final_mask_np, cmap='gray')
    axes[0, 3].set_title("Teacher Predicted Mask", fontsize=15)

    # 第二行：特征叠加展示 (解决下采样看不清的问题)
    # 叠加 T1 的 Backbone 特征
    axes[1, 0].imshow(create_overlay(stage_t1, img_t1_rgb, alpha=1))
    axes[1, 0].set_title("T1 Feature Overlay (S0)", fontsize=15)

    # 叠加 T2 的 Backbone 特征
    axes[1, 1].imshow(create_overlay(stage_t2, img_t2_rgb, alpha=1))
    axes[1, 1].set_title("T2 Feature Overlay (S0)", fontsize=15)

    # 叠加 UCM 差异特征 (最核心：看模型对“变化”的敏感度)
    # 这里建议叠加在 T1 或 T2 上，方便对比变化位置
    axes[1, 2].imshow(create_overlay(ucm_s0, img_t1_rgb, alpha=1))
    axes[1, 2].set_title("UCM Diff Overlay (Scale 0)", fontsize=15)

    axes[1, 3].axis('off')  # 最后一个留空

    for ax in axes.ravel():
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Combined visualization saved to {save_path}")


def create_error_mask(pred_mask, gt_mask):
    """
    生成彩色误差分析图
    白色: TP (正确检测)
    红色: FN (漏检)
    青色: FP (误检)
    """
    h, w = pred_mask.shape
    error_map = np.zeros((h, w, 3), dtype=np.uint8)

    p = (pred_mask > 128).astype(np.uint8)
    g = (gt_mask > 128).astype(np.uint8)

    tp = (p == 1) & (g == 1)
    fn = (p == 0) & (g == 1)
    fp = (p == 1) & (g == 0)

    error_map[tp] = [255, 255, 255]  # 白色
    error_map[fn] = [255, 0, 0]  # 红色
    error_map[fp] = [0, 255, 255]  # 青色

    return error_map


def plot_eight_results(t1_tensor, t2_tensor, gt_np, final_mask_np, stage_t1, stage_t2, ucm_s0, save_path):
    # 变更为 2x4 布局，填满 8 个位置
    fig, axes = plt.subplots(2, 4, figsize=(24, 11))

    # 提取原图背景
    img_t1_rgb = tensor_to_rgb_img(t1_tensor)
    img_t2_rgb = tensor_to_rgb_img(t2_tensor)

    # --- 第一行 ---
    axes[0, 0].imshow(img_t1_rgb)
    axes[0, 0].set_title("Original T1", fontsize=15)

    axes[0, 1].imshow(img_t2_rgb)
    axes[0, 1].set_title("Original T2", fontsize=15)

    axes[0, 2].imshow(gt_np, cmap='gray')
    axes[0, 2].set_title("Ground Truth", fontsize=15)

    # 根据当前脚本判断是 Teacher 还是 Student 标题
    title_prefix = "Teacher" if "teacher" in save_path else "Student"
    axes[0, 3].imshow(final_mask_np, cmap='gray')
    axes[0, 3].set_title(f"{title_prefix} Predicted Mask", fontsize=15)

    # --- 第二行 ---
    # 叠加特征图展示
    axes[1, 0].imshow(create_overlay(stage_t1, img_t1_rgb, alpha=1))
    axes[1, 0].set_title("T1 Feature Overlay (S0)", fontsize=15)

    axes[1, 1].imshow(create_overlay(stage_t2, img_t2_rgb, alpha=1))
    axes[1, 1].set_title("T2 Feature Overlay (S0)", fontsize=15)

    axes[1, 2].imshow(create_overlay(ucm_s0, img_t1_rgb, alpha=1))
    axes[1, 2].set_title("UCM Diff Overlay (Scale 0)", fontsize=15)

    # 新增：第 8 张图 - 误差分析图
    error_analysis_map = create_error_mask(final_mask_np, gt_np)
    axes[1, 3].imshow(error_analysis_map)
    axes[1, 3].set_title("Error Analysis (Paper Style)", fontsize=15)

    for ax in axes.ravel():
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Eight-panel visualization saved to {save_path}")


# --- 5. 推理主逻辑 ---
def run_teacher_inference():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 权重路径：根据你的描述，这里存放的是 backbone/ucm/decoder 结构的权重
    model_path = './model/best_model.pth'
    save_dir = "result_image/inference_teacher"
    os.makedirs(save_dir, exist_ok=True)

    # 数据路径
    img_id = "10198"
    # img_t1_path = f'/home/workstation/Dataset/LEVIR-CD+/test/T1/{img_id}.png'
    # img_t2_path = f'/home/workstation/Dataset/LEVIR-CD+/test/T2/{img_id}.png'
    # img_gt_path = f'/home/workstation/Dataset/LEVIR-CD+/test/GT/{img_id}.png'
    img_t1_path = f'./datasets/LEVIR-CD+/test/T1/{img_id}.png'
    img_t2_path = f'./datasets/LEVIR-CD+/test/T2/{img_id}.png'
    img_gt_path = f'./datasets/LEVIR-CD+/test/GT/{img_id}.png'
    # 1. 初始化模型
    model = FlickCD_Teacher_Inference().to(device)

    # 2. 加载权重 (修正后的逻辑)
    if os.path.exists(model_path):
        print(f"Loading weights from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

        # 直接清理前缀，不再寻找 'teacher_'
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace('module.', '')  # 移除 DataParallel 前缀
            new_state_dict[name] = v

        # 加载到模型中
        model.load_state_dict(new_state_dict, strict=True)
        print("Weights loaded successfully.")

        # 转换为推理模式（融合 BN 层等）
        if hasattr(model.backbone, 'switch_to_deploy'):
            model.backbone.switch_to_deploy()
    else:
        print(f"Error: No weight found at {model_path}")
        return

    model.eval()

    # 3. 图像预处理
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.406, 0.456, 0.485], std=[0.225, 0.224, 0.229])
    ])

    t1_tensor = transform(Image.open(img_t1_path).convert('RGB')).unsqueeze(0).to(device)
    t2_tensor = transform(Image.open(img_t2_path).convert('RGB')).unsqueeze(0).to(device)

    if os.path.exists(img_gt_path):
        gt_np = np.array(Image.open(img_gt_path).convert('L').resize((256, 256)))
    else:
        gt_np = np.zeros((256, 256), dtype=np.uint8)

    # 4. 执行推理并获取特征
    print("Running teacher inference...")
    with torch.no_grad():
        pred_mask, (s1_fs, s2_fs), (u_fs), attn_maps = model(
            t1_tensor, t2_tensor, return_features=True, return_attn=True
        )

    # 5. 结果处理与绘图
    final_mask_np = (pred_mask.squeeze().cpu().numpy() > 0.5).astype('uint8') * 255

    # 提取第 0 阶段的特征
    stage_t1_s0 = s1_fs[0]
    stage_t2_s0 = s2_fs[0]
    ucm_diff_s0 = u_fs[0]

    # 调用新函数
    plot_eight_results(
        t1_tensor, t2_tensor, gt_np, final_mask_np,
        stage_t1_s0, stage_t2_s0, ucm_diff_s0,
        os.path.join(save_dir, f"results_with_error_{img_id}.png")
    )

    # 额外导出：UCM 数字矩阵、热力图、原图
    save_ucm_outputs(
        ucm_tensor=ucm_diff_s0,
        t1_tensor=t1_tensor,
        t2_tensor=t2_tensor,
        save_dir=save_dir,
        img_id=img_id,
        reduce_mode='max'
    )

    # 额外导出：UCM 计算差值之前的 T1/T2 特征二维矩阵 (Scale 0)
    save_pre_ucm_feature_2d(
        feature_tensor=stage_t1_s0,
        save_dir=save_dir,
        img_id=img_id,
        tag='t1_pre_ucm_s0',
        reduce_mode='max'
    )
    save_pre_ucm_feature_2d(
        feature_tensor=stage_t2_s0,
        save_dir=save_dir,
        img_id=img_id,
        tag='t2_pre_ucm_s0',
        reduce_mode='max'
    )

    # 导出 GDattention: sigmoid 前后的注意力热力图 (s0 对应 c2)
    save_gdattention_heatmap(attn_maps['s0']['pre_sigmoid'], save_dir, img_id, 'gdattn_s0_pre_sigmoid')
    save_gdattention_heatmap(attn_maps['s0']['post_sigmoid'], save_dir, img_id, 'gdattn_s0_post_sigmoid')
    save_gdattention_heatmap(attn_maps['s0']['q_map'], save_dir, img_id, 'gdattn_s0_q_map')
    save_gdattention_heatmap(attn_maps['s0']['k_map'], save_dir, img_id, 'gdattn_s0_k_map')
    print(f"Saved pre-UCM T1/T2 feature matrices to: {save_dir}")
    print(f"Saved GDattention pre/post-sigmoid and Q/K heatmaps to: {save_dir}")
    print("红色为少判，青色为误判")

if __name__ == '__main__':
    run_teacher_inference()