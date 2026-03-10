import os
import csv
import argparse
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

import Transforms as myTransforms
from loadData import makeDataset
from model.decoder import FlickCD
'''
这个代码的功能是根据每张测试图像的预测结果和GT，计算F1、IoU等指标，
并找出表现最差的前K个测试样本。对于这些样本，会保存一个包含T1、T2、GT和Pred的4格面板图像，
以及一个CSV和TXT文件记录它们的指标详情。
'''

def get_window_stride(data_name):
    if data_name in ['SYSU', 'CDD']:
        return (8, 8, 16), (4, 4, 8)
    if data_name == 'WHU':
        return (4, 4, 8), (4, 4, 8)
    if data_name == 'LEVIR+':
        return (4, 8, 8), (4, 8, 8)
    # Fallback to LEVIR+ setting.
    return (4, 8, 8), (4, 8, 8)


def denorm_to_uint8(img_tensor, mean, std):
    # img_tensor: [3, H, W]
    x = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    x = x * std_arr + mean_arr
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def calc_metrics(pred_bin, gt_bin):
    # pred_bin, gt_bin: [H, W], {0,1}
    tp = int(((pred_bin == 1) & (gt_bin == 1)).sum())
    fp = int(((pred_bin == 1) & (gt_bin == 0)).sum())
    fn = int(((pred_bin == 0) & (gt_bin == 1)).sum())
    tn = int(((pred_bin == 0) & (gt_bin == 0)).sum())

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    oa = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'oa': oa,
    }


def save_case_panel(save_path, t1_rgb, t2_rgb, gt_bin, pred_bin, title):
    gt_vis = (gt_bin * 255).astype(np.uint8)
    pred_vis = (pred_bin * 255).astype(np.uint8)

    gt_vis = cv2.cvtColor(gt_vis, cv2.COLOR_GRAY2BGR)
    pred_vis = cv2.cvtColor(pred_vis, cv2.COLOR_GRAY2BGR)

    panel_top = np.concatenate([t1_rgb, t2_rgb], axis=1)
    panel_bottom = np.concatenate([gt_vis, pred_vis], axis=1)
    panel = np.concatenate([panel_top, panel_bottom], axis=0)

    # Put a compact title line on top-left.
    cv2.putText(panel, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(save_path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description='Find worst test images by per-image metrics')
    parser.add_argument('--model_path', type=str, default='./best_model.pth')
    parser.add_argument('--data_name', type=str, default='LEVIR+')
    parser.add_argument('--test_dataset_path', type=str, default='./dataset/LEVIR-CD+/test')
    parser.add_argument('--test_list_path', type=str, default='./dataset/LEVIR-CD+/test.txt')
    parser.add_argument('--input_size', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--save_dir', type=str, default='./result/worst_cases')
    parser.add_argument('--ignore_empty_gt', action='store_true', default=False,
                        help='Ignore samples whose GT has no changed pixels')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    window_size, stride = get_window_stride(args.data_name)

    model = FlickCD(window_size, stride, load_pretrained=False).to(device)
    state_dict = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    mean_6 = [0.406, 0.456, 0.485, 0.406, 0.456, 0.485]
    std_6 = [0.225, 0.224, 0.229, 0.225, 0.224, 0.229]
    mean_3 = [0.406, 0.456, 0.485]
    std_3 = [0.225, 0.224, 0.229]

    val_transform = myTransforms.Compose([
        myTransforms.Normalize(mean=mean_6, std=std_6),
        myTransforms.Scale(args.input_size, args.input_size),
        myTransforms.ToTensor(),
    ])

    with open(args.test_list_path, 'r') as f:
        test_name_list = [x.strip() for x in f.readlines() if x.strip()]

    test_dataset = makeDataset(args.test_dataset_path, test_name_list, val_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=8, drop_last=False)

    results = []

    with torch.no_grad():
        for pre_img, post_img, gt, data_idx in test_loader:
            pre_img = pre_img.to(device).float()
            post_img = post_img.to(device).float()
            gt = gt.to(device).float()

            output, _, _ = model(pre_img, post_img)
            pred = (output > 0.5).long().squeeze(1)  # [B, H, W]
            gt_bin = (gt > 0.5).long()

            bsz = pre_img.shape[0]
            for i in range(bsz):
                pred_np = pred[i].cpu().numpy().astype(np.uint8)
                gt_np = gt_bin[i].cpu().numpy().astype(np.uint8)

                if args.ignore_empty_gt and gt_np.sum() == 0:
                    continue

                m = calc_metrics(pred_np, gt_np)

                # NOTE: ToTensor applies image[:, :, ::-1] on 6-channel concatenated input,
                # which reverses temporal halves. For visualization, swap back to true T1/T2.
                t1_rgb = denorm_to_uint8(post_img[i], mean_3, std_3)
                t2_rgb = denorm_to_uint8(pre_img[i], mean_3, std_3)

                results.append({
                    'name': data_idx[i],
                    'pred': pred_np,
                    'gt': gt_np,
                    't1': t1_rgb,
                    't2': t2_rgb,
                    **m,
                })

    # Worst first: low F1, then low IoU.
    results.sort(key=lambda x: (x['f1'], x['iou']))
    worst = results[:args.topk]

    csv_path = os.path.join(args.save_dir, 'worst_cases_topk.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rank', 'name', 'f1', 'iou', 'precision', 'recall', 'oa', 'tp', 'fp', 'fn', 'tn'])
        for r, item in enumerate(worst, start=1):
            writer.writerow([
                r,
                item['name'],
                f"{item['f1']:.6f}",
                f"{item['iou']:.6f}",
                f"{item['precision']:.6f}",
                f"{item['recall']:.6f}",
                f"{item['oa']:.6f}",
                item['tp'], item['fp'], item['fn'], item['tn']
            ])

    txt_path = os.path.join(args.save_dir, 'worst_cases_topk.txt')
    with open(txt_path, 'w') as f:
        for r, item in enumerate(worst, start=1):
            line = (
                f"#{r:02d} {item['name']} | F1={item['f1']:.4f} IoU={item['iou']:.4f} "
                f"P={item['precision']:.4f} R={item['recall']:.4f} OA={item['oa']:.4f} "
                f"TP={item['tp']} FP={item['fp']} FN={item['fn']} TN={item['tn']}"
            )
            f.write(line + '\n')

    for r, item in enumerate(worst, start=1):
        stem = os.path.splitext(item['name'].replace('/', '_'))[0]
        panel_name = f"rank{r:02d}_{stem}.png"
        panel_path = os.path.join(args.save_dir, panel_name)
        title = f"#{r} {item['name']} F1={item['f1']:.4f} IoU={item['iou']:.4f}"
        save_case_panel(panel_path, item['t1'], item['t2'], item['gt'], item['pred'], title)

    print(f"Saved worst-{args.topk} results to: {args.save_dir}")
    print(f"List: {txt_path}")
    print(f"CSV : {csv_path}")


if __name__ == '__main__':
    main()
