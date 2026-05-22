import torch
import torch.nn as nn
import os
import numpy as np
from tqdm import tqdm
import loaders
from models.vgg import vgg16_bn, vgg13_bn


def extract_sri_masks(model_name, model_fn, target_classes, ori_model_path, save_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> 🧬 开始对 {model_name} 执行 Phase 1: SRI 掩码图纸绘制")

    if not os.path.exists(ori_model_path):
        print(f"    ❌ 找不到母体权重: {ori_model_path}，无法提取！")
        return

    os.makedirs(os.path.join(save_dir, 'models'), exist_ok=True)
    mask_save_path = os.path.join(save_dir, 'models', 'sri_masks.pth')

    model = model_fn(num_classes=10)
    model.load_state_dict(torch.load(ori_model_path, map_location=device))
    model.to(device)
    model.eval()

    activations = {}

    def get_activation(name):
        def hook(model, input, output):
            spatial_mean = output.abs().mean(dim=[0, 2, 3]).detach()
            if name not in activations:
                activations[name] = spatial_mean
            else:
                activations[name] += spatial_mean

        return hook

    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(get_activation(name)))

    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')
    sample_count = 0

    print(f"    [刺激] 正在使用目标任务 {target_classes} 的数据刺激网络...")
    with torch.no_grad():
        for batch in tqdm(train_loader, desc=f"{model_name} 响应强度测绘"):
            inputs, labels = batch[0].to(device), batch[1].to(device)

            mask = torch.zeros_like(labels, dtype=torch.bool)
            for c in target_classes:
                mask |= (labels == c)
            if mask.sum() == 0: continue

            inputs = inputs[mask]
            outputs = model(inputs)
            sample_count += inputs.size(0)

    for handle in handles:
        handle.remove()

    print(f"    [运算] 正在计算 Z-Score 与 Sigmoid 软掩码 (激活样本数: {sample_count})...")
    sri_masks = {}

    # 💥 核心修改点：放宽阈值，保留更多原始特征结构以应对困难样本
    delta = 0.4
    tau = 0.1

    for name, act in activations.items():
        act = act / sample_count
        mu = act.mean()
        sigma = act.std()
        z_score = (act - mu) / (sigma + 1e-5)
        z_score_np = z_score.cpu().numpy()
        soft_mask = 1 / (1 + np.exp(-(z_score_np - delta) / tau))
        sri_masks[name] = soft_mask

    torch.save(sri_masks, mask_save_path)
    print(f"    ✅ 手术图纸已生成！保存至: {mask_save_path}")


if __name__ == '__main__':
    # 请确保这两个原始模型路径是你本地真实存在的
    vgg16_ori_path = './output/vgg16_cifar10/models/model_ori.pth'
    vgg13_ori_path = './output/vgg13_cifar10/models/model_ori.pth'

    extract_sri_masks('VGG-16', vgg16_bn, [0, 1, 2, 3, 4], vgg16_ori_path, './output/vgg16_cifar10_5c_a')
    extract_sri_masks('VGG-13', vgg13_bn, [5, 6, 7, 8, 9], vgg13_ori_path, './output/vgg13_cifar10_5c_b')