import torch
import torch.nn as nn
import os

# 导入跨流派的架构
from models.resnet import resnet50
from torchvision.models import mobilenet_v2
from ssu_module_exp3 import LegoFullModelStrict


def get_sri_filtered_weights(model, masks, keep_ratio):
    """
    物理脱钩：将被切除的通道权重真实清零，保留的通道放大（能量补偿）
    """
    print(f"    [🔍 物理脱钩] 正在应用 Top-{int(keep_ratio * 100)}% 筛选与能量补偿...")
    device = next(model.parameters()).device

    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) and name in masks:
                mask_tensor = torch.tensor(masks[name], dtype=torch.float32).to(device)

                # 确定保留阈�?
                k = max(1, int(len(mask_tensor) * keep_ratio))
                threshold = torch.topk(mask_tensor, k).values[-1]
                hard_mask = (mask_tensor >= threshold).float()

                # 计算能量补偿因子
                actual_keep = hard_mask.sum().item()
                scale_factor = len(hard_mask) / (actual_keep + 1e-8)

                # 物理修改权重
                weight_mask = hard_mask.view(-1, 1, 1, 1)
                module.weight.data *= (weight_mask * scale_factor)

                if module.bias is not None:
                    module.bias.data *= (hard_mask * scale_factor)
    return model


def assemble_cross_family():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> [Phase 2] 启动终极跨流派异构融�?(ResNet-50 + MobileNetV2)")
    print(f"    使用设备: {device}")

    # 🚨 绝对锁定：强制指向刚刚生成的高分 ResNet 和真�?MobileNet 图纸
    path_a = './output/resnet50_cifar10/models/model_ori.pth'
    mask_a = './output/resnet50_cifar10/models/sri_masks.pth'

    path_b = './output/mobilenetv2_cifar10/models/model_ori.pth'
    mask_b = './output/mobilenetv2_cifar10/models/sri_masks.pth'

    if not os.path.exists(path_b):
        print("�?找不到刚生成�?MobileNet 权重，请检查路径！")
        return

    print("    [Step A] 正在加载母体模型并注�?SRI 物理特征...")

    # 1. 组装重型护卫：ResNet-50 (95% 严苛筛�?
    model_a = resnet50(num_classes=10)
    model_a.load_state_dict(torch.load(path_a, map_location=device, weights_only=False))
    masks_a = torch.load(mask_a, map_location=device, weights_only=False)
    model_a = get_sri_filtered_weights(model_a.to(device), masks_a, keep_ratio=0.95)

    # 2. 组装轻量级刺客：MobileNetV2 (99% 宽容保护)
    model_b = mobilenet_v2(num_classes=10)
    model_b.load_state_dict(torch.load(path_b, map_location=device, weights_only=False))
    masks_b = torch.load(mask_b, map_location=device, weights_only=False)
    model_b = get_sri_filtered_weights(model_b.to(device), masks_b, keep_ratio=0.99)

    print("    [Step B] 执行解剖学级别的跨流�?Stage 插槽对齐...")
    # ResNet-50 天然分为 4 �?Layer
    blocks_a = [model_a.conv2_x, model_a.conv3_x, model_a.conv4_x, model_a.conv5_x]

    # MobileNetV2 的倒置残差模块强行按分辨率降采样点划分�?4 �?Stage
    blocks_b = [
        model_b.features[2:4],  # 对应 1/4 分辨�?
        model_b.features[4:7],  # 对应 1/8 分辨�?
        model_b.features[7:14],  # 对应 1/16 分辨�?
        model_b.features[14:18]  # 对应 1/32 分辨�?
    ]

    print("    [Step C] 实例�?Model-LEGO 跨流派终极架�?..")
    # 将两种截然不同的架构送入同一个虚拟规范空间进行封装！
    lego_model = LegoFullModelStrict(raw_blocks_a=blocks_a, raw_blocks_b=blocks_b, num_classes=4)
    lego_model.to(device)

    save_dir = './output'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'lego_assembled_cross_family.pth')
    torch.save(lego_model, save_path)

    print(f"\n>>> [Phase 2 完毕] 跨流派异构体已拼装完成！")
    print(f"    模型已保存至: {save_path}")
    print(f"    当前状态：ResNet-50 (95% 补偿) + MobileNetV2 (99% 补偿)")


if __name__ == '__main__':
    assemble_cross_family()