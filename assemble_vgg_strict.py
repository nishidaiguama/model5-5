# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import os
from models.vgg import vgg16_bn, vgg13_bn
from ssu_module_exp1 import LegoFullModelStrict


def split_features_into_4_stages(features_sequential):
    """
    将连续的特征提取层物理切割为 4 个部分。
    依据技术路线，切割前必须先剥离原始模型最前端的 Stem。
    """
    layers = list(features_sequential.children())

    start_idx = 0
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Conv2d) and layer.in_channels != 3:
            start_idx = i
            break

    valid_layers = layers[start_idx:]
    total_layers = len(valid_layers)

    chunk_size = total_layers // 4
    blocks = []
    for i in range(4):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < 3 else total_layers
        blocks.append(nn.Sequential(*valid_layers[start:end]))

    return blocks


def apply_sri_mask_to_weights(model, mask_path):
    """
    核心手术台：将 SRI 软掩码物理固化到卷积核权重中，真正生成残缺子模型
    """
    masks = torch.load(mask_path, map_location='cpu', weights_only=False)
    for name, module in model.named_modules():
        if name in masks:
            mask_tensor = torch.tensor(masks[name], dtype=torch.float32).view(-1, 1, 1, 1)
            module.weight.data *= mask_tensor
            if module.bias is not None:
                module.bias.data *= mask_tensor.squeeze()
    return model


def assemble_strict():
    print("\n" + "=" * 50)
    print(">>> [严格模式 Phase 2] 启动异构融合拼装流水线")
    print("=" * 50)

    vgg16_ori = './output/vgg16_cifar10/models/model_ori.pth'
    vgg16_mask = './output/vgg16_cifar10/models/sri_masks.pth'

    vgg13_ori = './output/vgg13_cifar10/models/model_ori.pth'
    vgg13_mask = './output/vgg13_cifar10/models/sri_masks.pth'

    if not os.path.exists(vgg16_ori) or not os.path.exists(vgg16_mask):
        print("❌ 找不到 VGG16 权重或图纸，请确认路径！")
        return

    print(">>> [准备] 加载 VGG-16 和 VGG-13 母体架构...")
    m16 = vgg16_bn(num_classes=10)
    m16.load_state_dict(torch.load(vgg16_ori, map_location='cpu', weights_only=False))

    m13 = vgg13_bn(num_classes=10)
    m13.load_state_dict(torch.load(vgg13_ori, map_location='cpu', weights_only=False))

    print(">>> [物理截断] 正在将 SRI 软掩码固化至神经元权重中...")
    m16 = apply_sri_mask_to_weights(m16, vgg16_mask)
    m13 = apply_sri_mask_to_weights(m13, vgg13_mask)

    print(">>> [剥离与分块] 正在剥离原始入口，映射到 4 个通用 Stage...")
    blocks_16 = split_features_into_4_stages(m16.features)
    blocks_13 = split_features_into_4_stages(m13.features)

    print(">>> [SSU 封装] 正在包裹 Phi_in 与 Phi_out 适配器，构建特征塑形空间...")
    strict_model = LegoFullModelStrict(raw_blocks_a=blocks_16, raw_blocks_b=blocks_13, num_classes=4)

    os.makedirs('./output', exist_ok=True)
    save_path = './output/lego_assembled_vgg_strict_NEW.pth'
    torch.save(strict_model, save_path)
    print(f"\n✅ [大功告成] 虚拟规范空间模型已组装完毕！保存至：{save_path}\n")


if __name__ == "__main__":
    assemble_strict()
