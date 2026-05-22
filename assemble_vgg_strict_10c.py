import torch
import torch.nn as nn
import os
from models.vgg import vgg16_bn, vgg13_bn
from ssu_module_strict import LegoFullModelStrict

def split_features_into_4_stages(features_sequential):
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
    masks = torch.load(mask_path, map_location='cpu')
    for name, module in model.named_modules():
        if name in masks:
            mask_tensor = torch.tensor(masks[name], dtype=torch.float32).view(-1, 1, 1, 1)
            module.weight.data *= mask_tensor
            if module.bias is not None:
                module.bias.data *= mask_tensor.squeeze()
    return model

def assemble_strict():
    print("\n" + "=" * 50)
    print(">>> 🧩 [严格模式 Phase 2] 启动异构融合拼装流水线 (5+5类版本)")
    print("=" * 50)

    vgg16_ori = './output/vgg16_cifar10_5c_a/models/model_ori.pth'
    vgg16_mask = './output/vgg16_cifar10_5c_a/models/sri_masks.pth'

    vgg13_ori = './output/vgg13_cifar10_5c_b/models/model_ori.pth'
    vgg13_mask = './output/vgg13_cifar10_5c_b/models/sri_masks.pth'

    m16 = vgg16_bn(num_classes=10)
    m16.load_state_dict(torch.load(vgg16_ori, map_location='cpu'))

    m13 = vgg13_bn(num_classes=10)
    m13.load_state_dict(torch.load(vgg13_ori, map_location='cpu'))

    m16 = apply_sri_mask_to_weights(m16, vgg16_mask)
    m13 = apply_sri_mask_to_weights(m13, vgg13_mask)

    blocks_16 = split_features_into_4_stages(m16.features)
    blocks_13 = split_features_into_4_stages(m13.features)

    strict_model = LegoFullModelStrict(raw_blocks_a=blocks_16, raw_blocks_b=blocks_13, num_classes=10)

    os.makedirs('./output', exist_ok=True)
    save_path = './output/lego_assembled_vgg_strict_10c_NEW.pth'
    torch.save(strict_model, save_path)
    print(f"\n✅ [大功告成] 虚拟规范空间模型已组装完毕！保存至: {save_path}\n")

if __name__ == "__main__":
    assemble_strict()