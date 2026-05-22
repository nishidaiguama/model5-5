import torch
import torch.nn as nn
import os
import argparse
from tqdm import tqdm
import loaders
# 🚨 换回标准的 MobileNet V2 躯壳
from torchvision.models import mobilenet_v2


def extract_mobilenet_pure_sri(args):
    print(f"\n>>> [Phase 1] 启动纯净 SRI 掩码提取器 (MobileNetV2 专属架构感知版) -> Classes {args.classes}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = mobilenet_v2(num_classes=10)

    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False))
        print("    [加载] 成功加载 MobileNetV2 母体权重。")
    else:
        print(f"    ⚠️ 警告：找不到 {args.checkpoint}")
        return

    model.to(device)
    model.eval()

    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')

    activations = {}
    hooks = []

    def get_hook(name):
        def hook(m, inp, out):
            if name not in activations: activations[name] = []
            activations[name].append(out.detach().mean(dim=[2, 3]))

        return hook

    # 🚨 核心学术修复：依然保持“跳过 DW 层”的逻辑，完美保护 V2 架构
    conv_modules = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            if m.groups == m.in_channels and m.in_channels > 1:
                continue
            conv_modules.append((name, m))
            hooks.append(m.register_forward_hook(get_hook(name)))

    print(f"    [Step A] 运行前向传播收集专属类别 {args.classes} 的 SRI 数据 (跳过 DW 层)...")
    with torch.no_grad():
        for i, batch in enumerate(tqdm(train_loader, total=100)):
            if i >= 100: break
            images, labels = batch[0].to(device), batch[1].to(device)
            mask = torch.zeros_like(labels, dtype=torch.bool)
            for tc in args.classes: mask |= (labels == tc)
            if mask.sum() == 0: continue
            _ = model(images[mask])

    for h in hooks: h.remove()

    print(f"    [Step B] 计算通道重要性得分并应用宽容软掩码...")
    sri_masks = {}
    for name, module in conv_modules:
        if name in activations:
            A_bar = torch.cat(activations[name], dim=0).mean(dim=0)
            mu, sigma = A_bar.mean(), A_bar.std() + 1e-5
            Z = (A_bar - mu) / sigma
            S = torch.sigmoid((Z - args.delta) / args.tau)
            sri_masks[name] = S.cpu().numpy()

    os.makedirs(args.save_dir, exist_ok=True)

    # 将模型和图纸安全落盘
    ori_path = os.path.join(args.save_dir, "model_ori.pth")
    if os.path.abspath(args.checkpoint) != os.path.abspath(ori_path):
        torch.save(model.state_dict(), ori_path)
    mask_path = os.path.join(args.save_dir, "sri_masks.pth")
    torch.save(sri_masks, mask_path)

    print(f"\n✅ [Phase 1 完毕] MobileNetV2 完美提取成功！")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', type=int, nargs='+', required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--delta', type=float, default=0.0)
    parser.add_argument('--tau', type=float, default=0.5)
    args = parser.parse_args()
    extract_mobilenet_pure_sri(args)