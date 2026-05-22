import torch
import torch.nn as nn
import os
import argparse
from tqdm import tqdm
from models.resnet import resnet18, resnet50
import loaders


def extract_resnet_pure_sri(args):
    print(f"\n>>> [Phase 1] 启动纯净 SRI 掩码提取器 (ResNet 专版): {args.model.upper()} -> Classes {args.classes}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 动态加载模型 (增加兼容性容错)
    if args.model == 'resnet18':
        try:
            model = resnet18(num_classes=10)
        except TypeError:
            model = resnet18()
    elif args.model == 'resnet50':
        try:
            model = resnet50(num_classes=10)
        except TypeError:
            model = resnet50()
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False))
    model.to(device)
    model.eval()

    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')

    # 2. 捕获响应强度
    activations = {}
    hooks = []

    def get_hook(name):
        def hook(m, inp, out):
            if name not in activations: activations[name] = []
            activations[name].append(out.detach().mean(dim=[2, 3]))

        return hook

    # ResNet 特有的递归模块遍历
    conv_modules = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    for name, module in conv_modules:
        hooks.append(module.register_forward_hook(get_hook(name)))

    print(f"    [Step A] 运行前向传播收集专属类别的数据 SRI...")
    with torch.no_grad():
        # 这里用 100 个 batch，保证统计量足够稳定
        for i, batch in enumerate(tqdm(train_loader, total=100)):
            if i >= 100: break
            images, labels = batch[0].to(device), batch[1].to(device)
            mask = torch.zeros_like(labels, dtype=torch.bool)
            for tc in args.classes: mask |= (labels == tc)
            if mask.sum() == 0: continue
            _ = model(images[mask])

    for h in hooks: h.remove()

    # 3. 计算 SRI 得分并生成掩码图纸 (绝不修改原模型权重)
    print(f"    [Step B] 计算通道重要性得分 (生成图纸)...")
    sri_masks = {}
    for name, module in conv_modules:
        if name in activations:
            A_bar = torch.cat(activations[name], dim=0).mean(dim=0)
            mu, sigma = A_bar.mean(), A_bar.std() + 1e-5
            Z = (A_bar - mu) / sigma
            S = torch.sigmoid((Z - args.delta) / args.tau)

            # 将纯净的 [0, 1] 软得分保存下来，供下游的 Top-K 拦截器使用
            sri_masks[name] = S.cpu().numpy()

    # 4. 保存原始模型与图纸 (严格对接评估脚本的路径结构)
    os.makedirs(args.save_dir, exist_ok=True)

    # 保存原始权重
    ori_path = os.path.join(args.save_dir, "model_ori.pth")
    torch.save(model.state_dict(), ori_path)

    # 保存掩码图纸
    mask_path = os.path.join(args.save_dir, "sri_masks.pth")
    torch.save(sri_masks, mask_path)

    print(f"\n✅ [Phase 1 完毕] {args.model.upper()} 提取成功！")
    print(f"    📦 原始母体权重已保存至: {ori_path}")
    print(f"    🗺️ SRI 手术图纸已保存至: {mask_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--classes', type=int, nargs='+', required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--delta', type=float, default=0.5)
    parser.add_argument('--tau', type=float, default=0.1)
    args = parser.parse_args()
    extract_resnet_pure_sri(args)