import torch
import torch.nn as nn
import os
import argparse
from tqdm import tqdm
from models.resnet import resnet18, resnet50
import loaders


def extract_resnet_pure_sri(args):
    print(f"\n>>> [Phase 1] 严格遵循《技术路线第一阶段》执行 SRI 任务感知解耦...")
    print(f"    目标模型: {args.model.upper()} | 目标任务类别: {args.classes}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 动态加载本地 CIFAR 优化版 ResNet 拓扑骨架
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
        raise ValueError(f"不支持的模型流派: {args.model}")

    # 加载预训练母体权重
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False))
        print(f"    [Base] 成功载入 {args.model.upper()} 预训练母体权重.")
    else:
        print(f"    ❌ 找不到预训练权重文件: {args.checkpoint}")
        return

    model.to(device)
    model.eval()

    # 加载 CIFAR-10 训练集用于激活强度统计
    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')

    # 2. 注册特征层钩子 (Hooks)
    activations = {}
    hooks = []

    def get_hook(name):
        def hook(m, inp, out):
            if name not in activations: activations[name] = []
            # 对应公式 2.2(1)：获取第 L 层特征图在空间维度上的平均响应
            activations[name].append(out.detach().mean(dim=[2, 3]))

        return hook

    # 遍历网络中所有卷积层结构单元
    conv_modules = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    for name, module in conv_modules:
        hooks.append(module.register_forward_hook(get_hook(name)))

    # ==========================================
    # 🎯 步骤 A：原始响应聚合 (Original Response Aggregation)
    # ==========================================
    print(f"    [步骤 A] 正在前向传播聚合特定任务样本的通道激活均值 \bar{{A}}...")
    with torch.no_grad():
        for i, batch in enumerate(tqdm(train_loader, total=100)):
            if i >= 100: break
            images, labels = batch[0].to(device), batch[1].to(device)

            # 构建专属任务类别的掩码标签筛选器
            mask = torch.zeros_like(labels, dtype=torch.bool)
            for tc in args.classes:
                mask |= (labels == tc)
            if mask.sum() == 0:
                continue

            _ = model(images[mask])

    # 释放钩子，防止内存泄漏
    for h in hooks: h.remove()

    # ==========================================
    # 🎯 步骤 B & C：层内统计标准化与非线性门控强度
    # ==========================================
    print(f"    [步骤 B & C] 计算 Z-Score 显著性得分，并应用 Sigmoid 转换为 SRI 软掩码...")

    # 在内存中直接对模型进行 SRI 手术重塑
    with torch.no_grad():
        for name, module in conv_modules:
            if name in activations:
                # 步骤 A 的均值聚合
                A_bar = torch.cat(activations[name], dim=0).mean(dim=0)

                # 步骤 B：层内统计标准化 (Z-Score)
                mu, sigma = A_bar.mean(), A_bar.std() + 1e-5
                Z = (A_bar - mu) / sigma

                # 步骤 C：非线性门控强度 (温度系数为 tau, 阈值为 delta)
                S = torch.sigmoid((Z - args.delta) / args.tau)

                # 💥 核心注入：将计算出的 [0, 1] 软掩码直接相乘到卷积核上，无损裁剪特征流形
                mask_tensor = S.view(-1, 1, 1, 1)
                module.weight.data *= mask_tensor

    # 3. 规范化落盘，严格对接组装脚本的路径和命名诉求
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, "model_disa.pth")

    # 🚨 注意：这里必须通过 torch.save 保存整个 model 对象，才能保留 .conv2_x 等特有属性
    torch.save(model, save_path)
    print(f"\n✅ [Phase 1 完毕] {args.model.upper()} 任务感知子模型独立塑形成功！")
    print(f"    💾 带有解耦灵魂的模型对象已保存至: {save_path}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="基于结构响应强度的子模型解耦器")
    parser.add_argument('--model', type=str, required=True, choices=['resnet18', 'resnet50'])
    parser.add_argument('--classes', type=int, nargs='+', required=True, help="该子模型负责的类别")
    parser.add_argument('--save_dir', type=str, required=True, help="保存目录")
    parser.add_argument('--checkpoint', type=str, required=True, help="预训练母体权重路径")
    parser.add_argument('--delta', type=float, default=0.5, help="路线图阈值 delta")
    parser.add_argument('--tau', type=float, default=0.1, help="路线图温度系数 tau")
    args = parser.parse_args()

    extract_resnet_pure_sri(args)