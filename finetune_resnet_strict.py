import torch
import torch.nn as nn
import torch.optim as optim
import os
from tqdm import tqdm
import loaders
import torch.nn.functional as F


class DynamicFocalLoss(nn.Module):
    def __init__(self, alpha_weights=None, gamma=2.0):
        super(DynamicFocalLoss, self).__init__()
        self.alpha_weights = alpha_weights
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha_weights is not None:
            alpha_t = self.alpha_weights[targets]
            focal_loss = alpha_t * focal_loss

        return focal_loss.mean()


def finetune_resnet():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> [Phase 3] 启动门控焦点微调 (黄金平衡版 - 拒绝跷跷板效应)")
    print(f"    使用设备: {device}")

    model_path = './output/lego_assembled_resnet_strict.pth'
    if not os.path.exists(model_path):
        print(f"❌ 找不到组装好的模型，请确认路径: {model_path}")
        return

    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)

    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')
    test_loader = loaders.load_data('./data', 'cifar10', data_type='test')

    target_classes = [0, 1, 2, 3]

    # ==========================================
    # 💥 黄金平衡权重：[Plane: 1.2, Car: 1.0, Bird: 1.6, Cat: 1.8]
    # 给飞机加一点防御权重，适度提升鸟和猫，避免过度倾斜
    # ==========================================
    class_weights = torch.tensor([1.2, 1.0, 1.6, 1.8], dtype=torch.float).to(device)

    # 恢复 Gamma=2.0，保持稳定挖掘
    criterion_focal = DynamicFocalLoss(alpha_weights=class_weights, gamma=2.0)
    # 降低平滑度至 0.05，恢复模型在简单样本上的自信
    criterion_ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    # 学习率微调至 1.5e-4，让收敛更加平滑细腻
    optimizer = optim.Adam(model.parameters(), lr=1.5e-4, weight_decay=1e-4)

    epochs = 30
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0

    print("    [Step A] 启动平衡代价敏感训练，目标：全线冲击 90%...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        if epoch < 15:
            criterion = criterion_focal
            phase_desc = "Focal 唤醒 (均衡挖掘)"
        else:
            criterion = criterion_ce
            phase_desc = "CE 精修 (平滑收敛)"

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [{phase_desc}]")
        for batch in pbar:
            inputs, labels = batch[0].to(device), batch[1].to(device)

            mask = torch.zeros_like(labels, dtype=torch.bool)
            for c in target_classes:
                mask |= (labels == c)
            if mask.sum() == 0:
                continue

            inputs, labels = inputs[mask], labels[mask]

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'LR': f"{scheduler.get_last_lr()[0]:.6f}"})

        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in test_loader:
                inputs, labels = batch[0].to(device), batch[1].to(device)

                mask = torch.zeros_like(labels, dtype=torch.bool)
                for c in target_classes:
                    mask |= (labels == c)
                if mask.sum() == 0:
                    continue

                inputs, labels = inputs[mask], labels[mask]
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        acc = 100. * correct / total if total > 0 else 0
        print(f"    [评估] Epoch {epoch + 1} 融合体准确率: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            save_path = './output/lego_final_resnet_strict_model.pth'
            torch.save(model, save_path)
            print(f"    🌟 异构协同进化! 终极模型已保存至: {save_path}")

    print(f"\n>>> [Phase 3 完毕] ResNet 异构体微调圆满结束！最高峰值: {best_acc:.2f}%")


if __name__ == '__main__':
    finetune_resnet()