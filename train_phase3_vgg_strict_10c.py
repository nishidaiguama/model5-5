import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import loaders
import os
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def train_phase3():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n" + "=" * 50)
    print(f">>> 🚀 [破局攻坚 Phase 3] 启动 Focal Loss 靶向焦点微调 (60 Epochs)")
    print("=" * 50)

    model_path = './output/lego_assembled_vgg_strict_10c_NEW.pth'
    if not os.path.exists(model_path):
        print(f"❌ 找不到组装模型: {model_path}")
        return

    model = torch.load(model_path, map_location=device)
    model.to(device)

    frozen_count = 0
    trainable_count = 0
    trainable_params = []

    for name, param in model.named_parameters():
        if 'phi_in' not in name and 'phi_out' not in name and 'gate' not in name and 'classifier' not in name:
            param.requires_grad = False
            frozen_count += 1
        else:
            param.requires_grad = True
            trainable_count += 1
            trainable_params.append(param)

    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')

    # 💥 核心修改点：靶向 Focal Loss 权重
    # 类别顺序: plane(0), car(1), bird(2), cat(3), deer(4), dog(5), frog(6), horse(7), ship(8), truck(9)
    # 重拳出击：cat给2.0，bird和dog给1.8，deer给1.2
    weights_array = [1.0, 1.0, 1.8, 2.0, 1.2, 1.8, 1.0, 1.0, 1.0, 1.0]
    balance_weights = torch.tensor(weights_array).to(device)

    # 💥 核心修改点：提高 gamma (让模型更死磕错题)，增加 epochs
    criterion = FocalLoss(weight=balance_weights, gamma=2.5)
    print("    [策略启用] 🎯 靶向 Focal Loss 已加载，重点关照 Cat/Bird/Dog！\n")

    epochs = 60  # 延长至 60 Epochs
    optimizer = optim.Adam(trainable_params, lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, epochs=epochs, steps_per_epoch=len(train_loader))

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"门控焦点觉醒 Epoch {epoch + 1}/{epochs}")
        for batch in pbar:
            images, labels = batch[0].to(device), batch[1].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100. * correct / total:.1f}%"})

    save_path = './output/lego_final_vgg_strict_model_10c_NEW.pth'
    torch.save(model, save_path)
    print(f"\n>>> 🏆 [微调大功告成] 终极融合体 (10 Classes) 已诞生！保存至: {save_path}\n")


if __name__ == '__main__':
    train_phase3()