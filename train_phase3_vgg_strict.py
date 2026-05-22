import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import loaders
import os
import torch.nn.functional as F

# =====================================================================
# 💥 核心创新：引入 Focal Loss 解决 MoE 门控坍塌与大模型霸凌 💥
# 动态削弱 VGG16(简单类) 的梯度，强迫门控网络唤醒 VGG13(困难类) 的通道
# =====================================================================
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
    print(f"\n" + "="*50)
    print(f">>> 🚀 [破局攻坚 Phase 3] 启动 Focal Loss 焦点微调 (30 Epochs)")
    print(f"    使用设备: {device}")
    print("="*50)

    # 🎯 排雷 1：读取刚刚组装好的 NEW 版本模型
    model_path = './output/lego_assembled_vgg_strict_NEW.pth'
    if not os.path.exists(model_path):
        print(f"❌ 找不到组装模型: {model_path}，请先运行 Phase 2。")
        return

    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)

    # 严格对齐路线：冻结物理骨干，只训练适配器与门控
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

    print(f"    [架构检测] 🛡️ 已锁定 {frozen_count} 个原始内核张量 (无损保留)")
    print(f"    [激活部件] ⚡ 已开放 {trainable_count} 个自适应张量 (含橡皮泥与门控)")

    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')

    balance_weights = torch.tensor([1.0, 1.0, 1.2, 1.2]).to(device)
    criterion = FocalLoss(weight=balance_weights, gamma=2.0)
    print("    [策略启用] 🎯 Focal Loss (gamma=2.0) 已加载，准备精准打击困难样本 (Bird/Cat)！\n")

    optimizer = optim.Adam(trainable_params, lr=1e-3, weight_decay=1e-4)
    epochs = 30
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, epochs=epochs, steps_per_epoch=len(train_loader))

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"门控焦点觉醒 Epoch {epoch + 1}/{epochs}")
        for batch in pbar:
            images, labels = batch[0].to(device), batch[1].to(device)
            mask = labels < 4
            if mask.sum() == 0: continue
            images, labels = images[mask], labels[mask]

            optimizer.zero_grad()
            outputs = model(images)

            if outputs.size(1) > 4:
                outputs = outputs[:, :4]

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

    # 🎯 排雷 2：保存为全新的战神档案，绝不覆盖之前的心血！
    save_path = './output/lego_final_vgg_strict_model_NEW.pth'
    torch.save(model, save_path)
    print(f"\n>>> 🏆 [微调大功告成] 终极融合体已诞生！保存至: {save_path}\n")

if __name__ == '__main__':
    train_phase3()