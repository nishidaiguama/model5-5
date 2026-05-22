import torch
import torch.nn as nn
import torch.optim as optim
import os
from tqdm import tqdm
import loaders
import torch.nn.functional as F


# ð¥ éå¯¹å¼ææåç°è±¡çå©å¨ï¼Focal Loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


def finetune_cross_family():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> [Phase 3] å¯å¨è·¨æµæ´¾å¼æä½ç»æå¾®è° (ResNet-50 â?MobileNetV2)")
    print(f"    ä½¿ç¨è®¾å¤: {device}")

    # 1. å è½½åæ¼è£å¥½çè·¨æµæ´¾æ¨¡å
    model_path = './output/lego_assembled_cross_family.pth'
    if not os.path.exists(model_path):
        print(f"â?æ¾ä¸å°è·¨æµæ´¾ç»è£æ¨¡åï¼è¯·ç¡®è®¤è·¯å¾: {model_path}")
        return
    model = torch.load(model_path, map_location=device, weights_only=False, weights_only=False)
    model.to(device)

    # 2. å è½½æ°æ®é?(è´è´£ Plane, Car, Bird, Cat)
    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')
    test_loader = loaders.load_data('./data', 'cifar10', data_type='test')
    target_classes = [0, 1, 2, 3]

    # 3. è®­ç»éç½®
    criterion_focal = FocalLoss(gamma=2.0)
    criterion_ce = nn.CrossEntropyLoss()

    # å»ç»äºææå·ç§¯æ ¸ï¼ä»è®­ç»ééå¨åé¨æ§ï¼å­¦ä¹ çå¯ä»¥ç¨å¾®å¥æ¾ä¸ç?
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    epochs = 20
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0

    print("    [Step A] å¯å¨æ··åç²¾åº¦è®­ç»ç­ç¥ï¼éå¡æ®å·®ä¸åç½®æ®å·®çæµå½¢é¸¿æ²?..")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        # å?12 è½®ç¨ Focal Loss å¼ºæå°é¾æ ·æ¬(Cat/Bird)ï¼å 8 è½®ç¨ CE ç¨³å®å³ç­è¾¹ç
        if epoch < 12:
            criterion = criterion_focal
            phase_desc = "Focal æ·±åº¦å¤é"
        else:
            criterion = criterion_ce
            phase_desc = "CE å·å³°ç²¾ä¿®"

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

        # 4. çº¯åº¦è¯ä¼°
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
        print(f"    [è¯ä¼°] Epoch {epoch + 1} èåä½åç¡®ç: {acc:.2f}%")

        # 5. ä¿å­ç¥çº§æ¨¡å
        if acc > best_acc:
            best_acc = acc
            save_path = './output/lego_final_cross_family_model.pth'
            torch.save(model, save_path)
            print(f"    ð è·¨çè¿å! ç»ææ¨¡åå·²ä¿å­è³: {save_path}")

    print(f"\n>>> [Phase 3 å®æ¯] è·¨æµæ´¾å¾®è°åæ»¡ç»æï¼æé«å³°å? {best_acc:.2f}%")


if __name__ == '__main__':
    finetune_cross_family()