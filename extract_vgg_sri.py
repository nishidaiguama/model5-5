import torch
import torch.nn as nn
import os
import numpy as np
from tqdm import tqdm
import loaders
from models.vgg import vgg16_bn, vgg13_bn


def extract_sri_masks(model_name, model_fn, target_classes, save_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> ð§¬ å¼å§å¯¹ {model_name} æ§è¡ Phase 1: SRI æ©ç å¾çº¸ç»å¶")

    # 1. ç¡®è®¤è·¯å¾ä¸æ¨¡å?
    model_path = os.path.join(save_dir, 'models', 'model_ori.pth')
    mask_save_path = os.path.join(save_dir, 'models', 'sri_masks.pth')

    if not os.path.exists(model_path):
        print(f"    â?æ¾ä¸å°æ¯ä½æé? {model_path}ï¼æ æ³æåï¼")
        return

    model = model_fn(num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False, weights_only=False))
    model.to(device)
    model.eval()

    # 2. æ³¨åååæ¢é (Forward Hook) æææ¿æ´»å?
    activations = {}

    def get_activation(name):
        def hook(model, input, output):
            # ð¨ãæ ¸å¿ä¿®å¤ã? ç©ºé´ç»´åº¦(H,W)æ±åå¼ï¼Batchç»´åº¦(dim=0)æ±åï¼?
            # è¿æ ·ç´¯å çæ»åï¼æåé¤ä»?sample_count ææ¯ç»å¯¹æ­£ç¡®çå¨å±åå?
            spatial_sum_batch = output.abs().mean(dim=[2, 3]).sum(dim=0).detach()
            if name not in activations:
                activations[name] = spatial_sum_batch
            else:
                activations[name] += spatial_sum_batch

        return hook

    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(get_activation(name)))

    # 3. ç®æ ä»»å¡æ°æ®æµåºæ¿
    train_loader = loaders.load_data('./data', 'cifar10', data_type='train')
    sample_count = 0

    print(f"    [åºæ¿] æ­£å¨ä½¿ç¨ç®æ ä»»å¡ {target_classes} çæ°æ®åºæ¿ç½ç»...")
    with torch.no_grad():
        for batch in tqdm(train_loader, desc=f"{model_name} ååºå¼ºåº¦æµç»"):
            inputs, labels = batch[0].to(device), batch[1].to(device)

            mask = torch.zeros_like(labels, dtype=torch.bool)
            for c in target_classes:
                mask |= (labels == c)
            if mask.sum() == 0: continue

            inputs = inputs[mask]
            outputs = model(inputs)
            sample_count += inputs.size(0)

    for handle in handles:
        handle.remove()

    # 4. å¬å¼æ­¥éª¤B & C: Z-Score æ ååä¸ Sigmoid éçº¿æ§é¨æ?
    print(f"    [è¿ç®] æ­£å¨è®¡ç® Z-Score ä¸?Sigmoid è½¯æ©ç ?(æ¿æ´»æ ·æ¬æ°: {sample_count})...")
    sri_masks = {}
    delta = 0.5  # åç½®éå?(æ§å¶é¨æ§)
    tau = 0.1  # æ¸©åº¦ç³»æ° (æ§å¶æªæ­çæéåº¦)

    for name, act in activations.items():
        act = act / sample_count  # ç°å¨è¿æ¯å®ç¾æ­£ç¡®çå¨å±åå¼äºï¼?
        mu = act.mean()
        sigma = act.std()

        # Z-score è¡¡éçªåºç¨åº¦
        z_score = (act - mu) / (sigma + 1e-5)
        z_score_np = z_score.cpu().numpy()

        # Sigmoid æ å°ä¸ºè½¯æ©ç  Soft Mask [0, 1]
        soft_mask = 1 / (1 + np.exp(-(z_score_np - delta) / tau))
        sri_masks[name] = soft_mask

    # 5. ä¿å­å¾çº¸
    torch.save(sri_masks, mask_save_path)
    print(f"    â?ææ¯å¾çº¸å·²çæï¼ä¿å­è? {mask_save_path}")


if __name__ == '__main__':
    extract_sri_masks('VGG-16', vgg16_bn, [0, 1], './output/vgg16_cifar10')
    extract_sri_masks('VGG-13', vgg13_bn, [2, 3], './output/vgg13_cifar10')