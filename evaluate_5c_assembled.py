import torch
import torch.nn as nn
from tqdm import tqdm
import loaders
import os


def evaluate_model(model_path, test_classes=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "=" * 50)
    print(">>> [模型评估] 启动拼接模型性能测试")
    print(f"    使用设备: {device}")
    print("=" * 50)

    if not os.path.exists(model_path):
        print(f"❌ 找不到模型: {model_path}")
        return

    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()

    test_loader = loaders.load_data('./data', 'cifar10', data_type='test')

    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="评估中")
        for batch in pbar:
            images, labels = batch[0].to(device), batch[1].to(device)

            if test_classes is not None:
                mask = torch.zeros_like(labels, dtype=torch.bool)
                for c in test_classes:
                    mask |= (labels == c)
                if mask.sum() == 0:
                    continue
                images, labels = images[mask], labels[mask]

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for i in range(labels.size(0)):
                label = labels[i]
                if label < 10:
                    class_correct[label] += (predicted[i] == label).item()
                    class_total[label] += 1

            pbar.set_postfix({'acc': f"{100. * correct / total:.2f}%"})

    print("\n" + "=" * 50)
    print(">>> [评估结果]")
    print("=" * 50)
    print(f"    总体准确率: {100. * correct / total:.2f}% ({correct}/{total})")
    print("\n    各类别准确率:")
    for i in range(10):
        if class_total[i] > 0:
            acc = 100. * class_correct[i] / class_total[i]
            print(f"      类别 {i}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})")
    print("=" * 50 + "\n")


def evaluate_5c_assembled():
    print("\n" + "=" * 50)
    print(">>> [5+5类实验] VGG16(0-4) + VGG13(5-9) 拼接评估")
    print("=" * 50)

    model_path = './output/lego_final_vgg_strict_model_10c_NEW.pth'
    if not os.path.exists(model_path):
        model_path = './output/lego_assembled_vgg_strict_10c_NEW.pth'

    if os.path.exists(model_path):
        evaluate_model(model_path)
    else:
        print(f"❌ 找不到5+5类拼接模型，请先运行Phase 1-3")


if __name__ == '__main__':
    evaluate_5c_assembled()
