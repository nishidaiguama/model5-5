import torch
import loaders
import os
from tqdm import tqdm


def evaluate_per_class():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n" + "=" * 50)
    print(f">>> 📊 [深度诊断] 评估 5+5 异构融合模型各类别准确率 (Per-Class Accuracy)")
    print("=" * 50)

    # 🎯 确保路径与刚刚训练保存的最终模型一致
    model_path = './output/lego_final_vgg_strict_model_10c_NEW.pth'
    if not os.path.exists(model_path):
        print(f"❌ 找不到模型文件: {model_path}，请确认路径。")
        return

    print("    [准备] 正在加载终极融合体...")
    model = torch.load(model_path, map_location=device)
    model.to(device)
    model.eval()

    # 加载 CIFAR-10 测试集
    print("    [数据] 正在加载 CIFAR-10 测试集...")
    test_loader = loaders.load_data('./data', 'cifar10', data_type='test')

    # CIFAR-10 的10个类别名称
    # 前5类(0-4, 属于VGG16): plane, car, bird, cat, deer
    # 后5类(5-9, 属于VGG13): dog, frog, horse, ship, truck
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    # 初始化统计字典
    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}

    print("    [评估] 开始进行前向推理...\n")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Test Set 类别诊断中"):
            images, labels = batch[0].to(device), batch[1].to(device)
            outputs = model(images)

            _, predictions = torch.max(outputs, 1)

            # 逐个样本对比真实标签和预测标签
            for label, prediction in zip(labels, predictions):
                if label == prediction:
                    correct_pred[classes[label]] += 1
                total_pred[classes[label]] += 1

    print(f"\n" + "🎯" * 25)
    print(f"    各个类别的准确率 (Per-class Accuracy):")
    print("-" * 50)

    # 打印结果并计算
    for i, classname in enumerate(classes):
        correct_count = correct_pred[classname]
        total_count = total_pred[classname]
        accuracy = 100 * float(correct_count) / total_count if total_count > 0 else 0.0

        # 标注一下来源，方便你写小作文
        source_model = "VGG-16" if i < 5 else "VGG-13"
        print(f"    [{source_model}] 类 {classname:5s} (ID:{i}): {accuracy:.1f}% ({correct_count}/{total_count})")

    print("🎯" * 25 + "\n")


if __name__ == '__main__':
    evaluate_per_class()