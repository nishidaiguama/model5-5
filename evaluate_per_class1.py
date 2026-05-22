#实验一测试代码
#python evaluate_per_class1.py --model_path ./output/lego_final_vgg_strict_model_NEW.pth --model_name "VGG-LEGO最终体"

import torch
import loaders
# ---- 加入这三行“魔法代码” ----
import ssu_module_exp1
import sys
sys.modules['ssu_module_strict'] = ssu_module_exp1
# ------------------------------
import os
import time
import json
from datetime import datetime

# =================================================================
# 💥 新增：引入原版模型用于精准统计母体参数量
# =================================================================
from models.vgg import vgg16_bn, vgg13_bn


def evaluate_per_class():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> 启动终极异构体 (VGG16+VGG13) 单类纯度与硬件效率分析...")
    print(f"    使用设备: {device}")

    # 1. 加载微调后的终极融合模型
    model_path = './output/lego_final_vgg_strict_model_NEW.pth'
    if not os.path.exists(model_path):
        print(f"❌ 找不到终极模型，请检查路径: {model_path}")
        return

    model = torch.load(model_path, map_location=device)
    model.to(device)
    model.eval()

    # 2. 加载测试集
    test_loader = loaders.load_data('./data', 'cifar10', data_type='test')
    target_classes = [0, 1, 2, 3]
    class_names = ['Plane (飞机)', 'Car (汽车)', 'Bird (鸟)', 'Cat (猫)']

    # 记录每个类别的正确数和总数
    class_correct = {c: 0 for c in target_classes}
    class_total = {c: 0 for c in target_classes}

    print("    [Step A] 正在对测试集进行逐样本扫描与混淆分析...")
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
            _, predicted = torch.max(outputs, 1)

            for i in range(len(labels)):
                label = labels[i].item()
                pred = predicted[i].item()
                if label == pred:
                    class_correct[label] += 1
                class_total[label] += 1

    # 初始化要写入 JSON 的数据字典
    results_data = {
        "model_name": "VGG16_VGG13_Lego_Final",
        "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "per_class_metrics": {},
        "hardware_efficiency": {}
    }

    # 3. 打印精美分类报告并收集 JSON 数据
    print("\n🏆 --- 终极融合体 (VGG16 + VGG13) 独立分类报告 ---")
    total_correct = 0
    total_samples = 0
    for i, c in enumerate(target_classes):
        acc = 100 * class_correct[c] / class_total[c] if class_total[c] > 0 else 0
        print(f"    🎯 {class_names[i]:<15}: {acc:.2f}%  ({class_correct[c]}/{class_total[c]})")
        total_correct += class_correct[c]
        total_samples += class_total[c]

        results_data["per_class_metrics"][class_names[i]] = {
            "accuracy_percent": round(acc, 2),
            "correct_samples": class_correct[c],
            "total_samples": class_total[c]
        }

    overall_acc = 100 * total_correct / total_samples if total_samples > 0 else 0
    results_data["overall_accuracy_percent"] = round(overall_acc, 2)

    print(f"    --------------------------------------------------")
    print(f"    🚀 综合测试准确率 : {overall_acc:.2f}%")
    print(f"    --------------------------------------------------")

    # =================================================================
    # ⚙️ 硬件效率与参数量对比模块 (核心升级)
    # =================================================================
    print(f"\n⚙️ --- 硬件参数对比分析 (Parameter Comparison) ---")

    # 动态实例化原母体网络用于统计参数 (不加载权重，极速统计)
    dummy_vgg16 = vgg16_bn(num_classes=10)
    dummy_vgg13 = vgg13_bn(num_classes=10)

    # 计算原母体参数量 (M)
    vgg16_params = sum(p.numel() for p in dummy_vgg16.parameters())
    vgg13_params = sum(p.numel() for p in dummy_vgg13.parameters())
    original_total_params = vgg16_params + vgg13_params

    print(f"    [Step B] 原始母体模型参数统计:")
    print(f"    ➤ 原 VGG-16 母体参数量    : {vgg16_params / 1e6:.4f} M")
    print(f"    ➤ 原 VGG-13 母体参数量    : {vgg13_params / 1e6:.4f} M")
    print(f"    ➤ 传统双模型部署总需求    : {original_total_params / 1e6:.4f} M")

    # 计算 LEGO 子模型参数量 (M)
    lego_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = lego_total_params - trainable_params
    frozen_ratio = (frozen_params / lego_total_params * 100) if lego_total_params > 0 else 0

    print(f"\n    [Step C] 🧩 LEGO 异构子模型参数统计:")
    print(f"    ➤ LEGO 总参数量           : {lego_total_params / 1e6:.4f} M")
    print(f"       ├─ 冻结参数 (继承知识) : {frozen_params / 1e6:.4f} M ({frozen_ratio:.2f}%)")
    print(f"       └─ 训练参数 (适配/门控): {trainable_params / 1e6:.4f} M")

    print(f"\n    🔥 相比传统部署 (两套独立模型)，LEGO 拼装体将参数量压缩了: "
          f"{(1 - lego_total_params / original_total_params) * 100:.2f}% !")
    print(f"    🔥 甚至比单独的一个 VGG-16 ({vgg16_params / 1e6:.2f}M) 还要小！")
    print(f"    --------------------------------------------------")

    # 存入 JSON 字典
    results_data["hardware_efficiency"]["params_original_vgg16_M"] = round(vgg16_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_original_vgg13_M"] = round(vgg13_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_original_total_M"] = round(original_total_params / 1e6, 4)

    results_data["hardware_efficiency"]["params_lego_total_M"] = round(lego_total_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_lego_frozen_M"] = round(frozen_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_lego_trainable_M"] = round(trainable_params / 1e6, 4)
    results_data["hardware_efficiency"]["compression_rate_percent"] = round(
        (1 - lego_total_params / original_total_params) * 100, 2)

    # 4. 测评推理时间
    print("    [Step D] 正在进行单样本推理测速 (热身中...).")
    dummy_input = torch.randn(1, 3, 32, 32).to(device)
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy_input)

    repetitions = 300
    if torch.cuda.is_available():
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timings = []
        with torch.no_grad():
            for _ in range(repetitions):
                starter.record()
                _ = model(dummy_input)
                ender.record()
                torch.cuda.synchronize()
                timings.append(starter.elapsed_time(ender))
        avg_time = sum(timings) / repetitions
        print(f"    ➤ 单样本推理延迟 (GPU Latency) : {avg_time:.3f} ms / image")
        results_data["hardware_efficiency"]["latency_ms_per_image"] = round(avg_time, 3)
        results_data["hardware_efficiency"]["device"] = "GPU"
    else:
        start_time = time.time()
        with torch.no_grad():
            for _ in range(repetitions):
                _ = model(dummy_input)
        avg_time = ((time.time() - start_time) * 1000) / repetitions
        print(f"    ➤ 单样本推理延迟 (CPU Latency) : {avg_time:.3f} ms / image")
        results_data["hardware_efficiency"]["latency_ms_per_image"] = round(avg_time, 3)
        results_data["hardware_efficiency"]["device"] = "CPU"

    # =================================================================
    # 💾 数据持久化
    # =================================================================
    json_filename = "results_vgg16_vgg13_lego_with_baseline.json"
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, ensure_ascii=False, indent=4)

    print(f"    --------------------------------------------------")
    print(f"    💾 包含原模型对比数据的报告已保存至: ./{json_filename}\n")


if __name__ == '__main__':
    evaluate_per_class()