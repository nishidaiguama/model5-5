import torch
import loaders
# ---- 保留你的三行“魔法代码”，完美防坑 ----
import ssu_module_exp2
import sys

sys.modules['ssu_module_strict'] = ssu_module_exp2
# ------------------------------
import os
import time  # 新增：用于时间统计
import json  # 新增：用于保存结果
from datetime import datetime  # 新增：用于记录测试时间

# 💥 新增：引入原版 ResNet 模型用于精准统计母体参数量
from models.resnet import resnet18, resnet50


def evaluate_per_class():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> 启动终极异构体 (ResNet50+18) 单类纯度与硬件效率分析...")
    print(f"    使用设备: {device}")

    # 1. 加载微调后的终极融合模型
    model_path = './output/lego_final_resnet_strict_model.pth'
    if not os.path.exists(model_path):
        print("❌ 找不到终极模型，请检查路径！")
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

            # 只保留 0, 1, 2, 3 类的数据
            mask = torch.zeros_like(labels, dtype=torch.bool)
            for c in target_classes:
                mask |= (labels == c)

            if mask.sum() == 0:
                continue

            inputs, labels = inputs[mask], labels[mask]
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            # 逐个样本统计正确率
            for i in range(len(labels)):
                label = labels[i].item()
                pred = predicted[i].item()
                if label == pred:
                    class_correct[label] += 1
                class_total[label] += 1

    # 初始化要写入 JSON 的数据字典
    results_data = {
        "model_name": "ResNet50_ResNet18_Lego_Final",
        "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "per_class_metrics": {},
        "hardware_efficiency": {}
    }

    # 3. 打印精美报告
    print("\n🏆 --- 终极融合体 (ResNet50 + ResNet18) 独立分类报告 ---")
    total_correct = 0
    total_samples = 0
    for i, c in enumerate(target_classes):
        acc = 100 * class_correct[c] / class_total[c] if class_total[c] > 0 else 0
        print(f"    🎯 {class_names[i]:<15}: {acc:.2f}%  ({class_correct[c]}/{class_total[c]})")
        total_correct += class_correct[c]
        total_samples += class_total[c]

        # 存入 JSON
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
    # 💥 新增核心：硬件效率与原母体参数量对比模块
    # =================================================================
    print(f"\n⚙️ --- 硬件参数对比分析 (Parameter Comparison) ---")

    # 动态实例化原母体残差网络用于统计参数
    dummy_resnet50 = resnet50()
    dummy_resnet18 = resnet18()  # 本地定义的 resnet18 函数不接收参数

    r50_params = sum(p.numel() for p in dummy_resnet50.parameters())
    r18_params = sum(p.numel() for p in dummy_resnet18.parameters())
    original_total_params = r50_params + r18_params

    print(f"    [Step B] 原始残差母体参数统计:")
    print(f"    ➤ 原 ResNet-50 母体参数量  : {r50_params / 1e6:.4f} M")
    print(f"    ➤ 原 ResNet-18 母体参数量  : {r18_params / 1e6:.4f} M")
    print(f"    ➤ 传统双模型部署总需求     : {original_total_params / 1e6:.4f} M")

    # 计算当前 LEGO 拼接模型的参数状态
    lego_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = lego_total_params - trainable_params
    frozen_ratio = (frozen_params / lego_total_params * 100) if lego_total_params > 0 else 0
    compression_rate = (1 - lego_total_params / original_total_params) * 100 if original_total_params > 0 else 0

    print(f"\n    [Step C] 🧩 LEGO 异构残差拼接体参数统计:")
    print(f"    ➤ LEGO 总参数量            : {lego_total_params / 1e6:.4f} M")
    print(f"       ├─ 冻结参数 (继承残差知识) : {frozen_params / 1e6:.4f} M ({frozen_ratio:.2f}%)")
    print(f"       └─ 训练参数 (适配/门控器)  : {trainable_params / 1e6:.4f} M")

    print(f"\n    🔥 相比传统部署（两套独立残差网络），LEGO 拼装体将参数量压缩了: {compression_rate:.2f}% !")
    print(f"    --------------------------------------------------")

    # 写入 JSON 字典
    results_data["hardware_efficiency"]["params_original_resnet50_M"] = round(r50_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_original_resnet18_M"] = round(r18_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_original_total_M"] = round(original_total_params / 1e6, 4)

    results_data["hardware_efficiency"]["params_lego_total_M"] = round(lego_total_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_lego_frozen_M"] = round(frozen_params / 1e6, 4)
    results_data["hardware_efficiency"]["params_lego_trainable_M"] = round(trainable_params / 1e6, 4)
    results_data["hardware_efficiency"]["frozen_ratio_percent"] = round(frozen_ratio, 2)
    results_data["hardware_efficiency"]["compression_rate_percent"] = round(compression_rate, 2)

    # 4. 测评推理时间 (基于 CIFAR-10 单样本 3x32x32)
    dummy_input = torch.randn(1, 3, 32, 32).to(device)

    print("    [Step D] 正在进行模型推理测速 (GPU / CPU 热身中...).")
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy_input)

    repetitions = 300
    if torch.cuda.is_available():
        # GPU 强同步高精度计时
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
        # CPU 计时
        start_time = time.time()
        with torch.no_grad():
            for _ in range(repetitions):
                _ = model(dummy_input)
        avg_time = ((time.time() - start_time) * 1000) / repetitions
        print(f"    ➤ 单样本推理延迟 (CPU Latency) : {avg_time:.3f} ms / image")
        results_data["hardware_efficiency"]["latency_ms_per_image"] = round(avg_time, 3)
        results_data["hardware_efficiency"]["device"] = "CPU"

    print(f"    --------------------------------------------------")

    # =================================================================
    # 💾 数据持久化：将结果保存为 JSON 文件
    # =================================================================
    json_filename = "results_resnet50_resnet18.json"
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, ensure_ascii=False, indent=4)

    print(f"    💾 包含原残差模型对比的测试数据已成功保存至: ./{json_filename}\n")


if __name__ == '__main__':
    evaluate_per_class()