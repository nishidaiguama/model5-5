#实验三测试代码
#python evaluate_per_class3.py --model_path ./output/lego_final_cross_family_model.pth --model_name "实验三"

import torch
import loaders
# ---- 加入这三行“魔法代码” ----
import ssu_module_exp3
import sys
sys.modules['ssu_module_strict'] = ssu_module_exp3
# ------------------------------
import os
import argparse
import time
import json
from datetime import datetime


def evaluate_per_class(model_path, model_name):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> 启动终极异构体 ({model_name}) 单类纯度分析...")
    print(f"    使用设备: {device}")

    # 1. 动态加载由 argparse 传入的模型路径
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

    # 3. 打印精美报告，标题动态使用传入的模型名称
    print(f"\n🏆 --- 终极融合体 ({model_name}) 独立分类报告 ---")
    total_correct = 0
    total_samples = 0

    # 准备用于保存到 JSON 的数据字典
    results_data = {
        "model_name": model_name,
        "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "per_class_metrics": {},
        "hardware_efficiency": {}
    }

    for i, c in enumerate(target_classes):
        acc = 100 * class_correct[c] / class_total[c] if class_total[c] > 0 else 0
        print(f"    🎯 {class_names[i]:<15}: {acc:.2f}%  ({class_correct[c]}/{class_total[c]})")
        total_correct += class_correct[c]
        total_samples += class_total[c]

        # 存入 JSON 字典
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
    # 💥 核心升级：硬件效率测评模块 (参数量 & 推理延迟) 💥
    # =================================================================
    print(f"\n⚙️ --- 硬件效率分析 (Hardware Efficiency) ---")

    # 1. 统计参数量 (计算 M 为单位)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    # 防止除0错误
    frozen_ratio = (frozen_params / total_params * 100) if total_params > 0 else 0

    print(f"    ➤ 总参数量 (Total Params)     : {total_params / 1e6:.4f} M")
    print(f"    ➤ 冻结参数量 (Frozen Params)  : {frozen_params / 1e6:.4f} M (占比 {frozen_ratio:.2f}%)")
    print(f"    ➤ 可训练参数 (Trainable)      : {trainable_params / 1e6:.4f} M")

    # 存入 JSON 字典
    results_data["hardware_efficiency"]["total_params_M"] = round(total_params / 1e6, 4)
    results_data["hardware_efficiency"]["frozen_params_M"] = round(frozen_params / 1e6, 4)
    results_data["hardware_efficiency"]["frozen_ratio_percent"] = round(frozen_ratio, 2)
    results_data["hardware_efficiency"]["trainable_params_M"] = round(trainable_params / 1e6, 4)

    # 2. 测评推理时间 (基于 CIFAR-10 单样本 3x32x32)
    dummy_input = torch.randn(1, 3, 32, 32).to(device)

    print("    [Step B] 正在进行模型推理测速 (GPU 热身中...).")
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

    print(f"    --------------------------------------------------")

    # =================================================================
    # 💾 数据持久化：将结果保存为 JSON 文件
    # =================================================================
    # 清理模型名称中的特殊字符，避免保存文件时报错
    safe_model_name = "".join([c if c.isalnum() or c in ['-', '_'] else "_" for c in model_name])
    json_filename = f"results_{safe_model_name}.json"

    # 将字典写入 JSON 文件
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, ensure_ascii=False, indent=4)

    print(f"    💾 测试数据已成功持久化保存至: ./{json_filename}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="评估异构拼接模型的单类性能与硬件效率")
    parser.add_argument('--model_path', type=str, required=True,
                        help="拼接模型的权重路径")
    parser.add_argument('--model_name', type=str, default="Experiment_Model",
                        help="模型名称，用于打印显示及保存的 JSON 文件名")
    args = parser.parse_args()

    evaluate_per_class(args.model_path, args.model_name)
