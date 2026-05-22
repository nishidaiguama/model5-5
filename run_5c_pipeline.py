import os
import subprocess
import sys


def run_script(script_name, description):
    print("\n" + "=" * 60)
    print(f">>> 正在执行: {description}")
    print("=" * 60)
    result = subprocess.run([sys.executable, script_name], cwd=os.getcwd())
    if result.returncode != 0:
        print(f"\n❌ {description} 执行失败！")
        return False
    print(f"\n✅ {description} 执行成功！")
    return True


def main():
    print("\n" + "=" * 60)
    print(">>> VGG16(0-4) + VGG13(5-9) 5+5类拼接实验 - 完整流程")
    print("=" * 60)

    steps = [
        ("prepare_5c_models.py", "Step 0: 准备5+5类实验的模型权重目录"),
        ("extract_vgg_sri_10c.py", "Step 1: 提取SRI掩码图纸 (Phase 1)"),
        ("assemble_vgg_strict_10c.py", "Step 2: 组装拼接模型 (Phase 2)"),
        ("train_phase3_vgg_strict_10c.py", "Step 3: 微调适配器与门控 (Phase 3)"),
        ("evaluate_5c_assembled.py", "Step 4: 评估拼接模型性能"),
    ]

    for script, desc in steps:
        if not os.path.exists(script):
            print(f"\n⚠️ 找不到脚本: {script}，跳过此步骤")
            continue

        user_input = input(f"\n是否执行 {desc}? (y/n, 默认y): ").strip().lower()
        if user_input == 'n':
            print(f"跳过: {desc}")
            continue

        success = run_script(script, desc)
        if not success:
            print(f"\n❌ 流程在 {desc} 处中断，请检查错误信息！")
            return

    print("\n" + "=" * 60)
    print(">>> 🎉 5+5类拼接实验流程全部完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
