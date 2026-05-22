import torch
import os
# 导入我们已经升级过智能嗅探器的终极积木框架
from ssu_module_exp2 import LegoFullModelStrict


def assemble_resnet():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n>>> [Phase 2] 启动跨架构残差融合 (RESNET50 + RESNET18)")
    print(f"    使用设备: {device}")

    path_a = './output/extract_resnet50_01/model_disa.pth'
    path_b = './output/extract_resnet18_23/model_disa.pth'

    if not os.path.exists(path_a) or not os.path.exists(path_b):
        print("❌ 找不到提纯后的子模型，请检查路径。")
        return

    print("    [Step A] 正在加载解耦后的异构残差子模型...")
    model_a = torch.load(path_a, map_location=device)
    model_b = torch.load(path_b, map_location=device)

    # 💥 物理映射：针对你本地的 ResNet 专属拓扑进行精准对接 💥
    # 将 conv2_x ~ conv5_x 完美对齐到虚拟规范空间的 4 个插槽中
    print("    [Step B] 执行解剖学级别的插槽对齐...")
    blocks_a = [model_a.conv2_x, model_a.conv3_x, model_a.conv4_x, model_a.conv5_x]
    blocks_b = [model_b.conv2_x, model_b.conv3_x, model_b.conv4_x, model_b.conv5_x]

    print("    [Step C] 实例化 Model-LEGO 终极融合架构...")
    print("             正在利用非线性适配器抹平异构通道的流形鸿沟...")
    lego_model = LegoFullModelStrict(raw_blocks_a=blocks_a, raw_blocks_b=blocks_b, num_classes=4)

    lego_model.to(device)

    save_dir = './output'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'lego_assembled_resnet_strict.pth')
    torch.save(lego_model, save_path)

    print(f"\n>>> [Phase 2 完毕] 跨架构异构体已拼装完成！")
    print(f"    模型已保存至: {save_path}")
    print(f"    下一步：请进行 Phase 3 的门控焦点微调。")


if __name__ == '__main__':
    assemble_resnet()