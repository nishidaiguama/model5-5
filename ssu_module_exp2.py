import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveStem(nn.Module):
    def __init__(self, out_channels=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.stem(x)


class NonLinearAdapter(nn.Module):
    """
    🌟 极致极简版适配器 (纯 1x1)
    参数量极低，完美契合消融实验的高冻结率要求。
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.adapter(x)


class SSU(nn.Module):
    def __init__(self, raw_block, in_c, out_c, std_c, raw_res, std_res):
        super().__init__()
        self.raw_block = raw_block

        # 冻结核心卷积核，仅放开 BN 层
        for name, param in self.raw_block.named_parameters():
            if 'bn' in name.lower() or 'norm' in name.lower():
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.is_entry_block = (in_c == 3)

        if not self.is_entry_block:
            self.phi_in = NonLinearAdapter(std_c, in_c)
        else:
            self.phi_in = nn.Identity()

        self.phi_out = NonLinearAdapter(out_c, std_c)

    def forward(self, x_std, raw_image=None):
        if self.is_entry_block and raw_image is not None:
            x_raw = raw_image
        else:
            x_raw = self.phi_in(x_std)

        # 🛑 让母体残差块自然控制空间分辨率，绝不强制上下采样
        y_raw = self.raw_block(x_raw)

        return self.phi_out(y_raw)


class CrossAttentionGate(nn.Module):
    """
    🔥 终极杀器：自适应交叉注意力门控
    取代粗糙的全局标量打分，为每一个通道分配独立的融合权重！
    参数量极小（基于 SE 架构），但能带来极大的精度提升。
    """

    def __init__(self, std_c, reduction=4):
        super().__init__()
        # 1. 空间信息压缩 (Squeeze)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        # 2. 交叉注意力激活 (Excitation)
        mid_c = max(std_c // reduction, 16)
        self.excitation = nn.Sequential(
            nn.Linear(std_c, mid_c, bias=False),
            nn.ReLU(inplace=True),
            # 输出 2*std_c 维，用来分别控制 A 模型和 B 模型
            nn.Linear(mid_c, std_c * 2, bias=False)
        )

    def forward(self, h_prev):
        b, c, _, _ = h_prev.shape
        # 提取通道上下文描述符
        z = self.squeeze(h_prev).view(b, c)
        # 计算注意力特征
        attn = self.excitation(z)  # 形状: (b, 2*c)
        # 重塑为两个分支的独立通道权重
        attn = attn.view(b, 2, c, 1, 1)
        # 使用 Softmax 在两个模型之间进行通道级竞争与归一化
        attn = F.softmax(attn, dim=1)

        # 返回分支 A 和分支 B 的通道级掩码 (形状均为: b, c, 1, 1)
        return attn[:, 0], attn[:, 1]


class RecursiveSlot(nn.Module):
    def __init__(self, ssu_a, ssu_b, std_c, std_res):
        super().__init__()
        self.ssu_a = ssu_a
        self.ssu_b = ssu_b

        # 🚀 换装自适应交叉注意力门控
        self.gate = CrossAttentionGate(std_c)
        self.norm = nn.GroupNorm(1, std_c)
        self.gelu = nn.GELU()

    def forward(self, h_prev, raw_image=None):
        # 1. 获取细腻的通道级掩码
        lam_a, lam_b = self.gate(h_prev)

        # 2. 异构子模型前向传播
        out_a = self.ssu_a(h_prev, raw_image)
        out_b = self.ssu_b(h_prev, raw_image)

        # 3. 动态残差空间对齐 (智能感知并跟进母体的下采样操作)
        if h_prev.shape[2:] != out_a.shape[2:]:
            h_prev = F.adaptive_avg_pool2d(h_prev, output_size=out_a.shape[2:])

        if out_b.shape[2:] != out_a.shape[2:]:
            out_b = F.adaptive_avg_pool2d(out_b, output_size=out_a.shape[2:])

        # 4. 融合：精细到通道的特征级加权
        h_t = h_prev + (lam_a * out_a) + (lam_b * out_b)
        return self.gelu(self.norm(h_t))


class TransitionLayer(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        # 🛑 仅作通道升维，保证空间无损
        self.expand = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.expand(x)


class LegoFullModelStrict(nn.Module):
    def _get_channels(self, block):
        if hasattr(block, 'conv1') and hasattr(block, 'conv3'):
            return block.conv1.in_channels, block.conv3.out_channels
        elif hasattr(block, 'conv1') and hasattr(block, 'conv2'):
            return block.conv1.in_channels, block.conv2.out_channels
        else:
            convs = [m for m in block.modules() if isinstance(m, nn.Conv2d)]
            return convs[0].in_channels, convs[-1].out_channels

    def __init__(self, raw_blocks_a, raw_blocks_b, num_classes=4):
        super().__init__()
        self.stem = AdaptiveStem(out_channels=64)
        stages_c = [64, 128, 256, 512]
        stages_res = [32, 16, 8, 4]

        self.slots = nn.ModuleList()
        self.transitions = nn.ModuleList()

        for i in range(4):
            ia, oa = self._get_channels(raw_blocks_a[i])
            ib, ob = self._get_channels(raw_blocks_b[i])

            slot = RecursiveSlot(
                ssu_a=SSU(raw_blocks_a[i], ia, oa, stages_c[i], stages_res[i], stages_res[i]),
                ssu_b=SSU(raw_blocks_b[i], ib, ob, stages_c[i], stages_res[i], stages_res[i]),
                std_c=stages_c[i], std_res=stages_res[i]
            )
            self.slots.append(slot)

            if i < 3:
                self.transitions.append(TransitionLayer(stages_c[i], stages_c[i + 1]))

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        h = self.stem(x)
        for i in range(4):
            h = self.slots[i](h, raw_image=x if i == 0 else None)
            if i < 3:
                h = self.transitions[i](h)
        return self.classifier(h)