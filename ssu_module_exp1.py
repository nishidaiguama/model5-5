#实验一版本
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
    """纯净版适配器：仅用 1x1 和 3x3 卷积做基础流形对齐，无注意力机制"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    def forward(self, x):
        return self.adapter(x)

class SSU(nn.Module):
    def __init__(self, raw_block, in_c, out_c, std_c, raw_res, std_res):
        super().__init__()
        self.raw_block = raw_block
        for param in self.raw_block.parameters():
            param.requires_grad = False  # 严格冻结
        self.raw_res = raw_res
        self.std_res = std_res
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
            if self.raw_res != self.std_res:
                x_raw = F.interpolate(x_raw, size=(self.raw_res, self.raw_res), mode='bilinear', align_corners=False)
        y_raw = self.raw_block(x_raw)
        if y_raw.shape[-1] != self.std_res:
            y_raw = F.interpolate(y_raw, size=(self.std_res, self.std_res), mode='bilinear', align_corners=False)
        return self.phi_out(y_raw)

class RecursiveSlot(nn.Module):
    """纯净版路由：遵循第一阶段路线的软路由（Softmax）"""
    def __init__(self, ssu_a, ssu_b, std_c, std_res):
        super().__init__()
        self.ssu_a = ssu_a
        self.ssu_b = ssu_b
        self.gate_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(std_c, std_c // 4, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(std_c // 4, std_c * 2, bias=False)
        )
        self.norm = nn.GroupNorm(1, std_c)
        self.gelu = nn.GELU()

    def forward(self, h_prev, raw_image=None):
        b, c, _, _ = h_prev.shape
        logits = self.gate_mlp(h_prev).view(b, 2, c, 1, 1)
        lam = F.softmax(logits, dim=1)
        lam_a, lam_b = lam[:, 0, ...], lam[:, 1, ...]
        out_a, out_b = self.ssu_a(h_prev, raw_image), self.ssu_b(h_prev, raw_image)
        h_t = h_prev + (lam_a * out_a) + (lam_b * out_b)
        return self.gelu(self.norm(h_t))

class TransitionLayer(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.downsample(x)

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

        # 纯净版分类器：无瓶颈，直接输出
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