# -*- coding: utf-8 -*-
import re
import os

files = [
    'assemble_cross_family.py',
    'evaluate_per_class1.py',
    'evaluate_per_class2.py',
    'evaluate_per_class3.py',
    'finetune_resnet_strict.py',
    'finetune_cross_family.py',
    'train_phase3_vgg_strict.py',
    'extract_resnet_pure_sri.py',
    'extract_mobilenet_pure_sri.py',
    'extract_vgg_sri.py',
    'assemble_resnet_strict.py'
]

for filename in files:
    filepath = os.path.join('d:\\zwj\\Model-LEGO-main', filename)
    try:
        # 使用 latin-1 编码读取（它可以读取任何字节）
        with open(filepath, 'r', encoding='latin-1') as f:
            content = f.read()
        
        # 替换 torch.load，添加 weights_only=False
        content = re.sub(
            r'torch\.load\(([^)]*map_location[^)]*)\)',
            lambda m: 'torch.load(' + m.group(1) + ', weights_only=False)',
            content
        )
        
        # 写回时使用 utf-8
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f'Fixed: {filename}')
    except Exception as e:
        print(f'Error fixing {filename}: {e}')

print('\nAll files fixed!')
