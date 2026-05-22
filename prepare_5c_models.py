import torch
import os
import shutil

def prepare_5c_models():
    print("\n" + "="*50)
    print(">>> 📦 准备5+5类实验的模型权重目录")
    print("="*50)
    
    src_vgg16 = './output/vgg16_cifar10/models/model_ori.pth'
    src_vgg13 = './output/vgg13_cifar10/models/model_ori.pth'
    
    dst_vgg16_dir = './output/vgg16_cifar10_5c_a/models'
    dst_vgg13_dir = './output/vgg13_cifar10_5c_b/models'
    
    os.makedirs(dst_vgg16_dir, exist_ok=True)
    os.makedirs(dst_vgg13_dir, exist_ok=True)
    
    if os.path.exists(src_vgg16):
        shutil.copy(src_vgg16, os.path.join(dst_vgg16_dir, 'model_ori.pth'))
        print(f"✅ 已复制VGG16模型到: {dst_vgg16_dir}")
    else:
        print(f"❌ 找不到源VGG16模型: {src_vgg16}")
        return False
    
    if os.path.exists(src_vgg13):
        shutil.copy(src_vgg13, os.path.join(dst_vgg13_dir, 'model_ori.pth'))
        print(f"✅ 已复制VGG13模型到: {dst_vgg13_dir}")
    else:
        print(f"❌ 找不到源VGG13模型: {src_vgg13}")
        return False
    
    print("\n✅ 模型权重目录准备完成！\n")
    return True

if __name__ == '__main__':
    prepare_5c_models()
