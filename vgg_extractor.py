import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import VGG19_Weights

# 定义设备（自动选择GPU/CPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class VGGFeatureExtractor(nn.Module):
    def __init__(self):
        super(VGGFeatureExtractor, self).__init__()
        # 加载预训练VGG19（使用新的weights参数，自动下载权重）
        vgg19 = models.vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        self.vgg_features = vgg19.features  # 仅保留卷积+池化层
        
        # 冻结所有参数（仅用于特征提取）
        for param in self.vgg_features.parameters():
            param.requires_grad = False
        
        # 移到指定设备
        self.device = device  # 新增：把device设为类的属性
        self.vgg_features = self.vgg_features.to(self.device)  # 这里也改成self.device

    def forward(self, x, target_layers):
        """提取指定层的特征图"""
        features = {}
        current_x = x
        for layer_idx, layer in enumerate(self.vgg_features):
            current_x = layer(current_x)
            if layer_idx in target_layers:
                features[layer_idx] = current_x
                if len(features) == len(target_layers):
                    break  # 提前终止，减少计算
        return features

# 测试代码
if __name__ == "__main__":
    # 初始化提取器（首次运行会自动下载权重，后续直接加载缓存）
    extractor = VGGFeatureExtractor()
    print("VGG特征提取器初始化完成！")
    
    # 生成测试输入（模拟预处理后的图像）
    test_img = torch.randn(1, 3, 256, 256).to(device)
    
    # 定义要提取的层（内容层+风格层）
    target_layers = [22, 0, 5, 10, 19, 28]
    
    # 提取特征
    extracted_feats = extractor(test_img, target_layers)
    
    # 打印特征形状
    print("\n提取的特征形状：")
    for layer_idx, feat in extracted_feats.items():
        print(f"层{layer_idx}：{feat.shape}")