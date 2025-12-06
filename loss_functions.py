import torch
import torch.nn as nn
import torch.nn.functional as F
from vgg_extractor import VGGFeatureExtractor  # 导入成员A的特征提取器

# 初始化特征提取器（复用成员A的成果）
extractor = VGGFeatureExtractor()
# 定义内容层和风格层（必须和成员A保持一致）
CONTENT_LAYER = [22]
STYLE_LAYERS = [0, 5, 10, 19, 28]
# 定义风格权重（可调整，值越大风格越明显）
STYLE_WEIGHTS = {0: 1.0, 5: 0.8, 10: 0.6, 19: 0.4, 28: 0.2}


class StyleTransferLoss(nn.Module):
    def __init__(self, content_img, style_img):
        super(StyleTransferLoss, self).__init__()
        # 1. 预处理内容图和风格图（需和成员A的预处理一致）
        self.content_img = content_img.to(extractor.device)
        self.style_img = style_img.to(extractor.device)
        
        # 2. 提取内容图和风格图的特征（复用成员A的提取器）
        self.content_features = extractor(self.content_img, CONTENT_LAYER)
        self.style_features = extractor(self.style_img, STYLE_LAYERS)
        
        # 3. 预计算风格图的Gram矩阵（避免重复计算，加速训练）
        self.style_grams = {
            layer: self.gram_matrix(feat) 
            for layer, feat in self.style_features.items()
        }

    def gram_matrix(self, x):
        """计算特征图的Gram矩阵（风格特征的核心表示）"""
        batch_size, channels, height, width = x.size()
        # 展平特征图：(batch_size, channels, height*width)
        x = x.view(batch_size, channels, height * width)
        # 计算Gram矩阵：(channels, channels)，表示通道间的相关性
        gram = torch.bmm(x, x.transpose(1, 2))  # 批量矩阵乘法
        # 归一化（避免尺寸影响）
        return gram / (channels * height * width)

    def forward(self, generated_img):
        """计算生成图的总损失"""
        # 1. 提取生成图的特征
        generated_features = extractor(generated_img, CONTENT_LAYER + STYLE_LAYERS)
        
        # 2. 计算内容损失（仅用内容层）
        content_loss = 0.0
        generated_content = generated_features[CONTENT_LAYER[0]]
        target_content = self.content_features[CONTENT_LAYER[0]]
        content_loss = F.mse_loss(generated_content, target_content)  # MSE损失
        
        # 3. 计算风格损失（累加所有风格层）
        style_loss = 0.0
        for layer in STYLE_LAYERS:
            generated_style = generated_features[layer]
            generated_gram = self.gram_matrix(generated_style)
            target_gram = self.style_grams[layer]
            # 按层权重累加MSE损失
            style_loss += STYLE_WEIGHTS[layer] * F.mse_loss(generated_gram, target_gram)
        
        # 4. 定义总损失（内容损失+风格损失，权重可调整）
        total_loss = 1.0 * content_loss + 1e6 * style_loss  # 风格权重通常远大于内容
        return total_loss


    
if __name__ == "__main__":
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 确保device定义
    
    # 生成模拟的内容图、风格图、生成图（移到同一设备）
    content_img = torch.randn(1, 3, 256, 256).to(device)
    style_img = torch.randn(1, 3, 256, 256).to(device)
   # 修改后（先创建叶子Tensor，再移动设备，保留叶子属性）
    generated_img = torch.randn(1, 3, 256, 256, device=device, requires_grad=True)
    
    # 初始化损失函数
    criterion = StyleTransferLoss(content_img, style_img)
    
    # 计算损失
    loss = criterion(generated_img)
    print(f"初始总损失：{loss.item()}")
    
    # 测试反向传播
    loss.backward()
    print(f"生成图的梯度是否存在：{generated_img.grad is not None}")