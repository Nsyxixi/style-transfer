import torch
from PIL import Image
from utils import load_image, denormalize
import os
from torchvision import transforms

# 设备设置（和训练代码保持一致）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 配置文件路径（和你训练时的路径一致）
content_path = "./style_transfer_c/data/content.jpg"
style_path = "./style_transfer_c/data/style.jpg"
generated_path = "./style_transfer_c/results/final_result.png"  # 训练生成的最终图路径

# 2. 加载并预处理所有图片（统一尺寸）
def load_and_resize(image_path, size=256):
    """加载图片并调整到统一尺寸"""
    if image_path.endswith(".png"):
        # 加载生成的png图（已反归一化）
        img = Image.open(image_path).convert('RGB')
    else:
        # 加载内容/风格图（先归一化再反归一化，还原原始像素）
        img_tensor = load_image(image_path, size=size)
        img_tensor = denormalize(img_tensor)
        # Tensor转PIL图片
        img = transforms.ToPILImage()(img_tensor.squeeze(0))
    
    # 统一调整尺寸（确保三张图大小一致）
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    return img

# 加载三张图并统一尺寸为256×256（可改成512×512）
content_img = load_and_resize(content_path, size=256)
style_img = load_and_resize(style_path, size=256)
generated_img = load_and_resize(generated_path, size=256)

# 3. 横向拼接三张图
# 创建拼接画布（宽度=3*单图宽度，高度=单图高度）
combined_width = 3 * content_img.width
combined_height = content_img.height
combined_img = Image.new('RGB', (combined_width, combined_height))

# 粘贴三张图到画布
combined_img.paste(content_img, (0, 0))  # 内容图在左侧
combined_img.paste(style_img, (content_img.width, 0))  # 风格图在中间
combined_img.paste(generated_img, (2 * content_img.width, 0))  # 生成图在右侧

# 4. 保存拼接后的对比图
save_path = "./style_transfer_c/results/compare_result.png"
combined_img.save(save_path, quality=95)  # quality=95保证高清
print(f"✅ 对比图已保存到：{save_path}")

# 可选：直接显示对比图（需安装matplotlib）
try:
    import matplotlib.pyplot as plt
    plt.imshow(combined_img)
    plt.axis('off')  # 隐藏坐标轴
    plt.title("Content | Style | Generated")
    plt.show()
except ImportError:
    print("提示：若想直接显示图片，可执行 pip install matplotlib")