import torch
import torch.optim as optim
import os  # 新增：用于创建文件夹
from utils import load_image, denormalize
from loss_functions import StyleTransferLoss
from torchvision.utils import save_image

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 新增：自动创建results文件夹（适配你的目录结构）
os.makedirs("./style_transfer_c/results", exist_ok=True)

# 1. 加载内容图和风格图（路径已适配你的目录）
content_path = "./style_transfer_c/data/content.jpg"
style_path = "./style_transfer_c/data/style.jpg"
content_img = load_image(content_path)  # load_image内部已移到指定设备，无需重复to(device)
style_img = load_image(style_path)

# 2. 初始化生成图（以内容图为起点，加速收敛）
generated_img = content_img.clone().requires_grad_(True)

# 3. 初始化损失函数和优化器
criterion = StyleTransferLoss(content_img, style_img)
optimizer = optim.LBFGS([generated_img], max_iter=20)  # LBFGS优化器适合风格迁移

# 4. 训练循环
num_steps = 700  # 训练步数（可调整）
for step in range(num_steps):
    # 定义闭包函数（LBFGS要求）
    def closure():
        optimizer.zero_grad()  # 清空梯度
        loss = criterion(generated_img)  # 计算损失
        loss.backward()  # 反向传播
        if step % 50 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")
        return loss
    
    # 优化一步
    optimizer.step(closure)
    
    # 每100步保存生成图（修正保存路径）
    if step % 100 == 0:
        denorm_img = denormalize(generated_img)
        save_image(denorm_img, f"./style_transfer_c/results/generated_step_{step}.png")

# 保存最终结果（修正保存路径）
denorm_img = denormalize(generated_img)
save_image(denorm_img, "./style_transfer_c/results/final_result.png")
print("训练完成！结果保存在style_transfer_c/results文件夹中")