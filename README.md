图像风格迁移项目（CPU/GPU 通用）
A PyTorch-based Neural Style Transfer Implementation that Supports Both CPU and GPU Acceleration

![alt text](image.png)

![alt text](image-1.png)

![alt text](image-2.png)
项目简介
本项目基于 VGG19 预训练模型实现经典神经风格迁移（Neural Style Transfer），支持自动适配 CPU/GPU 运行环境。无需复杂配置，即可将任意照片（内容图）与艺术画作（风格图）融合，生成兼具内容结构与艺术风格的创意图像。
核心特性：
🖥️ 双端兼容：自动判断硬件环境，无 GPU 也能通过 CPU 训练
🚀 轻量高效：优化模型结构与训练参数，CPU 端也能快速出效果
🎨 灵活可调：支持调整内容 / 风格权重、训练步数、图像尺寸等参数
📊 可视化对比：自动生成内容图、风格图、生成图的三方对比图
效果展示
内容图（Content）	风格图（Style）	生成图（Generated）

![alt text](image-3.png)
注：实际效果可替换为你训练生成的 compare_result.png 图片链接（建议上传到 GitHub 仓库后使用相对路径）
快速开始
1. 环境准备
方式 1：Conda 虚拟环境（推荐）
```
# 1. 克隆仓库
git clone https://github.com/你的用户名/你的仓库名.git
cd 你的仓库名
# 2. 创建并激活虚拟环境
conda create -n style_env python=3.9
conda activate style_env
# 3. 安装依赖
pip install -r requirements.txt
```
方式 2：直接安装依赖
```
git clone https://github.com/你的用户名/你的仓库名.git
cd 你的仓库名
pip install -r requirements.txt
```
1. 准备输入图像
在项目根目录的 style_transfer_c/data/ 文件夹中，放入两张图片：
内容图：命名为 content.jpg（如风景、人像、静物等）
风格图：命名为 style.jpg（如油画、水彩、抽象画等）
图片要求：
格式：支持 JPG/PNG，推荐 JPG
尺寸：无需手动调整，代码会自动缩放（默认 256×256，CPU 端建议保持默认）
1. 运行训练
# 执行训练脚本（自动适配 CPU/GPU）
`python train.py`
1. 查看结果
训练过程中每 100 步会保存中间结果，最终结果保存在 style_transfer_c/results/ 文件夹中：
generated_step_0.png：初始生成图（与内容图一致）
generated_step_100.png/generated_step_200.png：中间训练结果
final_result.png：最终风格迁移结果
compare_result.png：内容图 + 风格图 + 生成图的对比图（需额外运行对比脚本）
1. 生成对比图
`python compare_plot.py`
运行后会在 style_transfer_c/results/ 中生成 compare_result.png，方便直观展示效果。
项目结构说明
```azurepowershell

plaintext
你的仓库名/
├── style_transfer_c/
│   ├── data/               # 输入图像目录（存放 content.jpg 和 style.jpg）
│   ├── results/            # 输出结果目录（自动生成）
│   ├── vgg_extractor.py    # VGG19 特征提取器（成员 A 实现）
│   ├── loss_functions.py   # 内容损失+风格损失计算（成员 B 实现）
│   └── utils.py            # 图像加载、反归一化工具函数
├── train.py                # 核心训练脚本（成员 C 实现，CPU/GPU 兼容）
├── compare_plot.py         # 生成三方对比图脚本
├── requirements.txt        # 项目依赖清单
└── README.md               # 项目说明文档（本文档）
```
参数调整指南（自定义效果）
1. 调整训练参数（train.py）
```python
# 1. 训练步数（CPU 端建议 100-200 步，GPU 端可增至 300-500 步）
num_steps = 200  # 默认为 300，CPU 端建议改为 150

# 2. 图像尺寸（CPU 端建议保持 128-256，增大尺寸会增加计算时间）
# 修改 utils.py 中的 load_image 函数：
def load_image(image_path, size=128):  # 默认为 256，CPU 端可改为 128

# 3. 优化器选择（CPU 端推荐 Adam，GPU 端可保留 LBFGS）
# 原 LBFGS 优化器（GPU 推荐）
optimizer = optim.LBFGS([generated_img])
# 改为 Adam 优化器（CPU 更快）
optimizer = optim.Adam([generated_img], lr=0.01)
```
2. 调整风格 / 内容权重（loss_functions.py）
```python
# 找到 total_loss 计算部分，调整权重比例：
content_weight = 1.0    # 内容保留权重（值越大，越接近原图）
style_weight = 1e5      # 风格迁移权重（值越大，艺术风格越浓郁）
total_loss = content_weight * content_loss + style_weight * style_loss
```
建议组合：
想要突出内容：content_weight=1.0, style_weight=5e4
想要突出风格：content_weight=0.5, style_weight=1.5e5
CPU 端建议：style_weight 不超过 1e5，避免训练时间过长
常见问题解答
Q1：没有 GPU，训练会很慢吗？
A：CPU 端训练速度会比 GPU 慢（256×256 尺寸、200 步约需 5-10 分钟），建议：
减小图像尺寸（如 128×128）
减少训练步数（如 100 步）
使用 Adam 优化器替代 LBFGS
Q2：运行时提示 “找不到文件或目录”？
A：检查以下两点：
输入图像是否放在 style_transfer_c/data/ 目录，且命名正确（content.jpg/style.jpg）
运行命令时是否在项目根目录（而非 style_transfer_c 子目录）
Q3：训练时损失不下降怎么办？
A：可能是权重或优化器参数不合适：
调整 loss_functions.py 中的 style_weight（建议 1e4-1e6 之间）
更换优化器（Adam 比 LBFGS 更稳定，适合 CPU 端）
增大学习率（Adam 优化器可将 lr 改为 0.02）
Q4：首次运行时下载 VGG19 权重很慢？
A：可以手动下载权重文件，放入 PyTorch 缓存目录：
权重下载链接：https://download.pytorch.org/models/vgg19-dcbb9e9d.pth
缓存目录：
Windows：C:\Users\你的用户名\.cache\torch\hub\checkpoints\
Linux/Mac：~/.cache/torch/hub/checkpoints/
技术原理
本项目基于 2015 年论文《A Neural Algorithm of Artistic Style》实现：
特征提取：使用预训练的 VGG19 模型，提取图像的深层特征
内容损失：衡量生成图与内容图在高层特征上的差异（保留内容结构）
风格损失：通过 Gram 矩阵衡量生成图与风格图的风格差异（迁移艺术风格）
优化过程：固定 VGG19 权重，仅优化生成图的像素值，最小化总损失（内容损失 + 风格损失）
贡献者
成员 A：实现 VGG19 特征提取器（vgg_extractor.py）
成员 B：设计内容损失与风格损失函数（loss_functions.py）
成员 C：开发训练循环与 CPU/GPU 兼容适配（train.py）
许可证
本项目基于 MIT 许可证开源，详见 LICENSE 文件（如需添加许可证，可在 GitHub 仓库中创建 LICENSE 文件并选择 MIT 协议）。
致谢
论文参考：《A Neural Algorithm of Artistic Style》
模型基础：PyTorch 官方 VGG19 预训练模型
灵感来源：Leon A. Gatys 的神经风格迁移原始实现