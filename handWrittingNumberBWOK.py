##################################################################
# Author: Mang Zhang (IvanCheung)
# Date: 2026-12-01
# Description: 从 MNIST 数据集加载商品类别，样本，进行文本到图像生成。
# Version: 0.0.1
# License: Apache License 2.0
# Github: github.com/13692277450
# Email: m13692277450@outlook.com
# Mobile: +86-13692277450
# Website: www.percyai.com, www.pavogroup.top
#################################################################

import os                                                    # 导入操作系统模块，用于设置环境变量和路径操作
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"                  # 允许重复加载 OpenMP，避免 macOS/Linux 上崩溃

import swanlab
import torch                                                 # 导入 PyTorch 主库，提供张量和自动求导
import torch.nn as nn                                        # 导入神经网络模块，包含各类层
import torch.nn.functional as F                              # 导入函数式接口，如 mse_loss、pixel_shuffle
import matplotlib.pyplot as plt                              # 导入绘图库，用于保存和显示生成图像
import math                                                  # 导入数学库，用于余弦调度计算
from torch.utils.data import DataLoader                      # 导入数据加载器，按 batch 迭代数据集
from torchvision import datasets, transforms                 # 导入 torchvision 数据集和图像变换
from torch.optim.lr_scheduler import LambdaLR                # 导入 LambdaLR，用于自定义学习率调度
from datetime import datetime                                # 导入时间模块，记录训练耗时

# ===================== 全局配置（放到最前面） =====================
torch.manual_seed(44)                                        # 固定 CPU 随机种子，保证可复现
torch.cuda.manual_seed_all(44)                               # 固定所有 GPU 的随机种子

train_model = True                                          # 是否执行训练流程
test_model = False                                            # 是否执行测试/推理流程
resume_train = False                                         # 是否从 checkpoint 继续训练

ckpt_dir = "./"                                              # checkpoint 和预览图保存目录
os.makedirs(ckpt_dir, exist_ok=True)                         # 如果目录不存在则创建
train_saved_model_name = "epoch_txt2FahionMNIST.pth"            # 默认模型文件名
ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)         # 拼接完整 checkpoint 路径

img_size = 28                                                # 图像尺寸，MNIST 是 28×28
img_ch = 1                                                   # 图像通道数，MNIST 是单通道灰度图
patch_size = 4                                               # DiT 把图像切成 4×4 的 patch
text_dim = 128                                               # 文本条件向量维度
T = 1000                                                     # 扩散总时间步数
batch_size = 64                                              # 每个 batch 的样本数
epochs = 300                                                 # 训练总轮数
lr = 3e-4                                                    # Adam 初始学习率
warmup_ratio = 0.05                                          # 前 5% 的步数用于学习率 warmup
ema_decay = 0.999                                            # EMA 指数移动平均衰减系数
clip_norm = 1.0                                              # 梯度裁剪范数阈值

# 初始化 SwanLab 项目
swanlab.init(
    # 设置项目名
    project="Text2Image-HandWrittingNumberBWOK",
    
    # 设置超参数
    config={
        "learning_rate": 0.02,
        "architecture": "CNN",
        "dataset": "CIFAR-100",
        "epochs": 10
    }
)

# ---------------------- 层归一化 ----------------------
class LayerNormNoAffine(nn.Module):                          # 定义无仿射参数的 LayerNorm
    def __init__(self, dim, eps=1e-5):                       # 构造函数，dim 是特征维度，eps 防止除零
        super().__init__()                                   # 调用父类初始化
        self.eps = eps                                       # 保存 eps

    def forward(self, x):                                    # 前向传播，x 形状 [B, N, dim] 或 [B, dim]
        mean = x.mean(dim=-1, keepdim=True)                  # 沿最后一维求均值
        var = x.var(dim=-1, keepdim=True, unbiased=False)    # 求有偏方差，与 PyTorch LayerNorm 对齐
        return (x - mean) / torch.sqrt(var + self.eps)       # 标准化输出

# ---------------------- 多头自注意力 ----------------------
class MultiHeadSelfAttention(nn.Module):                     # 手写多头自注意力，支持 batch_first
    def __init__(self, dim, num_heads, dropout=0.0):         # 构造函数，dim 是模型维度，num_heads 是头数
        super().__init__()                                   # 调用父类初始化
        assert dim % num_heads == 0                          # 确保 dim 能被头数整除
        self.dim = dim                                       # 保存模型维度
        self.num_heads = num_heads                           # 保存头数
        self.head_dim = dim // num_heads                     # 计算每个头的维度
        self.scale = self.head_dim ** -0.5                   # 缩放因子 1/sqrt(head_dim)

        self.q_proj = nn.Linear(dim, dim)                    # Q 投影层
        self.k_proj = nn.Linear(dim, dim)                    # K 投影层
        self.v_proj = nn.Linear(dim, dim)                    # V 投影层
        self.out_proj = nn.Linear(dim, dim)                  # 输出投影层
        self.dropout = nn.Dropout(dropout)                   # dropout 层

    def forward(self, q, k, v, need_weights=False):          # 前向传播，q/k/v 形状 [B, N, dim]
        B, N, _ = q.shape                                    # 解包 batch 和序列长度
        q = self.q_proj(q).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 投影并拆头，得到 [B, H, N, d]
        k = self.k_proj(k).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 同上
        v = self.v_proj(v).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 同上

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # 计算注意力分数 [B, H, N, N]
        attn_probs = F.softmax(attn_scores, dim=-1)          # 沿最后一维 softmax 得到注意力权重
        attn_probs = self.dropout(attn_probs)                # 对权重做 dropout

        out = torch.matmul(attn_probs, v)                    # 加权求和，得到 [B, H, N, d]
        out = out.transpose(1, 2).contiguous().view(B, N, self.dim)  # 合并头，变回 [B, N, dim]
        out = self.out_proj(out)                             # 输出投影
        if need_weights:                                     # 如果调用方需要注意力权重
            return out, attn_probs.mean(dim=1)               # 返回输出和按头平均的权重
        return out, None                                     # 否则返回输出和 None

# ---------------------- 时间嵌入 ----------------------
class SinusoidalTimeEmbedding(nn.Module):                    # 正弦时间嵌入模块
    def __init__(self, dim):                                 # 构造函数，dim 是嵌入维度
        super().__init__()                                   # 调用父类初始化
        self.dim = dim                                       # 保存维度

    def forward(self, t):                                    # 前向传播，t 是形状 [B] 的长整型时间步
        half = self.dim // 2                                 # 半维度，正弦和余弦各占一半
        freqs = torch.exp(                                   # 计算频率缩放因子
            -torch.log(torch.tensor(10000.0))                # log(10000) 作为衰减基准
            * torch.arange(0, half, dtype=torch.float32) / half  # 0 到 half-1 的等差序列并归一化
        ).to(t.device)                                       # 移到 t 所在设备
        args = t[:, None] * freqs[None, :]                   # 时间步与频率外积，得到 [B, half]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # 拼接余弦和正弦，得到 [B, dim]
        if self.dim % 2 == 1:                                # 如果维度是奇数
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)  # 末尾补零
        return emb                                           # 返回 [B, dim] 的时间嵌入

# ---------------------- DiT Block ----------------------
class DiTBlock(nn.Module):                                   # 定义 DiT 的 Transformer 块
    def __init__(self, dim, num_heads, time_dim, text_dim, dropout=0.0):  # 构造函数
        super().__init__()                                   # 调用父类初始化
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)  # 第一层 LayerNorm，关闭仿射
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout=dropout)  # 多头自注意力
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)  # 第二层 LayerNorm，关闭仿射
        self.mlp = nn.Sequential(                            # 前馈网络
            nn.Linear(dim, dim * 4),                         # 升维到 4 倍
            nn.GELU(),                                       # GELU 激活
            nn.Linear(dim * 4, dim),                         # 降回原维度
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim * 6))  # 时间条件投影，输出 6 组调制参数
        self.text_mlp = nn.Sequential(nn.SiLU(), nn.Linear(text_dim, dim * 2))  # 文本条件投影，输出 2 组偏置

    def forward(self, x, t_emb, text_emb):                   # 前向传播，x 是 token 序列 [B, N, dim]
        t_params = self.time_mlp(t_emb).chunk(6, dim=-1)     # 切成 6 组调制参数
        t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = t_params  # 解包
        txt_bias = self.text_mlp(text_emb)                   # 文本条件生成偏置
        txt_bias1, txt_bias2 = txt_bias.chunk(2, dim=-1)     # 切成两组偏置

        h = self.norm1(x)                                    # 第一层 LayerNorm
        h = h * (1 + t_scale1[:, None, :]) + t_shift1[:, None, :] + txt_bias1[:, None, :]  # 应用调制和文本偏置
        attn_out, _ = self.attn(h, h, h)                     # 自注意力
        x = x + t_gate1[:, None, :] * attn_out               # 门控残差连接

        h = self.norm2(x)                                    # 第二层 LayerNorm
        h = h * (1 + t_scale2[:, None, :]) + t_shift2[:, None, :] + txt_bias2[:, None, :]  # 应用第二组调制
        h = self.mlp(h)                                      # 前馈网络
        x = x + t_gate2[:, None, :] * h                      # 门控残差连接
        return x                                             # 返回更新后的 token 序列

# ---------------------- TinyDiT 主干（修复 patch 还原） ----------------------
class TinyDiT(nn.Module):                                    # 定义小型 DiT 主干
    def __init__(self, img_size=28, patch_size=4, img_ch=1, dim=128,
                depth=4, num_heads=4, time_dim=128, text_dim=128):  # 构造函数
        super().__init__()                                   # 调用父类初始化
        assert img_size % patch_size == 0                    # 确保图像能整除切块
        self.img_size = img_size                             # 保存图像尺寸
        self.patch_size = patch_size                         # 保存 patch 尺寸
        self.hw = img_size // patch_size                     # 空间网格边长
        self.num_patches = self.hw * self.hw                 # patch 总数
        self.patch_dim = img_ch * patch_size * patch_size    # 每个 patch 展平后的维度

        self.patchify = nn.Conv2d(img_ch, dim, kernel_size=patch_size, stride=patch_size)  # 切块并映射到 dim
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dim))  # 可学习位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)      # 截断正态初始化

        self.time_emb = SinusoidalTimeEmbedding(time_dim)    # 正弦时间嵌入
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, time_dim))  # 时间嵌入投影
        self.text_proj = nn.Linear(text_dim, text_dim)       # 文本嵌入投影

        self.blocks = nn.ModuleList([                        # 堆叠 DiTBlock
            DiTBlock(dim, num_heads, time_dim, text_dim)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)  # 最终 LayerNorm
        self.final_linear = nn.Linear(dim, self.patch_dim)   # 把 token 映射回 patch 像素维度

    def forward(self, x, t, text_emb):                       # 前向传播，x 是加噪图像
        B, C, H, W = x.shape                                 # 解包形状
        x = self.patchify(x)                                 # 切块并映射到 dim
        x = x.flatten(2).transpose(1, 2)                     # 展平成 token 序列 [B, N, dim]
        x = x + self.pos_embed                               # 加位置编码

        t_emb = self.time_emb(t)                             # 时间步编码
        t_emb = self.time_proj(t_emb)                        # 时间嵌入投影
        txt_emb = self.text_proj(text_emb)                   # 文本嵌入投影

        for block in self.blocks:                            # 通过每个 DiTBlock
            x = block(x, t_emb, txt_emb)

        x = self.final_norm(x)                               # 最终 LayerNorm
        x = self.final_linear(x)                             # 映射回 patch 维度 [B, N, patch_dim]

        x = x.view(B, self.hw, self.hw, self.patch_dim)      # 拆成空间网格
        x = x.permute(0, 3, 1, 2)                            # 调整维度为 [B, patch_dim, hw, hw]
        x = F.pixel_shuffle(x, self.patch_size)              # 还原成 [B, C, H, W]
        return x                                             # 返回噪声预测

# ---------------------- 扩散调度 + DDIM 采样 ----------------------
class SimpleDiffusion:                                       # 扩散调度类
    def __init__(self, T=200, beta_start=3e-4, beta_end=0.02, device="cpu"):  # 构造函数
        self.T = T                                           # 总时间步数
        self.device = device                                 # 设备
        self.beta = torch.linspace(beta_start, beta_end, T, device=device)  # 线性 beta 序列
        self.alpha = 1 - self.beta                           # alpha = 1 - beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)    # alpha 累积乘积

    def add_noise(self, x0, t):                              # 加噪函数
        a_bar = self.alpha_bar[t][:, None, None, None]       # 取出 alpha_bar 并扩展为 [B,1,1,1]
        noise = torch.randn_like(x0)                         # 生成高斯噪声
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise  # 加噪公式
        return xt, noise                                     # 返回加噪图像和真实噪声

    @torch.no_grad()                                         # 采样不需要梯度
    def ddim_sample(self, model, text_emb, shape, steps=50, eta=0.0):  # DDIM 采样
        B = shape[0]                                         # batch 大小
        x = torch.randn(shape, device=self.device)           # 初始纯高斯噪声
        seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=self.device)  # 采样时间步序列
        for i in range(steps):                               # 逐步去噪
            t = seq[i]                                       # 当前时间步
            t_batch = torch.full((B,), t, device=self.device, dtype=torch.long)  # pyright: ignore[reportCallIssue, reportArgumentType] # batch 化时间步
            pred_noise = model(x, t_batch, text_emb)         # 模型预测噪声
            alpha_bar = self.alpha_bar[t]                    # 当前 alpha_bar
            alpha_bar_next = self.alpha_bar[seq[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)  # 下一步 alpha_bar
            sigma = eta * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next))  # 随机项标准差
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)  # 预测干净图像
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise  # 确定性方向项
            x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt  # 更新 x
            if sigma > 0:                                    # 如果 eta > 0
                x = x + sigma * torch.randn_like(x)          # 加回随机噪声
        return x                                             # 返回生成图像

# ---------------------- 文本编码器 ----------------------
class ToyTextEncoder(nn.Module):                             # 简化文本编码器，按类别查表
    def __init__(self, num_classes=10, embed_dim=128):       # 10 个类别，128 维
        super().__init__()                                   # 调用父类初始化
        self.emb = nn.Embedding(num_classes, embed_dim)      # 类别 embedding 表

    def forward(self, token_ids):                            # 前向传播
        return self.emb(token_ids)                           # 查表返回 [B, embed_dim]

# ---------------------- EMA 工具 ----------------------
class EMA:                                                   # 指数移动平均
    def __init__(self, model, decay=0.999):                  # 构造函数
        self.model = model                                   # 被跟踪的模型
        self.decay = decay                                   # 衰减系数
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}  # 初始化 shadow 权重

    @torch.no_grad()                                         # 不需要梯度
    def update(self):                                        # 更新 shadow
        for k, v in self.model.state_dict().items():         # 遍历模型参数
            self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v  # EMA 更新

    @torch.no_grad()                                         # 不需要梯度
    def apply(self):                                         # 把 shadow 应用到模型
        self.model.load_state_dict(self.shadow)              # 加载 shadow 权重

# ---------------------- 学习率调度 ----------------------
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):  # warmup + cosine
    def lr_lambda(current_step):                             # 返回倍率
        if current_step < num_warmup_steps:                  # warmup 阶段
            return float(current_step) / float(max(1, num_warmup_steps))  # 线性升温
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))  # 进度
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))  # cosine 衰减到 5%
    return LambdaLR(optimizer, lr_lambda)                    # 返回调度器

# ---------------------- 训练主函数 ----------------------
def main():                                                  # 主函数
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    torch.set_num_threads(4)                                 # 设置 CPU 线程数

    transform = transforms.Compose([                         # 图像预处理
        transforms.ToTensor(),                               # 转张量 [0,1]
        transforms.Normalize([0.5], [0.5]),                  # 归一化到 [-1,1]
    ])
    # dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)  # 加载 MNIST
    dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)  # 数据加载器

    model = TinyDiT(img_size=img_size, patch_size=patch_size, img_ch=img_ch, dim=128,
                    depth=4, num_heads=4, time_dim=128, text_dim=text_dim).to(device)  # 实例化 DiT
    text_encoder = ToyTextEncoder(num_classes=10, embed_dim=text_dim).to(device)  # 文本编码器
    diffusion = SimpleDiffusion(T=T, device=device)          # 扩散调度器

    ema = EMA(model, decay=ema_decay)                        # EMA 工具
    params = list(model.parameters()) + list(text_encoder.parameters())  # 全部可训练参数
    optimizer = torch.optim.Adam(params, lr=lr)              # Adam 优化器

    steps_per_epoch = len(loader)                            # 每 epoch 步数
    total_steps = epochs * steps_per_epoch                   # 总步数
    warmup_steps = int(warmup_ratio * total_steps)           # warmup 步数
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)  # 学习率调度

    gstep = 0                                                # 全局步数
    start_time = datetime.now()                              # 训练开始时间

    if train_model:                                          # 如果开启训练
        model.train()                                        # 模型训练模式
        text_encoder.train()                                 # 文本编码器训练模式
        start_epoch = 0                                      # 起始 epoch

        if resume_train:                                     # 如果续训
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)  # 加载 checkpoint
            model.load_state_dict(ckpt["model"], strict=True)  # 加载模型权重
            text_encoder.load_state_dict(ckpt["text_encoder"], strict=True)  # 加载文本编码器
            optimizer.load_state_dict(ckpt["optimizer"])     # 加载优化器状态
            scheduler.load_state_dict(ckpt["scheduler"])     # 加载调度器状态
            start_epoch = ckpt["epoch"] + 1                  # 从下一 epoch 开始
            gstep = ckpt["gstep"]                            # 恢复全局步数
            ema.shadow = ckpt["ema"]                         # 恢复 EMA

        for epoch in range(start_epoch, epochs):             # 遍历 epoch
            total_loss = 0.0                                 # 累计 loss
            for x, labels in loader:                         # 遍历 batch
                x = x.to(device)                             # 图像移到设备
                labels = labels.to(device)                   # 标签移到设备

                t = torch.randint(0, T, (x.size(0),), device=device, dtype=torch.long)  # 随机时间步
                xt, noise = diffusion.add_noise(x, t)        # 加噪
                text_emb = text_encoder(labels)              # 文本条件

                pred = model(xt, t, text_emb)                # 模型预测噪声
                loss = F.mse_loss(pred, noise)               # MSE loss

                optimizer.zero_grad()                        # 清梯度
                loss.backward()                              # 反向传播
                torch.nn.utils.clip_grad_norm_(params, clip_norm)  # 梯度裁剪
                optimizer.step()                             # 更新参数
                scheduler.step()                             # 更新学习率
                ema.update()                                 # 更新 EMA
                gstep += 1                                   # 全局步数 +1

                total_loss += loss.item() * x.size(0)        # 累加 loss

                if gstep % 100 == 0:                        # 每 1000 步打印
                    print(f"gStep: {gstep}/{total_steps} loss: {loss.item():.6f} LR: {scheduler.get_last_lr()[0]:.6f} epoch+1:{epoch+1}")
                    print(f"Time now: {datetime.now()} || Time spend: {datetime.now() - start_time}\n")  # 输出当前时间和从训练开始累计的耗时。
                    swanlab.log({"loss": loss.item(), "lr": scheduler.get_last_lr()[0], "epoch": epoch+1})  # 记录训练指标


            avg_loss = total_loss / len(dataset)             # 本轮平均 loss
            print(f"Epoch {epoch+1}/{epochs}, avg_loss = {avg_loss:.6f}")

            if (epoch + 1) % 50 == 0:                        # 每 50 epoch 保存和预览
                torch.save({                                 # 保存 checkpoint
                    "model": model.state_dict(),
                    "text_encoder": text_encoder.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema.shadow,
                    "epoch": epoch,
                    "gstep": gstep,
                }, os.path.join(ckpt_dir, f"epoch_{epoch}_{train_saved_model_name}"))
                print(f"Saved checkpoint at epoch {epoch}")

                ema.apply()                                  # 应用 EMA 权重
                model.eval()                                 # 评估模式
                text_encoder.eval()                          # 评估模式
                with torch.no_grad():                        # 不计算梯度
                    fig, axs = plt.subplots(2, 5, figsize=(10, 4))  # 2×5 预览图
                    for cls in range(10):                    # 遍历 10 个类别
                        tid = torch.tensor([cls], device=device, dtype=torch.long)  # 类别 token
                        emb = text_encoder(tid)              # 类别 embedding
                        img = diffusion.ddim_sample(model, emb, shape=(1, 1, 28, 28), steps=50)  # 采样
                        img = (img.clamp(-1, 1) + 1) / 2     # 映射到 [0,1]
                        axs[cls // 5][cls % 5].imshow(img[0, 0].cpu().numpy(), cmap="gray")  # 显示
                        axs[cls // 5][cls % 5].set_title(str(cls))  # 标题
                        axs[cls // 5][cls % 5].axis("off")   # 关坐标轴
                    plt.savefig(os.path.join(ckpt_dir, f"preview_epoch_{epoch}.png"), dpi=150, bbox_inches="tight")  # 保存预览
                    print(f"Preview saved to {os.path.join(ckpt_dir, f'preview_epoch_{epoch}.png')}")
                    plt.close()                              # 关闭 figure
                model.train()                                # 回到训练模式
                text_encoder.train()                         # 回到训练模式

        torch.save({                                         # 训练结束保存最终模型
            "model": model.state_dict(),
            "text_encoder": text_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "ema": ema.shadow,
            "epoch": epochs - 1,
            "gstep": gstep,
        }, ckpt_path)
        print(f"Final saved to {ckpt_path}, total time: {datetime.now() - start_time}")
        swanlab.finish()

    if test_model:                                           # 如果开启测试
        word_to_class = {                                    # 英文数字词到类别 ID 的映射
            "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        }
        prompt = "six"                                     # 测试提示词
        cls_id = word_to_class[prompt]                       # 映射为类别 ID
        token_ids = torch.tensor([cls_id], device=device, dtype=torch.long)  # 类别 token

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)  # 加载 checkpoint
        model.load_state_dict(ckpt["model"], strict=True)    # 加载模型权重
        text_encoder.load_state_dict(ckpt["text_encoder"], strict=True)  # 加载文本编码器
        ema.shadow = ckpt["ema"]                             # 恢复 EMA
        ema.apply()                                          # 应用 EMA

        model.eval()                                         # 评估模式
        text_encoder.eval()                                  # 评估模式
        with torch.no_grad():                                # 不计算梯度
            txt_emb = text_encoder(token_ids)                # 文本 embedding
            img = diffusion.ddim_sample(model, txt_emb, shape=(1, img_ch, img_size, img_size), steps=50)  # 采样

        img = img.clamp(-1, 1)                               # 裁剪到 [-1,1]
        img = (img + 1) / 2                                  # 映射到 [0,1]
        img = img[0, 0].cpu().numpy()                        # 取第一张单通道图转 numpy

        plt.imshow(img, cmap="gray")                         # 显示灰度图
        plt.title(f"Generated for prompt: '{prompt}'")       # 标题
        plt.axis("off")                                      # 关坐标轴
        plt.savefig("txt2mnist_output.png", dpi=150, bbox_inches="tight")  # 保存
        print("图片已保存为 txt2mnist_output.png")
        plt.show()                                           # 弹窗显示

# if __name__ == "__main__":                                 # 如果直接运行
#     main()                                                 # 调用主函数
main()                                                       # 直接调用主函数


###############################################无注释########################################

# import os
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import matplotlib.pyplot as plt
# import math
# from torch.utils.data import DataLoader
# from torchvision import datasets, transforms
# from torch.optim.lr_scheduler import LambdaLR
# from datetime import datetime

# # ===================== 全局配置（放到最前面） =====================
# os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
# torch.manual_seed(44)
# torch.cuda.manual_seed_all(44)

# train_model = False
# test_model = True
# resume_train = False

# # ckpt_dir = "./ckpt"
# ckpt_dir = "./"

# os.makedirs(ckpt_dir, exist_ok=True)
# # train_saved_model_name = "txt2ImageMNIST.pth"
# train_saved_model_name = "epoch_199_txt2ImageMNIST.pth"

# ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)

# img_size = 28
# img_ch = 1
# patch_size = 4
# text_dim = 128
# T = 1000
# batch_size = 64
# epochs = 300
# lr = 3e-4
# warmup_ratio = 0.05
# ema_decay = 0.999
# clip_norm = 1.0

# # ---------------------- 层归一化 ----------------------
# class LayerNormNoAffine(nn.Module):
#     def __init__(self, dim, eps=1e-5):
#         super().__init__()
#         self.eps = eps

#     def forward(self, x):
#         mean = x.mean(dim=-1, keepdim=True)
#         var = x.var(dim=-1, keepdim=True, unbiased=False)
#         return (x - mean) / torch.sqrt(var + self.eps)

# # ---------------------- 多头自注意力 ----------------------
# class MultiHeadSelfAttention(nn.Module):
#     def __init__(self, dim, num_heads, dropout=0.0):
#         super().__init__()
#         assert dim % num_heads == 0
#         self.dim = dim
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads
#         self.scale = self.head_dim ** -0.5

#         self.q_proj = nn.Linear(dim, dim)
#         self.k_proj = nn.Linear(dim, dim)
#         self.v_proj = nn.Linear(dim, dim)
#         self.out_proj = nn.Linear(dim, dim)
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, q, k, v, need_weights=False):
#         B, N, _ = q.shape
#         q = self.q_proj(q).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
#         k = self.k_proj(k).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
#         v = self.v_proj(v).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

#         attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
#         attn_probs = F.softmax(attn_scores, dim=-1)
#         attn_probs = self.dropout(attn_probs)

#         out = torch.matmul(attn_probs, v)
#         out = out.transpose(1, 2).contiguous().view(B, N, self.dim)
#         out = self.out_proj(out)
#         if need_weights:
#             return out, attn_probs.mean(dim=1)
#         return out, None

# # ---------------------- 时间嵌入 ----------------------
# class SinusoidalTimeEmbedding(nn.Module):
#     def __init__(self, dim):
#         super().__init__()
#         self.dim = dim

#     def forward(self, t):
#         half = self.dim // 2
#         freqs = torch.exp(
#             -torch.log(torch.tensor(10000.0))
#             * torch.arange(0, half, dtype=torch.float32) / half
#         ).to(t.device)
#         args = t[:, None] * freqs[None, :]
#         emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
#         if self.dim % 2 == 1:
#             emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
#         return emb

# # ---------------------- DiT Block ----------------------
# class DiTBlock(nn.Module):
#     def __init__(self, dim, num_heads, time_dim, text_dim, dropout=0.0):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
#         self.attn = MultiHeadSelfAttention(dim, num_heads, dropout=dropout)
#         self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
#         self.mlp = nn.Sequential(
#             nn.Linear(dim, dim * 4),
#             nn.GELU(),
#             nn.Linear(dim * 4, dim),
#         )
#         self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim * 6))
#         self.text_mlp = nn.Sequential(nn.SiLU(), nn.Linear(text_dim, dim * 2))

#     def forward(self, x, t_emb, text_emb):
#         t_params = self.time_mlp(t_emb).chunk(6, dim=-1)
#         t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = t_params
#         txt_bias = self.text_mlp(text_emb)
#         txt_bias1, txt_bias2 = txt_bias.chunk(2, dim=-1)

#         h = self.norm1(x)
#         h = h * (1 + t_scale1[:, None, :]) + t_shift1[:, None, :] + txt_bias1[:, None, :]
#         attn_out, _ = self.attn(h, h, h)
#         x = x + t_gate1[:, None, :] * attn_out

#         h = self.norm2(x)
#         h = h * (1 + t_scale2[:, None, :]) + t_shift2[:, None, :] + txt_bias2[:, None, :]
#         h = self.mlp(h)
#         x = x + t_gate2[:, None, :] * h
#         return x

# # ---------------------- TinyDiT 主干（修复 patch 还原） ----------------------
# class TinyDiT(nn.Module):
#     def __init__(self, img_size=28, patch_size=4, img_ch=1, dim=128,
#                 depth=4, num_heads=4, time_dim=128, text_dim=128):
#         super().__init__()
#         assert img_size % patch_size == 0
#         self.img_size = img_size
#         self.patch_size = patch_size
#         self.hw = img_size // patch_size
#         self.num_patches = self.hw * self.hw
#         self.patch_dim = img_ch * patch_size * patch_size

#         self.patchify = nn.Conv2d(img_ch, dim, kernel_size=patch_size, stride=patch_size)
#         self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dim))
#         nn.init.trunc_normal_(self.pos_embed, std=0.02)

#         self.time_emb = SinusoidalTimeEmbedding(time_dim)
#         self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, time_dim))
#         self.text_proj = nn.Linear(text_dim, text_dim)

#         self.blocks = nn.ModuleList([
#             DiTBlock(dim, num_heads, time_dim, text_dim)
#             for _ in range(depth)
#         ])
#         self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
#         self.final_linear = nn.Linear(dim, self.patch_dim)

#     def forward(self, x, t, text_emb):
#         B, C, H, W = x.shape
#         x = self.patchify(x)
#         x = x.flatten(2).transpose(1, 2)
#         x = x + self.pos_embed

#         t_emb = self.time_emb(t)
#         t_emb = self.time_proj(t_emb)
#         txt_emb = self.text_proj(text_emb)

#         for block in self.blocks:
#             x = block(x, t_emb, txt_emb)

#         x = self.final_norm(x)
#         x = self.final_linear(x)  # [B, N, patch_dim]

#         x = x.view(B, self.hw, self.hw, self.patch_dim)
#         x = x.permute(0, 3, 1, 2)
#         x = F.pixel_shuffle(x, self.patch_size)
#         return x

# # ---------------------- 扩散调度 + DDIM 采样 ----------------------
# class SimpleDiffusion:
#     def __init__(self, T=200, beta_start=3e-4, beta_end=0.02, device="cpu"):
#         self.T = T
#         self.device = device
#         self.beta = torch.linspace(beta_start, beta_end, T, device=device)
#         self.alpha = 1 - self.beta
#         self.alpha_bar = torch.cumprod(self.alpha, dim=0)

#     def add_noise(self, x0, t):
#         a_bar = self.alpha_bar[t][:, None, None, None]
#         noise = torch.randn_like(x0)
#         xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise
#         return xt, noise

#     @torch.no_grad()
#     def ddim_sample(self, model, text_emb, shape, steps=50, eta=0.0):
#         B = shape[0]
#         x = torch.randn(shape, device=self.device)
#         seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=self.device)
#         for i in range(steps):
#             t = seq[i]
#             t_batch = torch.full((B,), t, device=self.device, dtype=torch.long) # type: ignore
#             pred_noise = model(x, t_batch, text_emb)
#             alpha_bar = self.alpha_bar[t]
#             alpha_bar_next = self.alpha_bar[seq[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)
#             sigma = eta * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next))
#             pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
#             dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise
#             x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt
#             if sigma > 0:
#                 x = x + sigma * torch.randn_like(x)
#         return x

# # ---------------------- 文本编码器 ----------------------
# class ToyTextEncoder(nn.Module):
#     def __init__(self, num_classes=10, embed_dim=128):
#         super().__init__()
#         self.emb = nn.Embedding(num_classes, embed_dim)

#     def forward(self, token_ids):
#         return self.emb(token_ids)

# # ---------------------- EMA 工具 ----------------------
# class EMA:
#     def __init__(self, model, decay=0.999):
#         self.model = model
#         self.decay = decay
#         self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

#     @torch.no_grad()
#     def update(self):
#         for k, v in self.model.state_dict().items():
#             self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v

#     @torch.no_grad()
#     def apply(self):
#         self.model.load_state_dict(self.shadow)

# # ---------------------- 学习率调度 ----------------------
# def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
#     def lr_lambda(current_step):
#         if current_step < num_warmup_steps:
#             return float(current_step) / float(max(1, num_warmup_steps))
#         progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
#         return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
#     return LambdaLR(optimizer, lr_lambda)

# # ---------------------- 训练主函数 ----------------------
# def main():
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     torch.set_num_threads(4)

#     transform = transforms.Compose([
#         transforms.ToTensor(),
#         transforms.Normalize([0.5], [0.5]),
#     ])
#     dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
#     loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

#     model = TinyDiT(img_size=img_size, patch_size=patch_size, img_ch=img_ch, dim=128,
#                     depth=4, num_heads=4, time_dim=128, text_dim=text_dim).to(device)
#     text_encoder = ToyTextEncoder(num_classes=10, embed_dim=text_dim).to(device)
#     diffusion = SimpleDiffusion(T=T, device=device)

#     ema = EMA(model, decay=ema_decay)
#     params = list(model.parameters()) + list(text_encoder.parameters())
#     optimizer = torch.optim.Adam(params, lr=lr)

#     steps_per_epoch = len(loader)
#     total_steps = epochs * steps_per_epoch
#     warmup_steps = int(warmup_ratio * total_steps)
#     scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

#     gstep = 0
#     start_time = datetime.now()

#     if train_model:
#         model.train()
#         text_encoder.train()
#         start_epoch = 0

#         if resume_train:
#             ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
#             model.load_state_dict(ckpt["model"], strict=True)
#             text_encoder.load_state_dict(ckpt["text_encoder"], strict=True)
#             optimizer.load_state_dict(ckpt["optimizer"])
#             scheduler.load_state_dict(ckpt["scheduler"])
#             start_epoch = ckpt["epoch"] + 1
#             gstep = ckpt["gstep"]
#             ema.shadow = ckpt["ema"]

#         for epoch in range(start_epoch, epochs):
#             total_loss = 0.0
#             for x, labels in loader:
#                 x = x.to(device)
#                 labels = labels.to(device)

#                 t = torch.randint(0, T, (x.size(0),), device=device, dtype=torch.long)
#                 xt, noise = diffusion.add_noise(x, t)
#                 text_emb = text_encoder(labels)

#                 pred = model(xt, t, text_emb)
#                 loss = F.mse_loss(pred, noise)

#                 optimizer.zero_grad()
#                 loss.backward()
#                 torch.nn.utils.clip_grad_norm_(params, clip_norm)
#                 optimizer.step()
#                 scheduler.step()
#                 ema.update()
#                 gstep += 1

#                 total_loss += loss.item() * x.size(0)

#                 if gstep % 1000 == 0:
#                     print(f"gStep: {gstep}/{total_steps} loss: {loss.item():.6f} LR: {scheduler.get_last_lr()[0]:.6f} epoch:{epoch}")

#             avg_loss = total_loss / len(dataset)
#             print(f"Epoch {epoch+1}/{epochs}, avg_loss = {avg_loss:.6f}")

#             # 每 50 轮保存 + 生成预览
#             if (epoch + 1) % 50 == 0:
#                 torch.save({
#                     "model": model.state_dict(),
#                     "text_encoder": text_encoder.state_dict(),
#                     "optimizer": optimizer.state_dict(),
#                     "scheduler": scheduler.state_dict(),
#                     "ema": ema.shadow,
#                     "epoch": epoch,
#                     "gstep": gstep,
#                 }, os.path.join(ckpt_dir, f"epoch_{epoch}_{train_saved_model_name}"))
#                 print(f"Saved checkpoint at epoch {epoch}")

#                 # 生成 0~9 预览
#                 ema.apply()
#                 model.eval()
#                 text_encoder.eval()
#                 with torch.no_grad():
#                     fig, axs = plt.subplots(2, 5, figsize=(10, 4))
#                     for cls in range(10):
#                         tid = torch.tensor([cls], device=device, dtype=torch.long)
#                         emb = text_encoder(tid)
#                         img = diffusion.ddim_sample(model, emb, shape=(1, 1, 28, 28), steps=50)
#                         img = (img.clamp(-1, 1) + 1) / 2
#                         axs[cls // 5][cls % 5].imshow(img[0, 0].cpu().numpy(), cmap="gray")
#                         axs[cls // 5][cls % 5].set_title(str(cls))
#                         axs[cls // 5][cls % 5].axis("off")
#                     plt.savefig(os.path.join(ckpt_dir, f"preview_epoch_{epoch}.png"), dpi=150, bbox_inches="tight")
#                     print(f"Preview saved to {os.path.join(ckpt_dir, f'preview_epoch_{epoch}.png')}")
#                     plt.close()
#                 model.train()
#                 text_encoder.train()

#         torch.save({
#             "model": model.state_dict(),
#             "text_encoder": text_encoder.state_dict(),
#             "optimizer": optimizer.state_dict(),
#             "scheduler": scheduler.state_dict(),
#             "ema": ema.shadow,
#             "epoch": epochs - 1,
#             "gstep": gstep,
#         }, ckpt_path)
#         print(f"Final saved to {ckpt_path}, total time: {datetime.now() - start_time}")

#     if test_model:
#         word_to_class = {
#             "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
#             "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
#         }
#         prompt = "seven"
#         cls_id = word_to_class[prompt]
#         token_ids = torch.tensor([cls_id], device=device, dtype=torch.long)

#         ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
#         model.load_state_dict(ckpt["model"], strict=True)
#         text_encoder.load_state_dict(ckpt["text_encoder"], strict=True)
#         ema.shadow = ckpt["ema"]
#         ema.apply()

#         model.eval()
#         text_encoder.eval()
#         with torch.no_grad():
#             txt_emb = text_encoder(token_ids)
#             img = diffusion.ddim_sample(model, txt_emb, shape=(1, img_ch, img_size, img_size), steps=50)

#         img = img.clamp(-1, 1)
#         img = (img + 1) / 2
#         img = img[0, 0].cpu().numpy()

#         plt.imshow(img, cmap="gray")
#         plt.title(f"Generated for prompt: '{prompt}'")
#         plt.axis("off")
#         plt.savefig("txt2mnist_output.png", dpi=150, bbox_inches="tight")
#         print("图片已保存为 txt2mnist_output.png")
#         plt.show()

# # if __name__ == "__main__":
# #     main()
# main()