import os
import torch                                    # 导入 PyTorch 主库，提供张量、自动求导等基础功能
import torch.nn as nn                           # 导入神经网络模块，包含 Linear、LayerNorm、Embedding 等层
import torch.nn.functional as F                 # 导入函数式接口，提供 silu、mse_loss 等无状态操作
import matplotlib.pyplot as plt                 # 导入绘图库，用于把生成的图像显示并保存
import math                                     # 导入数学库，用于计算位置编码和 patch 数量
from torch.utils.data import DataLoader         # 导入数据加载器，负责按 batch 迭代数据集
from torchvision import datasets, transforms    # 导入 torchvision 的数据集和图像变换工具
from torch.optim.lr_scheduler import LambdaLR
import math
from datetime import datetime

# ---------------------- 0.1 层归一化层 ----------------------


KMP_DUPLICATE_LIB_OK=True
train_model = False
test_model = False
resume_train = True
train_saved_model_name = "txt2ImageMNIST_ckpt.pth"

# ---------------------- 0.2 层归一化层 ----------------------

class LayerNormNoAffine(nn.Module):             # 手写 LayerNorm，不做可学习的缩放和平移
    def __init__(self, dim, eps=1e-5):          # 构造函数，dim 是特征维度，eps 防止除零
        super().__init__()                      # 调用父类初始化
        self.eps = eps                          # 保存数值稳定项

    def forward(self, x):                       # 前向传播，x 形状 [B, N, dim] 或 [B, dim]
        mean = x.mean(dim=-1, keepdim=True)     # 沿最后一维求均值，保持维度便于广播
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # 沿最后一维求方差，用有偏方差与 PyTorch 一致
        return (x - mean) / torch.sqrt(var + self.eps)  # 标准化后返回，无可学习参数
    
# ---------------------- 0.3 多头自注意力层 ----------------------

class MultiHeadSelfAttention(nn.Module):        # 手写多头自注意力，支持 batch_first
    def __init__(self, dim, num_heads, dropout=0.0):  # 构造函数，dim 是模型维度，num_heads 是头数
        super().__init__()                      # 调用父类初始化
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"  # 确保每个头的维度是整数
        self.dim = dim                          # 保存模型维度
        self.num_heads = num_heads              # 保存头数
        self.head_dim = dim // num_heads        # 计算每个头的维度
        self.scale = self.head_dim ** -0.5      # 计算缩放因子 1/sqrt(head_dim)

        self.q_proj = nn.Linear(dim, dim)       # 查询投影
        self.k_proj = nn.Linear(dim, dim)       # 键投影
        self.v_proj = nn.Linear(dim, dim)       # 值投影
        self.out_proj = nn.Linear(dim, dim)     # 输出投影
        self.dropout = nn.Dropout(dropout)      # dropout 层，作用于注意力权重

    def forward(self, q, k, v, need_weights=False):  # 前向传播，q/k/v 形状 [B, N, dim]
        B, N, _ = q.shape                       # 解包 batch 和序列长度
        q = self.q_proj(q).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 投影并拆头，得到 [B, H, N, d]
        k = self.k_proj(k).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 同上
        v = self.v_proj(v).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 同上

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # 计算注意力分数 [B, H, N, N]
        attn_probs = F.softmax(attn_scores, dim=-1)  # 沿最后一维做 softmax 得到注意力权重
        attn_probs = self.dropout(attn_probs)   # 对注意力权重做 dropout

        out = torch.matmul(attn_probs, v)       # 加权求和，得到 [B, H, N, d]
        out = out.transpose(1, 2).contiguous().view(B, N, self.dim)  # 合并头，变回 [B, N, dim]
        out = self.out_proj(out)                # 输出投影
        if need_weights:                        # 如果调用方需要注意力权重
            return out, attn_probs.mean(dim=1)  # 返回输出和按头平均的权重
        return out, None                        # 否则返回输出和 None，保持接口一致

# ---------------------- 1. 时间嵌入 ----------------------
class SinusoidalTimeEmbedding(nn.Module):       # 定义正弦时间嵌入模块，把整数时间步编码为连续向量
    def __init__(self, dim):                    # 构造函数，dim 是输出嵌入向量的维度
        super().__init__()                      # 调用父类 nn.Module 的初始化，注册模块状态
        self.dim = dim                          # 保存嵌入维度，供 forward 使用

    def forward(self, t):                       # 前向传播，t 是形状 [B] 的长整型时间步张量
        half = self.dim // 2                    # 计算半维度，正弦和余弦各占一半
        freqs = torch.exp(                      # 计算不同频率的缩放因子
            -torch.log(torch.tensor(10000.0))   # 取 log(10000) 作为频率衰减的基准
            * torch.arange(0, half, dtype=torch.float32) / half  # 生成 0 到 half-1 的等差序列并归一化
        ).to(t.device)                          # 把频率张量移动到 t 所在设备，避免设备不匹配
        args = t[:, None] * freqs[None, :]      # 把时间步与频率做外积，得到 [B, half] 的角度矩阵
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # 拼接余弦和正弦，得到 [B, dim]
        if self.dim % 2 == 1:                   # 如果维度是奇数，需要补一列
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)  # 在末尾补零，使维度等于 dim
        return emb                              # 返回形状 [B, dim] 的时间嵌入

# ---------------------- 2. DiT 的 Transformer 块 ----------------------
class DiTBlock(nn.Module):                      # 定义 DiT 的基本 Transformer 块，带自适应条件注入
    def __init__(self, dim, num_heads, time_dim, text_dim, dropout=0.0):  # 构造函数，模型维度、头数、时间/文本条件维度
        super().__init__()                      # 调用父类初始化
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)  # 第一层 LayerNorm，关闭可学习仿射，因为后面用条件调制
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)  # 多头自注意力，batch 维度在前
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)  # 第二层 LayerNorm，同样关闭仿射
        self.mlp = nn.Sequential(               # 定义前馈网络
            nn.Linear(dim, dim * 4),            # 升维到 4 倍
            nn.GELU(),                          # GELU 激活
            nn.Linear(dim * 4, dim),            # 降回原维度
        )
        self.time_mlp = nn.Sequential(          # 时间条件投影网络
            nn.SiLU(),                          # SiLU 激活
            nn.Linear(time_dim, dim * 6),       # 输出 6 组调制参数：注意力/MLP 的 shift、scale、gate
        )
        self.text_mlp = nn.Sequential(          # 文本条件投影网络
            nn.SiLU(),                          # SiLU 激活
            nn.Linear(text_dim, dim * 2),       # 输出 2 组调制参数，用于额外偏置
        )

    def forward(self, x, t_emb, text_emb):      # 前向传播，x 是 token 序列 [B, N, dim]
        # 时间条件生成 6 组调制参数，分别控制注意力与前馈网络的 shift/scale/gate
        t_params = self.time_mlp(t_emb).chunk(6, dim=-1)  # 切成 6 个 [B, dim] 的张量
        t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = t_params  # 解包 6 组参数
        txt_bias = self.text_mlp(text_emb)      # 文本条件生成 [B, 2*dim] 的偏置
        txt_bias1, txt_bias2 = txt_bias.chunk(2, dim=-1)  # 切成两个 [B, dim] 的偏置

        # 注意力子层：LayerNorm -> 条件调制 -> 自注意力 -> 门控残差
        h = self.norm1(x)                       # 对输入做 LayerNorm
        h = h * (1 + t_scale1[:, None, :]) + t_shift1[:, None, :] + txt_bias1[:, None, :]  # 应用时间 scale/shift 和文本偏置
        attn_out, _ = self.attn(h, h, h, need_weights=False)  # 自注意力，不需要注意力权重
        x = x + t_gate1[:, None, :] * attn_out  # 门控残差连接

        # 前馈子层：LayerNorm -> 条件调制 -> MLP -> 门控残差
        h = self.norm2(x)                       # 对输入做 LayerNorm
        h = h * (1 + t_scale2[:, None, :]) + t_shift2[:, None, :] + txt_bias2[:, None, :]  # 应用第二组条件调制
        h = self.mlp(h)                         # 前馈网络
        x = x + t_gate2[:, None, :] * h         # 门控残差连接
        return x                                # 返回更新后的 token 序列

# ---------------------- 3. DiT 主干 ----------------------
class TinyDiT(nn.Module):                       # 定义小型 DiT，用于预测噪声
    def __init__(self, img_size=28, patch_size=4, img_ch=1, dim=128,
                depth=4, num_heads=4, time_dim=128, text_dim=128):  # 构造函数
        super().__init__()                      # 调用父类初始化
        assert img_size % patch_size == 0, "img_size 必须能被 patch_size 整除"  # 确保图像能整齐切块
        self.img_size = img_size                # 保存图像尺寸
        self.patch_size = patch_size            # 保存 patch 尺寸
        self.num_patches = (img_size // patch_size) ** 2  # 计算 patch 总数，即 token 数量
        self.patch_dim = img_ch * patch_size * patch_size  # 每个 patch 展平后的维度

        self.patchify = nn.Conv2d(img_ch, dim, kernel_size=patch_size, stride=patch_size)  # 用卷积实现切块并映射到 dim 维
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dim))  # 可学习的位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 用截断正态初始化位置编码

        self.time_emb = SinusoidalTimeEmbedding(time_dim)  # 实例化正弦时间嵌入
        self.time_proj = nn.Sequential(         # 时间嵌入投影网络
            nn.SiLU(),                          # SiLU 激活
            nn.Linear(time_dim, time_dim),      # 保持维度
        )
        self.text_proj = nn.Linear(text_dim, text_dim)  # 文本嵌入线性投影

        self.blocks = nn.ModuleList([           # 堆叠多个 DiTBlock
            DiTBlock(dim, num_heads, time_dim, text_dim) for _ in range(depth)  # 每个块共享相同配置
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)  # 最终 LayerNorm，关闭仿射
        self.final_linear = nn.Linear(dim, self.patch_dim)  # 把每个 token 映射回 patch 的像素维度
        self.unpatchify = nn.ConvTranspose2d(dim, img_ch, kernel_size=patch_size, stride=patch_size)  # 用转置卷积把 token 还原成图像
        # 注意：final_linear 输出 patch_dim 后，需要 reshape 成 [B, dim, H/p, W/p] 再交给 unpatchify
        # 这里简化：直接用 final_linear 输出 patch_dim，再 reshape 成图像，不用 unpatchify
        self.final_linear = nn.Linear(dim, self.patch_dim)  # 重新定义，覆盖上面的转置卷积方案

    def forward(self, x, t, text_emb):          # 前向传播，x 是加噪图像 [B, C, H, W]
        B, C, H, W = x.shape                    # 解包输入形状
        x = self.patchify(x)                    # 切块并映射到 dim 维，输出 [B, dim, H/p, W/p]
        x = x.flatten(2).transpose(1, 2)        # 展平空间维度并转置，得到 [B, N, dim]
        x = x + self.pos_embed                  # 加上位置编码

        t_emb = self.time_emb(t)                # 把时间步编码为向量
        t_emb = self.time_proj(t_emb)           # 对时间嵌入做投影
        txt_emb = self.text_proj(text_emb)      # 对文本嵌入做投影

        for block in self.blocks:               # 依次通过每个 DiTBlock
            x = block(x, t_emb, txt_emb)        # 条件注入 + 自注意力 + 前馈

        x = self.final_norm(x)                  # 最终 LayerNorm
        x = self.final_linear(x)                # 把每个 token 映射回 patch_dim
        x = x.transpose(1, 2).reshape(B, C, H, W)  # 转置并 reshape 回图像形状
        return x                                # 返回与输入同形状的噪声预测

# ---------------------- 4. 扩散调度 ----------------------
class SimpleDiffusion:                          # 定义扩散调度类，管理加噪和采样
    def __init__(self, T=200, beta_start=3e-4, beta_end=0.02, device="cpu"):  # 构造函数，T 是总时间步
        self.T = T                              # 保存总时间步数
        self.device = device                    # 保存设备，供调度张量放置
        self.beta = torch.linspace(beta_start, beta_end, T, device=device)  # 线性生成 beta 序列 . 噪声添加的比例
        self.alpha = 1 - self.beta              # 计算 alpha = 1 - beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)  # 计算 alpha_bar 的累积乘积

    def add_noise(self, x0, t):                 # 给干净图像 x0 在时间步 t 加噪
        a_bar = self.alpha_bar[t][:, None, None, None]  # 取出对应时间步的 alpha_bar 并扩展为 [B,1,1,1] 便于广播
        noise = torch.randn_like(x0)            # 生成与 x0 同形状的标准高斯噪声
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise  # 按扩散公式计算加噪图像
        return xt, noise                        # 返回加噪图像和真实噪声，供训练计算 loss

    @torch.no_grad()                            # 采样过程不需要梯度，禁用自动求导节省内存
    def sample(self, model, text_emb, shape):   # 从噪声采样生成图像，shape 是 [B, C, H, W]
        x = torch.randn(shape, device=self.device)  # 初始化纯高斯噪声
        for t in reversed(range(self.T)):       # 从 T-1 到 0 逆序遍历时间步
            t_batch = torch.full((shape[0],), t, device=self.device, dtype=torch.long)  # 构造当前时间步的 batch 张量
            pred_noise = model(x, t_batch, text_emb)  # 用模型预测当前噪声
            beta_t = self.beta[t]               # 取出当前时间步的 beta
            alpha_t = self.alpha[t]             # 取出当前时间步的 alpha
            alpha_bar_t = self.alpha_bar[t]     # 取出当前时间步的 alpha_bar
            mu = (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * pred_noise) / torch.sqrt(alpha_t)  # 按后验均值公式计算去噪后的均值
            if t > 0:                           # 如果不是最后一步
                x = mu + torch.sqrt(beta_t) * torch.randn_like(x)  # 加回方差噪声，保持随机性
            else:                               # 如果是最后一步
                x = mu                          # 不加噪声，直接取均值作为最终输出
        return x                                # 返回生成的图像

# ---------------------- 5. 文本编码器 ----------------------
class ToyTextEncoder(nn.Module):                # 定义简化文本编码器，用类别 embedding 代替真实文本模型
    """用 embedding 表把“一句话”映射为向量。这里简化为按类别 token 取 embedding。"""
    def __init__(self, num_classes=10, embed_dim=128):  # 构造函数，10 个数字类别，嵌入维度 128
        super().__init__()                      # 调用父类初始化
        self.emb = nn.Embedding(num_classes, embed_dim)  # 定义 embedding 表，每个类别一个可学习向量

    def forward(self, token_ids):               # 前向传播，token_ids 是形状 [B] 的类别编号
        return self.emb(token_ids)              # 直接查表返回 [B, embed_dim] 的文本嵌入
    
    
# ---------------------- 5.5 学习率调度器 ----------------------
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:          # warmup 阶段线性升到 1.0
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        # return 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine 从 1.0 衰减到 0
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)) #最后保持0.05
    return LambdaLR(optimizer, lr_lambda)

# ---------------------- 6. 训练 + 采样 ----------------------
def main():                                     # 主函数，组织训练和采样流程
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 有 GPU 用 GPU，否则用 CPU
    torch.set_num_threads(4)  # N 设为物理核心数，不是逻辑核心数

    img_size = 28                               # MNIST 图像尺寸为 28x28
    img_ch = 1                                  # MNIST 是单通道灰度图
    text_dim = 128                              # 文本嵌入维度
    T = 1000                                     # 扩散总时间步数
    batch_size = 128                            # 每个 batch 的样本数
    epochs = 600                                 # 训练轮数
    gstep = 0# 遍历每个训练轮次
    window_loss = 0.0                                # 最近一个打印窗口的累计 loss
    window_count = 0                                 # 窗口内样本数

    transform = transforms.Compose([            # 定义图像预处理流水线
        transforms.ToTensor(),                  # 把 PIL 图像转为 [0,1] 范围的张量
        transforms.Normalize([0.5], [0.5]),     # 归一化到 [-1,1]，匹配扩散模型假设
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)  # 下载并加载 MNIST 训练集
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)  # 构造数据加载器，打乱顺序，10 个 worker

    model = TinyDiT(img_size=img_size, patch_size=4, img_ch=img_ch, dim=128,
                    depth=4, num_heads=4, time_dim=128, text_dim=text_dim).to(device)  # 实例化 DiT 并放到设备
    # ckpt = torch.load("D:/Project/AI/Text2Image/txt2mnist_dit.pth", map_location=device, weights_only=True)
    # model.load_state_dict(ckpt["model"], strict=False)
    
    model.eval()
    text_encoder = ToyTextEncoder(num_classes=10, embed_dim=text_dim).to(device)  # 实例化文本编码器并放到设备
    diffusion = SimpleDiffusion(T=T, device=device)  # 实例化扩散调度器

    params = list(model.parameters()) + list(text_encoder.parameters())  # 收集模型和文本编码器的全部可训练参数
    optimizer = torch.optim.Adam(params, lr=4e-3)  # 用 Adam 优化器，学习率 2e-3
    
    steps_per_epoch = len(loader)                    # 每个 epoch 的步数
    total_steps = epochs * steps_per_epoch           # 总训练步数
    warmup_steps = int(0.1 * total_steps)            # 前 10% 步数做 warmup

    scheduler = get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps=0, num_training_steps=total_steps
)
    if train_model:
        
        model.train()                               # 把 DiT 设为训练模式
        text_encoder.train()                        # 把文本编码器设为训练模式
        for epoch in range(epochs): 
            total_loss = 0.0                        # 累计本轮 loss，用于计算平均
            for x, labels in loader:                # 遍历数据加载器，x 是图像 batch，labels 是数字标签
                x = x.to(device)                    # 把图像移到设备
                labels = labels.to(device)          # 把标签移到设备

                t = torch.randint(0, T, (x.size(0),), device=device, dtype=torch.long)  # 为每个样本随机采一个时间步
                xt, noise = diffusion.add_noise(x, t)  # 按时间步给干净图像加噪，得到 xt 和真实噪声
                text_emb = text_encoder(labels)     # 用标签查表得到文本条件嵌入

                pred = model(xt, t, text_emb)       # 模型预测噪声
                loss = F.mse_loss(pred, noise)      # 用均方误差衡量预测噪声与真实噪声的差距

                optimizer.zero_grad()               # 清空上一步的梯度
                loss.backward()                     # 反向传播计算梯度
                optimizer.step()                    # 用梯度更新参数
                scheduler.step()                    # 更新学习率
                gstep += 1# 更新全局步数
                total_loss += loss.item() * x.size(0)  # 累加本 batch 的 loss 乘以样本数，便于求平均
                window_loss += loss.item() * x.size(0)
                window_count += x.size(0)
                if gstep % 2000 == 0:
                    print(f"gStep: {gstep}/{total_steps}  loss(10步窗口): {window_loss / window_count:.6f}")
                    print(f"LR: {scheduler.get_last_lr()[0]:.6f} epoch: {epoch}")
                    print(f"Time now is: {datetime.now()}\n") 
                if (epoch + 1) % 100 == 0:
                    torch.save({
                        "model": model.state_dict(),
                        "text_encoder": text_encoder.state_dict(),
                        "optimizer": optimizer.state_dict(),        # Adam 动量
                        "scheduler": scheduler.state_dict(),        # 如果有 scheduler
                        "epoch": epoch,                             # 当前 epoch
                        "gstep": gstep,                 # 当前步数
                    }, f"epoch_{epoch}_{train_saved_model_name}")
                    print(f"Model saved : epoch_{epoch}_{train_saved_model_name}")
            avg_loss = total_loss / len(dataset)
            print(f"Epoch: {epoch+1}/{epochs}  loss={avg_loss:.6f}")
        torch.save({
            "model": model.state_dict(),
            "text_encoder": text_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),        # Adam 动量
            "scheduler": scheduler.state_dict(),        # 如果有 scheduler
            "epoch": epoch,                             # 当前 epoch # type: ignore
            "gstep": gstep,                 # 当前步数
        }, train_saved_model_name)
        print(f"Model saved : {train_saved_model_name}")
    #-----------------------------------------------------------------------------------------------------------------------------------
    if resume_train:
        load_weights = torch.load("/kaggle/working/epoch_299_txt2ImageMNIST_ckpt.pth", map_location=device, weights_only= False)
        model.load_state_dict(load_weights["model"], strict=False)
        text_encoder.load_state_dict(load_weights["text_encoder"], strict=False)
        optimizer.load_state_dict(load_weights["optimizer"])
        scheduler.load_state_dict(load_weights["scheduler"])
        epoch = load_weights["epoch"]
        gstep = load_weights["gstep"]
        model.train()                               # 把 DiT 设为训练模式
        resume_epochs = 600
        window_loss = 0.0
        window_count = 0
        text_encoder.train()                        # 把文本编码器设为训练模式
        start_epoch = epoch + 1
        for epoch in range(start_epoch, resume_epochs): 
            total_loss = 0.0                        # 累计本轮 loss，用于计算平均
            for x, labels in loader:                # 遍历数据加载器，x 是图像 batch，labels 是数字标签
                x = x.to(device)                    # 把图像移到设备
                labels = labels.to(device)          # 把标签移到设备

                t = torch.randint(0, T, (x.size(0),), device=device, dtype=torch.long)  # 为每个样本随机采一个时间步
                xt, noise = diffusion.add_noise(x, t)  # 按时间步给干净图像加噪，得到 xt 和真实噪声
                text_emb = text_encoder(labels)     # 用标签查表得到文本条件嵌入

                pred = model(xt, t, text_emb)       # 模型预测噪声
                loss = F.mse_loss(pred, noise)      # 用均方误差衡量预测噪声与真实噪声的差距

                optimizer.zero_grad()               # 清空上一步的梯度
                loss.backward()                     # 反向传播计算梯度
                optimizer.step()                    # 用梯度更新参数
                scheduler.step()                    # 更新学习率
                gstep += 1# 更新全局步数
                total_loss += loss.item() * x.size(0)  # 累加本 batch 的 loss 乘以样本数，便于求平均
                window_loss += loss.item() * x.size(0)
                window_count += x.size(0)
                if gstep % 1000 == 0:
                    print(f"gStep: {gstep}/{total_steps}  loss(1000步窗口): {window_loss / window_count:.6f}")
                    print(f"LR: {scheduler.get_last_lr()[0]:.6f} epoch: {epoch}")
                    print(f"Time now is: {datetime.now()}\n") 
                if (epoch + 1) % 100 == 0:
                    torch.save({
                        "model": model.state_dict(),
                        "text_encoder": text_encoder.state_dict(),
                        "optimizer": optimizer.state_dict(),        # Adam 动量
                        "scheduler": scheduler.state_dict(),        # 如果有 scheduler
                        "epoch": epoch,                             # 当前 epoch
                        "gstep": gstep,                 # 当前步数
                    }, f"epoch_{epoch}_{train_saved_model_name}")
                    print(f"Model saved : epoch_{epoch}_{train_saved_model_name}")
            avg_loss = total_loss / len(dataset)
            print(f"Epoch: {epoch+1}/{epochs}  loss={avg_loss:.6f}")
        torch.save({
            "model": model.state_dict(),
            "text_encoder": text_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),        # Adam 动量
            "scheduler": scheduler.state_dict(),        # 如果有 scheduler
            "epoch": epoch,                             # 当前 epoch
            "gstep": gstep,                 # 当前步数
        }, train_saved_model_name)
        print(f"Model saved : {train_saved_model_name}")

    #------------------------------------------------------------------------------------------------------------------------------------
    if test_model:
        word_to_class = {                           # 定义英文数字词到类别 ID 的映射
            "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,  # 0 到 4 的映射
            "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,  # 5 到 9 的映射
        }
        prompt = "six"                            # 测试提示词，想生成数字 7
        cls_id = word_to_class[prompt]              # 把提示词映射为类别 ID
        token_ids = torch.tensor([cls_id], device=device, dtype=torch.long)  # 构造类别 token 张量
        ckpt = torch.load("/kaggle/working/txt2ImageMNIST_ckpt.pth", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=False)
        model.eval()                                # 把 DiT 设为评估模式，关闭 dropout 等训练行为
        text_encoder.eval()                         # 把文本编码器设为评估模式
        with torch.no_grad():                       # 采样阶段不需要梯度
            txt_emb = text_encoder(token_ids)       # 得到提示词的文本嵌入
            img = diffusion.sample(model, txt_emb, shape=(1, img_ch, img_size, img_size))  # 从噪声采样生成图像
        img = img.clamp(-1, 1)                      # 把生成图像裁剪到 [-1,1] 范围
        img = (img + 1) / 2                         # 从 [-1,1] 映射回 [0,1]，便于显示
        img = img[0, 0].cpu().numpy()               # 取 batch 第一个样本的单通道图像并转到 numpy

        plt.imshow(img, cmap="gray")                # 用灰度色图显示生成图像
        plt.title(f"Generated for prompt: '{prompt}'")  # 设置标题，标明提示词
        plt.axis("off")                             # 关闭坐标轴
        plt.savefig("txt2mnist_output.png", dpi=150, bbox_inches="tight")  # 先保存图片，避免 show 后清空
        print("图片已保存为 txt2mnist_output.png")  # 打印保存提示
        plt.show()                                  # 弹出窗口显示图像
main()
# if __name__ == "__main__":                      # 如果脚本被直接运行
#     os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
#     main()                                      # 调用主函数