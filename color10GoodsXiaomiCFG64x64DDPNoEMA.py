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

import os  # 用于环境变量配置、目录创建和路径拼接。
from glob import glob  # 查找Kaggle上次会话保存的轮次checkpoint。
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"  # 允许同一进程加载多个 Intel OpenMP runtime；这是兼容性绕行设置。
os.environ["HF_ENDPOINT"] = "https://hf-mirror.net"
from datasets import load_dataset
from ftplib import FTP

from zoneinfo import ZoneInfo  # 提供带时区的时间转换。
import torch  # 提供张量、随机数、设备和模型训练功能。
import torch.nn as nn  # 提供神经网络层和 Module 基类。
import torch.nn.functional as F  # 提供无状态神经网络运算和损失函数。
import torch.distributed as dist  # 提供多进程通信和跨GPU梯度同步。
from torch.nn.parallel import DistributedDataParallel as DDP  # 将模型包装为分布式数据并行模块。
import matplotlib.pyplot as plt  # 用于绘制并保存生成图片预览。
import math  # 用于计算余弦学习率调度。
import numpy as np  # 用于生成结果的数组差异统计。
from torch.utils.data import DataLoader, DistributedSampler  # 构造数据批次并将不同样本分配给各个rank。
from torchvision import transforms  # 定义图像变换。
from torch.optim.lr_scheduler import LambdaLR  # 按自定义函数调整优化器学习率。
from datetime import datetime, timezone  # 用于记录时间和解释时间戳时区。
import psutil  # 读取系统内存和当前进程 RSS。
from tqdm.auto import tqdm  # 显示训练轮次进度条。


# ===================== 全局配置 =====================
torch.manual_seed(44)  # 固定 CPU 随机数种子，便于复现实验。
torch.cuda.manual_seed_all(44)  # 固定所有 CUDA 设备的随机数种子。

train_model = True  # True 时执行训练循环。
test_model = False  # True 时加载 checkpoint 并运行后面的诊断与采样。
resume_train = False  # False 表示从随机初始化开始，不读取已有训练状态。

CCP = False  # 当前脚本未使用的配置开关，保留原值和原代码结构。
ckpt_dir = "./"  # checkpoint 和预览图的输出目录为当前工作目录。
os.makedirs(ckpt_dir, exist_ok=True)  # 若输出目录不存在则创建，已存在时不报错。
train_saved_model_name = "tiny-imagenet_64x64color_dit_cfg.pth"  # Tiny-ImageNet 模型最终 checkpoint 文件名。
ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)  # 拼出最终 checkpoint 的完整路径。
resume_ckpt_path = "/kaggle/input/datasets/mangzhang/tiny-image-checkpoint99pth/epoch_99_tiny-imagenet_64x64color_dit_cfg.pth"

# 64x64 彩色图像配置（与现有 checkpoint 架构兼容）
img_size = 64  # Tiny-ImageNet 图像边长；数据集原图就是 64×64。
img_ch = 3  # RGB 图像的通道数。
patch_size = 4  # DiT 将图像按 4×4 像素划分为 patch。
text_dim = 128  # 类别 embedding 的维度，也是条件编码输入维度。
T = 1000  # 前向扩散过程的总时间步数。
batch_size = 128  # 每张GPU上的局部batch；双卡时全局batch为256。
epochs = 300  # 遍历完整数据集的轮数。
lr = 1e-4  # Adam 优化器的初始学习率。
warmup_ratio = 0.05  # 总优化步数中用于线性升温的比例。
clip_norm = 1.0  # 将梯度总范数限制在1.0，降低梯度过大的风险。
transform_resize = 64  # 预训练时将图像缩放为 64x64。
num_workers = 4  # 数据加载器的线程数，用于并行加载数据。

TinyDiTDim = 256  # Transformer token 的隐藏维度。
TinyDiTTextDim = 128  # 类别条件向量维度，需与文本编码器 embedding 一致。
TinyDiTTimeDim = 256  # 时间步 sinusoidal embedding 经投影后的维度。
TinyDiTDepth = 8  # DiT Block 的堆叠层数。
TinyDiTNumHeads = 8  # 每个自注意力层的头数；256可被8整除。
# ===== CIF-ImageNet 有 200 个类别 =====
num_classes = 200  # CIF-ImageNet 的类别总数。
uncond_id = num_classes  # 类别 ID 200 专门表示无条件训练样本。
cond_drop_prob = 0.15  # 训练时以15%概率将类别条件替换为无条件 ID。
guidance_scale = 2.0  # CFG 采样时放大条件预测相对无条件预测的强度。

class_names = [f"class_{i}" for i in range(num_classes)]
preview_classes = list(range(0, num_classes, 20))


# ---------------------- 上传文件到 FTP ----------------------
def ftp_upload(local_path="", remote_path="", host="104.168.125.34", user="ftpuser", password="86868686mM"):
    ftp = FTP()
    ftp.connect(host, 21, timeout=60)
    ftp.login(user, password)
    ftp.set_pasv(True)

    remote_dir = os.path.dirname(remote_path)
    if remote_dir:
        ftp.cwd(remote_dir)  # 切到目标目录；不存在会抛错

    total = os.path.getsize(local_path)
    sent = 0

    def ftp_callback(block):
        nonlocal sent
        sent += len(block)
        print(f"\r{sent}/{total} ({sent/total*100:.1f}%)", end="")

    with open(local_path, "rb") as f:
        ftp.storbinary(f"STOR {os.path.basename(remote_path)}", f, 8192, callback=ftp_callback)
    print("\nPreview picture ftp uploaded.")
    ftp.quit()


# ---------------------- 内存占用检查 ----------------------
def mem_Check():
    vm = psutil.virtual_memory()
    print(f"总 RAM:      {vm.total / (1024**3):.2f} GB")
    print(f"已用 RAM:    {vm.used / (1024**3):.2f} GB")
    print(f"可用 RAM:    {vm.available / (1024**3):.2f} GB")
    print(f"使用率:       {vm.percent:.1f} %")
    proc = psutil.Process()
    rss_gb = proc.memory_info().rss / (1024**3)
    print(f"\n当前进程 RSS: {rss_gb:.3f} GB")
    print(" = " * 30)


CN_TZ = ZoneInfo("Asia/Shanghai")


# ---------------------- 时间转换 ----------------------
def dtcn(dt):
    if isinstance(dt, (int, float)):
        dt = datetime.fromtimestamp(dt, tz=timezone.utc)
    elif isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(CN_TZ)


# ---------------------- TinyDiT-ImageNet 图像预处理 ----------------------
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


# ---------------------- 层归一化 ----------------------
class LayerNormNoAffine(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps)


# ---------------------- 多头自注意力 ----------------------
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, need_weights=False):
        B, N, _ = q.shape
        q = self.q_proj(q).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).contiguous().view(B, N, self.dim)
        out = self.out_proj(out)
        if need_weights:
            return out, attn_probs.mean(dim=1)
        return out, None


# ---------------------- 时间嵌入 ----------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0))
            * torch.arange(0, half, dtype=torch.float32) / half
        ).to(t.device)
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


# ---------------------- DiT Block ----------------------
class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, time_dim, text_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim * 6))
        self.text_mlp = nn.Sequential(nn.SiLU(), nn.Linear(text_dim, dim * 6))

    def forward(self, x, t_emb, text_emb):
        t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = self.time_mlp(t_emb).chunk(6, dim=-1)
        c_shift1, c_scale1, c_gate1, c_shift2, c_scale2, c_gate2 = self.text_mlp(text_emb).chunk(6, dim=-1)

        shift1 = t_shift1 + c_shift1
        scale1 = t_scale1 + c_scale1
        gate1 = t_gate1 + c_gate1

        h = self.norm1(x)
        h = h * (1 + scale1[:, None, :]) + shift1[:, None, :]
        attn_out, _ = self.attn(h, h, h)
        x = x + gate1[:, None, :] * attn_out

        shift2 = t_shift2 + c_shift2
        scale2 = t_scale2 + c_scale2
        gate2 = t_gate2 + c_gate2

        h = self.norm2(x)
        h = h * (1 + scale2[:, None, :]) + shift2[:, None, :]
        h = self.mlp(h)
        x = x + gate2[:, None, :] * h
        return x


# ---------------------- TinyDiT 主干 ----------------------
class TinyDiT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, img_ch=3, dim=TinyDiTDim,
                 depth=TinyDiTDepth, num_heads=TinyDiTNumHeads,
                 time_dim=TinyDiTTimeDim, text_dim=TinyDiTTextDim):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.img_ch = img_ch
        self.hw = img_size // patch_size
        self.num_patches = self.hw * self.hw
        self.patch_dim = img_ch * patch_size * patch_size

        self.patchify = nn.Conv2d(img_ch, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.text_proj = nn.Linear(text_dim, text_dim)

        self.blocks = nn.ModuleList([
            DiTBlock(dim, num_heads, time_dim, text_dim)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_linear = nn.Linear(dim, self.patch_dim)

    def forward(self, x, t, text_emb):
        B, C, H, W = x.shape
        p = self.patch_size
        hw = self.hw

        x = self.patchify(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed

        t_emb = self.time_emb(t)
        t_emb = self.time_proj(t_emb)
        txt_emb = self.text_proj(text_emb)

        for block in self.blocks:
            x = block(x, t_emb, txt_emb)

        x = self.final_norm(x)
        x = self.final_linear(x)

        x = x.view(B, hw, hw, C, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(B, C, H, W)
        return x


# ---------------------- 扩散调度 + DDIM + CFG ----------------------
class SimpleDiffusion:
    def __init__(self, T=1000, beta_start=3e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.device = device
        self.beta = torch.linspace(beta_start, beta_end, T, device=device)
        self.alpha = 1 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def add_noise(self, x0, t):
        a_bar = self.alpha_bar[t][:, None, None, None]
        noise = torch.randn_like(x0)
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise
        return xt, noise

    @torch.no_grad()
    def ddim_sample(self, model, text_emb, shape, steps=100, eta=0.0):
        B = shape[0]
        x = torch.randn(shape, device=self.device)
        seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=self.device)
        for i in range(steps):
            t = seq[i]
            t_batch = torch.full((B,), int(t), device=self.device, dtype=torch.long)
            pred_noise = model(x, t_batch, text_emb)
            alpha_bar = self.alpha_bar[t]
            alpha_bar_next = self.alpha_bar[seq[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)
            sigma = eta * torch.sqrt(torch.clamp(
                (1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next), min=0.0
            ))
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise
            x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt
            if sigma > 0:
                x = x + sigma * torch.randn_like(x)
        return x

    @torch.no_grad()
    def ddim_sample_cfg(self, model, text_emb, uncond_emb, shape, steps=100, eta=0.0, guidance_scale=1.0):
        B = shape[0]
        x = torch.randn(shape, device=self.device)
        seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=self.device)
        for i in range(steps):
            t = seq[i]
            t_batch = torch.full((B,), int(t), device=self.device, dtype=torch.long)

            pred_cond = model(x, t_batch, text_emb)
            pred_uncond = model(x, t_batch, uncond_emb)
            pred_noise = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            alpha_bar = self.alpha_bar[t]
            alpha_bar_next = self.alpha_bar[seq[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)
            sigma = eta * torch.sqrt(torch.clamp(
                (1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next), min=0.0
            ))
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise
            x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt
            if sigma > 0:
                x = x + sigma * torch.randn_like(x)
        return x


# ---------------------- 类别条件编码器（201 = 200 类 + 1 无条件） ----------------------
class ToyTextEncoder(nn.Module):
    def __init__(self, num_classes=201, embed_dim=128):
        super().__init__()
        self.emb = nn.Embedding(num_classes, embed_dim)

    def forward(self, token_ids):
        return self.emb(token_ids)


# ---------------------- 学习率调度 ----------------------
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


# ---------------------- 辅助：扩展 embedding 权重 ----------------------
def expand_emb_state(state_dict, new_rows):
    w = state_dict["emb.weight"]
    old_rows = w.shape[0]
    if old_rows == new_rows:
        return state_dict
    new_w = torch.zeros(new_rows, w.shape[1], device=w.device, dtype=w.dtype)
    new_w[:old_rows] = w
    new_w[old_rows:] = w.mean(dim=0, keepdim=True)
    state_dict["emb.weight"] = new_w
    return state_dict


# ---------------------- 数据加载器 ----------------------
def collate_fn(batch):
    images = []
    labels = []
    for item in batch:
        image = item["image"].convert("RGB")
        images.append(transform(image))
        labels.append(int(item["label"]))
    images = torch.stack(images, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    return images, labels


# ====================== 主函数 ======================
def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(
        backend="nccl",
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    is_main = rank == 0

    if world_size != 2:
        raise RuntimeError(f"This script expects 2 GPU processes, got {world_size}.")
    torch.set_num_threads(4)

    # ===== 加载 Tiny-ImageNet 全部200类训练数据 =====
    if is_main:
        print("加载 Tiny-ImageNet 数据集...")
    full_ds = load_dataset("zh-plus/tiny-imagenet", split="train")
    dataset = full_ds

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)  # type: ignore
    loader = DataLoader(
        dataset, # type: ignore
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    # ===== 模型 =====
    model_core = TinyDiT(
        img_size=img_size,
        patch_size=patch_size,
        img_ch=img_ch,
        dim=TinyDiTDim,
        depth=TinyDiTDepth,
        num_heads=TinyDiTNumHeads,
        time_dim=TinyDiTTimeDim,
        text_dim=TinyDiTTextDim,
    ).to(device)

    text_encoder_core = ToyTextEncoder(num_classes=num_classes + 1, embed_dim=text_dim).to(device)

    model = DDP(model_core, device_ids=[local_rank], output_device=local_rank)
    text_encoder = DDP(text_encoder_core, device_ids=[local_rank], output_device=local_rank)

    torch.manual_seed(44 + rank)
    torch.cuda.manual_seed_all(44 + rank)

    diffusion = SimpleDiffusion(T=T, device=device)  # type: ignore

    params = list(model.parameters()) + list(text_encoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    epoch = 0
    gstep = 0
    start_time = datetime.now()
    progress_bar = tqdm(total=epochs, desc="Training epochs") if is_main else None

    # ==================== 训练 ====================
    if train_model:
        if is_main:
            print("双GPU DDP训练开始...")

        model.train()
        text_encoder.train()
        start_epoch = 0

        if resume_train:
            checkpoint_files = glob(os.path.join("", f"{resume_ckpt_path}"))
            if checkpoint_files:
                resume_path = max(checkpoint_files, key=lambda path: int(os.path.basename(path).split("_")[1]))
            else:
                resume_path = ckpt_path
            if not os.path.exists(resume_path):
                raise FileNotFoundError(f"No checkpoint found to resume from in {ckpt_dir}")
            if is_main:
                print(f"从checkpoint续训: {resume_path}")
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model_core.load_state_dict(ckpt["model"], strict=True)
            text_encoder_core.load_state_dict(ckpt["text_encoder"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1
            gstep = ckpt["gstep"]

        for epoch in range(start_epoch, epochs):
            sampler.set_epoch(epoch)
            total_loss = 0.0
            window_loss = 0.0
            window_samples = 0

            for batch_idx, (x, labels) in enumerate(loader):
                x = x.to(device)
                labels = labels.to(device)

                # CFG: 随机丢弃条件
                B = x.size(0)
                drop_mask = torch.rand(B, device=device) < cond_drop_prob
                labels = labels.clone()
                labels[drop_mask] = uncond_id

                t = torch.randint(0, T, (B,), device=device, dtype=torch.long)
                xt, noise = diffusion.add_noise(x, t)
                text_emb = text_encoder(labels)

                pred = model(xt, t, text_emb)
                loss = F.mse_loss(pred, noise)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, clip_norm)
                optimizer.step()
                scheduler.step()

                gstep += 1
                total_loss += loss.item() * B
                window_loss += loss.item() * B
                window_samples += B

                if (batch_idx + 1) % 100 == 0:
                    window_stats = torch.tensor([window_loss, window_samples], device=device, dtype=torch.float64)
                    dist.all_reduce(window_stats, op=dist.ReduceOp.SUM)
                    if is_main:
                        print(f"100 Batch {batch_idx + 1}/{len(loader)}: avg_loss = {window_stats[0].item() / window_stats[1].item():.6f}")
                    window_loss = 0.0
                    window_samples = 0

                if gstep % 50 == 0:
                    if is_main:
                        mem_Check()
                        print(f"gStep: {gstep}/{total_steps} loss: {loss.item():.6f} LR: {scheduler.get_last_lr()[0]:.6f} epoch:{epoch} / {epochs}")
                        print(f"Time now: {datetime.now()} || Time spend: {datetime.now() - start_time}\n")

            epoch_loss = torch.tensor(total_loss, device=device, dtype=torch.float64)
            dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
            avg_loss = epoch_loss.item() / len(dataset)
            if is_main:
                print(f"Epoch {epoch+1}/{epochs}, avg_loss = {avg_loss:.6f}")
                progress_bar.update(1)  # type: ignore

            if (epoch + 1) % 50 == 0:
                dist.barrier()
                if is_main:
                    torch.save({
                        "model": model_core.state_dict(),
                        "text_encoder": text_encoder_core.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "epoch": epoch,
                        "gstep": gstep,
                    }, os.path.join(ckpt_dir, f"epoch_{epoch}_{train_saved_model_name}"))
                    print(f"Saved checkpoint at epoch {epoch}\n")

                if is_main:
                    model_core.eval()
                    text_encoder_core.eval()
                    with torch.no_grad():
                        uncond_emb = text_encoder_core(torch.tensor([uncond_id], device=device, dtype=torch.long))
                        fig, axs = plt.subplots(2, 5, figsize=(10, 4))
                        for idx, cls in enumerate(preview_classes):
                            torch.manual_seed(1000 + cls)
                            tid = torch.tensor([cls], device=device, dtype=torch.long)
                            emb = text_encoder_core(tid)
                            img = diffusion.ddim_sample_cfg(
                                model_core, emb, uncond_emb,
                                shape=(1, 3, img_size, img_size), steps=100,
                                guidance_scale=guidance_scale
                            )
                            img = (img.clamp(-1, 1) + 1) / 2
                            img_np = img[0].permute(1, 2, 0).cpu().numpy()
                            row, col = idx // 5, idx % 5
                            axs[row][col].imshow(img_np)
                            axs[row][col].set_title(class_names[cls], fontsize=8)
                            axs[row][col].axis("off")
                        plt.tight_layout()
                        plt.savefig(os.path.join(ckpt_dir, f"preview_epoch_{epoch}.png"), dpi=150, bbox_inches="tight")
                        plt.close()
                        ftp_upload(os.path.join(ckpt_dir, f"preview_epoch_{epoch}.png"), f"preview_epoch_{epoch}.png")
                    model_core.train()
                    text_encoder_core.train()
                dist.barrier()

        dist.barrier()
        if is_main:
            torch.save({
                "model": model_core.state_dict(),
                "text_encoder": text_encoder_core.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epochs - 1,
                "gstep": gstep,
            }, ckpt_path)
            print(f"Final saved to {ckpt_path}, total time: {datetime.now() - start_time}")
        dist.barrier()

    # ==================== 测试（带完整诊断） ====================
    if test_model and is_main:
        print("=" * 60)
        print("测试模型 Starting...")
        print("=" * 60)

        name_to_cls = {name: i for i, name in enumerate(class_names)}

        print("\n[步骤1] 加载 checkpoint...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model_core.load_state_dict(ckpt["model"], strict=True)

        te_state = ckpt["text_encoder"]
        old_rows = te_state["emb.weight"].shape[0]
        new_rows = text_encoder_core.emb.num_embeddings
        use_cfg = True

        if old_rows != new_rows:
            print(f"  [兼容] 旧 checkpoint: {old_rows} 类 → 扩展为 {new_rows} 类")
            te_state = expand_emb_state(te_state, new_rows)
            use_cfg = old_rows >= num_classes + 1
            if not use_cfg:
                print(f"  [兼容] 旧模型未训练 CFG，将使用普通 DDIM")
        text_encoder_core.load_state_dict(te_state, strict=True)

        model_core.eval()
        text_encoder_core.eval()
        print("  权重加载完成")

        print("\n[步骤2] 检查模型权重...")
        model_nan = any(torch.isnan(p).any().item() for p in model_core.parameters())
        text_nan = any(torch.isnan(p).any().item() for p in text_encoder_core.parameters())
        print(f"  model 权重含 NaN: {model_nan}")
        print(f"  text_encoder 权重含 NaN: {text_nan}")

        print("\n[步骤3] 诊断 embedding 与模型输出...")
        with torch.no_grad():
            cls_a, cls_b = 0, 5
            e_a = text_encoder_core(torch.tensor([cls_a], device=device))

            print("cls_b =", cls_b, type(cls_b))
            print("emb num_embeddings =", text_encoder_core.emb.num_embeddings)
            print("emb weight shape =", text_encoder_core.emb.weight.shape)

            e_b = text_encoder_core(torch.tensor([cls_b], device=device))
            emb_diff = (e_a - e_b).abs().mean().item()
            print(f"  embedding diff (class_{cls_a} vs class_{cls_b}): {emb_diff:.6f}")
            print(f"  embedding scale: {e_a.abs().mean().item():.6f}")

            torch.manual_seed(999)
            x_test = torch.randn(1, 3, img_size, img_size, device=device)
            t_test = torch.tensor([500], device=device)
            out_a = model_core(x_test, t_test, e_a)
            out_b = model_core(x_test, t_test, e_b)

            out_diff = (out_a - out_b).abs().mean().item()
            out_scale = out_a.abs().mean().item()
            out_nan = torch.isnan(out_a).any().item() or torch.isnan(out_b).any().item()

            print(f"  model output diff: {out_diff:.6f}")
            print(f"  model output scale: {out_scale:.6f}")
            print(f"  model output 含 NaN: {out_nan}")

            if out_nan:
                print("  *** 模型输出包含 NaN！***")
            elif out_diff / max(out_scale, 1e-8) < 0.001:
                print("  *** 条件坍缩：模型几乎忽略了文本条件 ***")
            else:
                print(f"  条件生效程度: {out_diff / max(out_scale, 1e-8) * 100:.2f}%")

            uncond_emb = text_encoder_core(torch.tensor([uncond_id], device=device, dtype=torch.long))

        print("\n[步骤4] 不同种子采样验证...")
        imgs_seed_test = []
        with torch.no_grad():
            txt_emb_0 = text_encoder_core(torch.tensor([0], device=device, dtype=torch.long))
            for seed_val in [1111, 2222]:
                torch.manual_seed(seed_val)
                if use_cfg:
                    img = diffusion.ddim_sample_cfg(
                        model_core, txt_emb_0, uncond_emb,
                        shape=(1, 3, img_size, img_size), steps=100,
                        guidance_scale=guidance_scale
                    )
                else:
                    img = diffusion.ddim_sample(model_core, txt_emb_0, shape=(1, 3, img_size, img_size), steps=100)
                imgs_seed_test.append(img[0].permute(1, 2, 0).cpu().numpy())
            diff_val = np.nanmean(np.abs(imgs_seed_test[0] - imgs_seed_test[1]))
            print(f"  不同 seed 输出差异: {diff_val:.6f}")

        print("\n[步骤5] 正式生成图片...")

        print("  --- 5a: 同噪声(1234) + 不同条件 ---")
        test_classes = [0, 2, 5, 9]
        fig1, axs1 = plt.subplots(1, len(test_classes), figsize=(3 * len(test_classes), 3))
        same_noise_imgs = []
        for idx, cls in enumerate(test_classes):
            token_ids = torch.tensor([cls], device=device, dtype=torch.long)
            with torch.no_grad():
                txt_emb = text_encoder_core(token_ids)
                torch.manual_seed(1234)
                if use_cfg:
                    img = diffusion.ddim_sample_cfg(
                        model_core, txt_emb, uncond_emb,
                        shape=(1, 3, img_size, img_size), steps=100,
                        guidance_scale=guidance_scale
                    )
                else:
                    img = diffusion.ddim_sample(model_core, txt_emb, shape=(1, 3, img_size, img_size), steps=100)
                img = (img.clamp(-1, 1) + 1) / 2
                img_np = img[0].permute(1, 2, 0).cpu().numpy()
                same_noise_imgs.append(img_np)
                print(f"    class_{cls}: mean={img_np.mean():.4f}, std={img_np.std():.4f}")

            axs1[idx].imshow(img_np)
            axs1[idx].set_title(f"same noise | class_{cls}")
            axs1[idx].axis("off")

        plt.tight_layout()
        plt.savefig("test_same_noise_diff_cond.png", dpi=150, bbox_inches="tight")

        if len(same_noise_imgs) >= 2:
            cond_diff = np.mean([
                np.abs(same_noise_imgs[i] - same_noise_imgs[j]).mean()
                for i in range(len(same_noise_imgs))
                for j in range(i + 1, len(same_noise_imgs))
            ])
            print(f"  同噪声不同条件 平均差异: {cond_diff:.6f}")

        print("  --- 5b: 不同噪声 + 不同条件 ---")
        fig2, axs2 = plt.subplots(1, len(test_classes), figsize=(3 * len(test_classes), 3))
        diff_noise_imgs = []
        for idx, cls in enumerate(test_classes):
            token_ids = torch.tensor([cls], device=device, dtype=torch.long)
            with torch.no_grad():
                txt_emb = text_encoder_core(token_ids)
                torch.manual_seed(4321 + idx * 777)
                if use_cfg:
                    img = diffusion.ddim_sample_cfg(
                        model_core, txt_emb, uncond_emb,
                        shape=(1, 3, img_size, img_size), steps=100,
                        guidance_scale=guidance_scale
                    )
                else:
                    img = diffusion.ddim_sample(model_core, txt_emb, shape=(1, 3, img_size, img_size), steps=100)
                img = (img.clamp(-1, 1) + 1) / 2
                img_np = img[0].permute(1, 2, 0).cpu().numpy()
                diff_noise_imgs.append(img_np)
                print(f"    class_{cls}: mean={img_np.mean():.4f}, std={img_np.std():.4f}")

            axs2[idx].imshow(img_np)
            axs2[idx].set_title(f"diff noise | class_{cls}")
            axs2[idx].axis("off")

        plt.tight_layout()
        plt.savefig("test_diff_noise_diff_cond.png", dpi=150, bbox_inches="tight")
        print("  保存: test_same_noise_diff_cond.png / test_diff_noise_diff_cond.png")

        plt.show()

        print("\n" + "=" * 60)
        print("诊断总结")
        print("=" * 60)
        if model_nan or text_nan or out_nan:
            print("结论: 模型权重/输出包含 NaN，训练发散。需要重新训练。")
        elif not use_cfg:
            print("结论: 旧 checkpoint 无 CFG，条件区分弱。建议重新训练。")
        else:
            print(f"结论: 条件生效程度 {out_diff / max(out_scale, 1e-8) * 100:.2f}%, "
                  f"同噪声条件差异 {cond_diff:.4f}")  # type: ignore
            if cond_diff > 0.05:  # type: ignore
                print("  → 条件区分良好！")
            else:
                print("  → 条件区分仍偏弱，建议调高 guidance_scale 或增加训练轮数")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()