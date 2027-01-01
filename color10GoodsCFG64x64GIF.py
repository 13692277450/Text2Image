import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# 假设你已有:
# diffusion = SimpleDiffusion(T=cfg.T, device=device)
# x: [1, 3, H, W] 或 [3, H, W]，范围 [-1, 1] 或 [0, 1]
# 适配你的 add_noise 返回 (xt, noise)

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

from glob import glob
import os

import swanlab  # 用于环境变量配置、目录创建和路径拼接。111111111111111111111
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"  # 允许同一进程加载多个 Intel OpenMP runtime；这是兼容性绕行设置。
os.environ["HF_ENDPOINT"] = "https://hf-mirror.net"
# os.environ["HF_HUB_OFFLINE"] = "1"
# os.environ["HF_DATASETS_OFFLINE"] = "1"
from datasets import load_dataset, Dataset

from zoneinfo import ZoneInfo  # 提供带时区的时间转换。
import torch  # 提供张量、随机数、设备和模型训练功能。
import torch.nn as nn  # 提供神经网络层和 Module 基类。
import torch.nn.functional as F  # 提供无状态神经网络运算和损失函数。
import matplotlib.pyplot as plt  # 用于绘制并保存生成图片预览。
import math  # 用于计算余弦学习率调度。
import numpy as np  # 用于生成结果的数组差异统计。
from torch.utils.data import DataLoader  # 将数据集组织成训练批次。
from torchvision import datasets, transforms  # 加载 CIFAR-10 并定义图像变换。
from torch.optim.lr_scheduler import LambdaLR  # 按自定义函数调整优化器学习率。
from datetime import datetime, timezone  # 用于记录时间和解释时间戳时区。
import psutil  # 读取系统内存和当前进程 RSS。
from tqdm.auto import tqdm  # 显示训练轮次进度条。
from tabulate import tabulate
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
from rich.console import Console
from rich.table import Table
import platform

# ===================== 全局配置（CIFAR-10） =====================
torch.manual_seed(44)  # 固定 CPU 随机数种子，便于复现实验。
torch.cuda.manual_seed_all(44)  # 固定所有 CUDA 设备的随机数种子。
from opik import Opik

client = Opik(project_name="color10GoodsXiaomiCFG64x64")

class Config():
    # ===================== 运行模式 =====================
    train_model =   True     # 执行训练循环
    test_model =    False     # 加载 checkpoint，跑诊断与采样
    resume_train = False      # False 表示随机初始化，不读旧状态
    CCP = False              # 保留开关，当前未使用

    
    # ===================== 数据 =====================
    img_size = 64
    img_ch = 3
    transform_resize = 64
    num_classes = 200
    num_workers = 1          # 主进程加载，规避 Windows 多进程句柄问题
    # class_names = []
    # ===================== 训练 =====================
    T = 1000
    batch_size = 128
    epochs = 500
    lr = 3e-4
    warmup_ratio = 0.01
    ema_decay = 0.999
    clip_norm = 1.0
    uncond_id = num_classes
    cond_drop_prob = 0.1

    # ===================== 模型 =====================
    patch_size = 4
    text_dim = 256
    TinyDiT_Dim = 256
    TinyDiT_TextDim = 256
    TinyDiT_TimeDim = 256
    TinyDiT_Depth = 8
    TinyDiT_NumHeads = 8

    # ===================== 采样 / 预览 =====================
    guidance_scale = 2.5
    test_step = 2500
    class_names = [f"class_{i}" for i in range(num_classes)]
    preview_classes = list(range(0, num_classes, 20))
    
    # ===================== 路径 =====================
    ckpt_dir = "./"
    os.makedirs(ckpt_dir, exist_ok=True)
    train_saved_model_name = "tiny-imagenet_64x64color_dit_cfg.pth"
    test_model_name = "epoch_99_tiny-imagenet_64x64color_dit_cfg.pth"
    ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)
    tblog_dir = os.path.join("./", "tb_logs")
    os.makedirs(tblog_dir, exist_ok=True)
    
cfg = Config()

# ---------------------- Swanlab 配置项目 ----------------------

# 初始化 SwanLab 项目
swanlab.init(
    # 设置项目名
    project="Text2Image-Color10GoodsXiaomiCFG64x64",
    
    # 设置超参数
    config={
        "learning_rate": cfg.lr,
        "architecture": "ViT",
        "dataset": "FinshionMNIST",
        "epochs": cfg.epochs,
    }
)


# ---------------------- 打印cfg表格 ----------------------

def print_cfg_rich(cfg):
    table = Table(title="Parameters Config", show_lines=True, style="green")
    for i in range(1, 4):
        table.add_column(f"Key", style="bold blue")
        table.add_column(f"Value")

    items = []
    for k, v in vars(cfg.__class__).items():
        if k.startswith("_") or callable(v):
            continue
        if k in ("ckpt_path", "tblog_dir", "class_names", "preview_classes"):
            continue
        if isinstance(v, (str, int, float, bool, type(None))):
            items.append((k, v))

    for i in range(0, len(items), 3):
        chunk = items[i:i+3]
        row = []
        for k, v in chunk:
            row.extend([k, str(v)])
        while len(row) < 6:
            row.append("")
        table.add_row(*row)

    Console().print(table)
    
# ---------------------- 动画噪声过程 ----------------------


def to_display(img):
    """把 tensor 转为 HWC uint8/float 用于显示"""
    if img.dim() == 4:
        img = img[0]
    img = img.detach().cpu().float()
    # 如果范围是 [-1,1] 转到 [0,1]
    if img.min() < 0:
        img = (img * 0.5 + 0.5).clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()
    return img

def animate_noise_process(diffusion, x, T, save_path="noise_process.gif", step=1):
    """
    逐帧展示 x_t = add_noise(x, t) 的过程
    step: 每隔多少个时间步取一帧，越大帧数越少
    """
    print("Start animation noise process...")
    ts = list(range(0, T, step))
    frames = []
    for t_val in ts:
        t = torch.tensor([t_val], device=x.device, dtype=torch.long)
        xt, _ = diffusion.add_noise(x, t)
        frames.append(to_display(xt))

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.axis("off")
    im = ax.imshow(frames[0])
    title = ax.set_title(f"t = {ts[0]}")

    def update(i):
        im.set_data(frames[i])
        title.set_text(f"t = {ts[i]}")
        return im, title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=100, blit=True)
    anim.save(save_path, writer=PillowWriter(fps=100))
    plt.close(fig)
    print(f"Saved animation to {save_path}")
    

# ---------------------- 内存检查 ----------------------
def mem_Check():  # 打印系统总内存和当前Python进程的内存占用。
    vm = psutil.virtual_memory()  # 读取整台机器的物理内存统计。
    print(f"总 RAM:      {vm.total / (1024**3):.2f} GB")  # 将总字节数换算成 GiB 后打印。
    print(f"已用 RAM:    {vm.used / (1024**3):.2f} GB")  # 打印系统当前已用内存。
    print(f"可用 RAM:    {vm.available / (1024**3):.2f} GB")  # 打印当前可供程序使用的内存。
    print(f"使用率:       {vm.percent:.1f} %")  # 打印系统内存使用百分比。
    proc = psutil.Process()  # 取得当前 Python 进程对象。
    rss_gb = proc.memory_info().rss / (1024**3)  # 将当前进程常驻内存字节数转换为 GiB。
    print(f"\n当前进程 RSS: {rss_gb:.3f} GB")  # 打印进程自身实际驻留内存。
    print(" = " * 30)  # 输出分隔线，便于查看连续日志。

# ---------------------- 系统统计 ----------------------

try:
    import pynvml
    pynvml.nvmlInit()
    HAS_NVML = True
except Exception:
    HAS_NVML = False

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
stats = {}
        
def get_device_stats(device=None):
    """
    返回当前设备的显存/内存占用指标，兼容 cuda / mps / cpu。
    """
    dtype = str(device)
    assert device is not None
    if device.type == "cuda": # type: ignore
        idx = device.index if device.index is not None else torch.cuda.current_device() # type: ignore
        stats.update({
            "mem/device_type": "cuda",
            "mem/cuda_alloc_gb": torch.cuda.memory_allocated(idx) / 1024**3,
            "mem/cuda_reserved_gb": torch.cuda.memory_reserved(idx) / 1024**3,
            "mem/cuda_max_alloc_gb": torch.cuda.max_memory_allocated(idx) / 1024**3,
            "mem/cuda_max_reserved_gb": torch.cuda.max_memory_reserved(idx) / 1024**3,
        })
        if HAS_NVML:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx) # type: ignore
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle) # pyright: ignore[reportPossiblyUnboundVariable]
                util = pynvml.nvmlDeviceGetUtilizationRates(handle) # pyright: ignore[reportPossiblyUnboundVariable]
                stats.update({
                    "gpu/util_percent": util.gpu,
                    "gpu/mem_util_percent": util.memory,
                    "gpu/total_mem_gb": mem.total / 1024**3, # type: ignore
                    "gpu/used_mem_gb": mem.used / 1024**3, # type: ignore
                })
            except Exception:
                pass

    elif device.type == "mps":
        # MPS 与 CPU 共享统一内存，只有 current_allocated / driver_allocated
        stats.update({
            "mem/device_type": "mps",
            "mem/mps_alloc_gb": torch.mps.current_allocated_memory() / 1024**3,
            "mem/mps_driver_alloc_gb": torch.mps.driver_allocated_memory() / 1024**3,
        })
        # 可选：清空 MPS 缓存
        # torch.mps.empty_cache()

    else:  # cpu
        stats.update({
            # "mem/device_type": "cpu",
        })

    return stats

def get_system_stats(device=None):
    """CPU、系统内存、进程内存，三种设备通用"""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    stats = {
        "sys/cpu_percent": psutil.cpu_percent(interval=None),
        "sys/ram_used_percent": vm.percent,
        "sys/ram_used_gb": (vm.total - vm.available) / 1024**3,
        "sys/ram_avail_gb": vm.available / 1024**3,
        "sys/proc_rss_gb": proc.memory_info().rss / 1024**3,
        "sys/proc_cpu_percent": proc.cpu_percent(interval=None),
    }
    stats.update(get_device_stats(device))
    return stats


# ---------------------- 时间转换 ----------------------
CN_TZ = ZoneInfo("Asia/Shanghai")  # 定义中国标准时间时区对象。

def dtcn(dt):  # 将时间戳、ISO字符串或datetime转换为中国标准时间。
    if isinstance(dt, (int, float)):  # 数字输入按 Unix 时间戳解释。
        dt = datetime.fromtimestamp(dt, tz=timezone.utc)  # 先构造成 UTC 时间。
    elif isinstance(dt, str):  # 字符串输入按 ISO 8601 格式解析。
        dt = datetime.fromisoformat(dt)  # 转换成 datetime 对象。
    if dt.tzinfo is None:  # 对没有时区信息的 datetime 采用 UTC 作为默认时区。
        dt = dt.replace(tzinfo=timezone.utc)  # 只补上时区标记，不改变钟表时间。
    return dt.astimezone(CN_TZ)  # 转换到中国标准时间后返回。

# ---------------------- 打印表格 ----------------------

def printTable(data, headers):
    print(tabulate(data, headers=headers, tablefmt="grid"))
    print("-" * 30)  # 输出分隔线，便于查看连续日志。


# ---------------------- TinyDiT-ImageNet 图像预处理 ----------------------
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),  # 以50%概率水平翻转训练图像，增加方向变化。
    transforms.ToTensor(),  # 将PIL图像转换为(C,H,W)浮点张量，像素缩放到[0,1]。
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # 将RGB每通道从[0,1]线性映射到[-1,1]。
])


# ---------------------- 层归一化 ----------------------
class LayerNormNoAffine(nn.Module):  # 对最后一个特征维归一化，但不学习缩放和偏置。
    def __init__(self, dim, eps=1e-5):  # 保存归一化维度对应的稳定项。
        super().__init__()  # 初始化 nn.Module，注册本类的模块状态。
        self.eps = eps  # 保存数值稳定项，避免方差接近0时除零。

    def forward(self, x):  # 执行无仿射参数的层归一化。
        mean = x.mean(dim=-1, keepdim=True)  # 沿最后一个特征维计算均值，并保留维度以便广播。
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # 计算总体方差，不使用样本方差修正。
        return (x - mean) / torch.sqrt(var + self.eps)  # 中心化并按标准差缩放；此层不学习仿射参数。


# ---------------------- 多头自注意力 ----------------------
class MultiHeadSelfAttention(nn.Module):  # 将token序列拆成多个头执行自注意力。
    def __init__(self, dim, num_heads, dropout=0.0):  # 创建Q/K/V投影、输出投影和dropout层。
        super().__init__()  # 初始化 PyTorch 模块基类。
        assert dim % num_heads == 0  # 要求隐藏维度能被头数整除，确保每头维度为整数。
        self.dim = dim  # 保存输入和输出的总特征维度。
        self.num_heads = num_heads  # 保存并行注意力头数。
        self.head_dim = dim // num_heads  # 计算每个注意力头负责的通道数。
        self.scale = self.head_dim ** -0.5  # 使用1/sqrt(head_dim)缩放点积，控制softmax数值范围。

        self.q_proj = nn.Linear(dim, dim)  # 将输入投影为查询向量Q。
        self.k_proj = nn.Linear(dim, dim)  # 将输入投影为键向量K。
        self.v_proj = nn.Linear(dim, dim)  # 将输入投影为值向量V。
        self.out_proj = nn.Linear(dim, dim)  # 将多头拼接后的特征重新混合。
        self.dropout = nn.Dropout(dropout)  # 对注意力概率应用训练期随机失活。

    def forward(self, q, k, v, need_weights=False):  # 计算缩放点积多头注意力输出。
        B, N, _ = q.shape  # 读取批量大小B、token数量N和输入特征维。
        q = self.q_proj(q).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 投影Q并整理为(B,头数,token数,每头维度)。
        k = self.k_proj(k).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 投影K并拆分注意力头。
        v = self.v_proj(v).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # 投影V并拆分注意力头。

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # 计算缩放点积相似度，形状为(B,头数,N,N)。
        attn_probs = F.softmax(attn_scores, dim=-1)  # 将每个查询token对所有键token的分数归一化为概率。
        attn_probs = self.dropout(attn_probs)  # 训练时随机丢弃部分注意力连接。

        out = torch.matmul(attn_probs, v)  # 按注意力概率加权汇总值向量。
        out = out.transpose(1, 2).contiguous().view(B, N, self.dim)  # 合并头维并恢复(B,N,dim)布局。
        out = self.out_proj(out)  # 对合并后的多头结果做最终线性投影。
        if need_weights:  # 调用方要求时才返回注意力权重。
            return out, attn_probs.mean(dim=1)  # 返回输出和对各头取平均的注意力矩阵。
        return out, None  # 默认只返回输出，第二项占位为None。


# ---------------------- 时间嵌入 ----------------------
class SinusoidalTimeEmbedding(nn.Module):  # 将扩散时间步编码成固定频率的正弦/余弦向量。
    def __init__(self, dim):  # 保存时间嵌入的输出维数。
        super().__init__()  # 初始化模块基类。
        self.dim = dim  # 保存时间嵌入的目标维数。

    def forward(self, t):  # 根据批次时间步生成正弦位置编码。
        half = self.dim // 2  # 正弦和余弦各占一半通道。
        freqs = torch.exp(  # 构造从高频到低频的指数频率序列。
            -torch.log(torch.tensor(10000.0))
            * torch.arange(0, half, dtype=torch.float32) / half
        ).to(t.device)
        args = t[:, None] * freqs[None, :]  # 将每个批次时间步乘以各频率，形成相位矩阵。
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # 拼接余弦和正弦特征编码时间位置。
        if self.dim % 2 == 1:  # 奇数目标维度无法由两组等长特征正好填满。
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)  # 追加一个零通道使维度匹配。
        return emb  # 返回形状为(batch, dim)的时间特征。


# ---------------------- DiT Block ----------------------
class DiTBlock(nn.Module):  # 组合条件调制、自注意力和前馈网络的DiT基本单元。
    def __init__(self, dim, num_heads, time_dim, text_dim, dropout=0.0):  # 按指定维度构建DiT子层。
        super().__init__()  # 初始化模块基类并注册子模块。
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)  # 注意力前归一化，不另学缩放和偏置。
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout=dropout)  # 建立token间自注意力层。
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)  # MLP前的第二个无仿射层归一化。
        self.mlp = nn.Sequential(  # 用逐token前馈网络进一步变换通道特征。
            nn.Linear(dim, dim * 4),  # 将特征维扩展四倍。
            nn.GELU(),  # 使用GELU非线性激活。
            nn.Linear(dim * 4, dim),  # 将扩展特征投影回模型维度。
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim * 6))  # 将时间条件映射为两子层各自的shift/scale/gate。
        self.text_mlp = nn.Sequential(nn.SiLU(), nn.Linear(text_dim, dim * 6))  # 将类别条件映射为同样六组调制参数。

    def forward(self, x, t_emb, text_emb):  # 用时间和类别条件更新图像token序列。
        t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = self.time_mlp(t_emb).chunk(6, dim=-1)  # 时间条件拆为注意力和MLP两组调制量。
        c_shift1, c_scale1, c_gate1, c_shift2, c_scale2, c_gate2 = self.text_mlp(text_emb).chunk(6, dim=-1)  # 类别条件也拆成对应的六组调制量。

        shift1 = t_shift1 + c_shift1  # 合并时间和类别条件对注意力输入的平移量。
        scale1 = t_scale1 + c_scale1  # 合并时间和类别条件对注意力输入的缩放量。
        gate1 = t_gate1 + c_gate1  # 合并条件门控，控制注意力残差写入强度。
        
        h = self.norm1(x)  # 对token特征归一化后作为注意力输入。
        h = h * (1 + scale1[:, None, :]) + shift1[:, None, :]  # 使用条件scale和shift逐样本调制所有token。
        attn_out, _ = self.attn(h, h, h)  # 对同一序列的查询、键和值执行自注意力。
        x = x + gate1[:, None, :] * attn_out  # 通过条件gate缩放注意力结果并加回残差流。

        shift2 = t_shift2 + c_shift2  # 合并第二子层的条件平移量。
        scale2 = t_scale2 + c_scale2  # 合并第二子层的条件缩放量。
        gate2 = t_gate2 + c_gate2  # 合并第二子层的残差门控量。

        h = self.norm2(x)  # 对注意力更新后的token特征再次归一化。
        h = h * (1 + scale2[:, None, :]) + shift2[:, None, :]  # 用时间和类别条件调制MLP输入。
        h = self.mlp(h)  # 对每个token独立应用前馈网络。
        x = x + gate2[:, None, :] * h  # 门控MLP残差并更新主干表示。
        return x  # 返回经过注意力和MLP两次残差更新的token序列。


# ---------------------- TinyDiT 主干 ----------------------
class TinyDiT(nn.Module):  # 将图像切成patch并预测每个像素位置的扩散噪声。
    def __init__(self, img_size=cfg.img_size, patch_size=cfg.patch_size, img_ch=cfg.img_ch, dim=cfg.TinyDiT_Dim,  # 配置图像、patch和Transformer隐藏维度。
                depth=cfg.TinyDiT_Depth, num_heads=cfg.TinyDiT_NumHeads,  # 配置DiT块数和每块注意力头数。
                time_dim=cfg.TinyDiT_TimeDim, text_dim=cfg.TinyDiT_TextDim):  # 配置时间条件和类别条件的输入维度。
        super().__init__()  # 初始化模块基类并准备注册模型参数。
        assert img_size % patch_size == 0  # 要求图像边长可被patch边长整除。
        self.img_size = img_size  # 保存图像边长，forward中用于恢复图像尺寸。
        self.patch_size = patch_size  # 保存patch边长，用于切块和重建。
        self.img_ch = img_ch  # 保存输入图像通道数。
        self.hw = img_size // patch_size  # 计算每个方向上的patch数量。
        self.num_patches = self.hw * self.hw  # 计算单张图像的patch总数。
        self.patch_dim = img_ch * patch_size * patch_size  # 计算每个patch展平后的像素维度。

        self.patchify = nn.Conv2d(img_ch, dim, kernel_size=patch_size, stride=patch_size)  # 用卷积按patch步长下采样并投影到模型维度。
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dim))  # 为每个patch位置分配可学习的位置向量。
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 用截断正态分布初始化位置向量。

        self.time_emb = SinusoidalTimeEmbedding(time_dim)  # 将整数扩散时间步编码成正弦特征。
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, time_dim))  # 学习时间embedding的非线性投影。
        self.text_proj = nn.Linear(text_dim, text_dim)  # 将类别embedding映射到条件调制器的输入空间。

        self.blocks = nn.ModuleList([  # 创建指定数量的DiT Transformer块。
            DiTBlock(dim, num_heads, time_dim, text_dim)  # 每个块接收图像token、时间和类别条件。
            for _ in range(depth)  # 按depth重复构造模块。
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)  # 输出token的无仿射层归一化。
        self.final_linear = nn.Linear(dim, self.patch_dim)  # 将每个token投影回像素patch维度，预测噪声。

    def forward(self, x, t, text_emb):  # 执行图像patch化、条件Transformer计算和噪声图重建。
        B, C, H, W = x.shape  # 记录输入batch、通道数和空间尺寸，用于最后恢复形状。
        p = self.patch_size  # 读取patch边长，避免重复访问对象属性。
        hw = self.hw  # 读取每个方向的patch网格大小。

        x = self.patchify(x)  # 把图像转换为(B,dim,hw,hw)的patch特征图。
        x = x.flatten(2).transpose(1, 2)  # 展平空间网格并调整为(B,patch数,dim)序列。
        x = x + self.pos_embed  # 将位置身份信息加到每个图像token。

        t_emb = self.time_emb(t)  # 将每个样本的扩散时间步转成正弦向量。
        t_emb = self.time_proj(t_emb)  # 用可学习投影加工时间条件。
        txt_emb = self.text_proj(text_emb)  # 将类别条件映射到DiT块使用的特征空间。

        for block in self.blocks:  # 按顺序执行所有DiT块。
            x = block(x, t_emb, txt_emb)  # 用时间和类别条件调制图像token。

        x = self.final_norm(x)  # 归一化最终token表示。
        x = self.final_linear(x)  # 为每个patch预测对应的像素噪声值。

        x = x.view(B, hw, hw, C, p, p)  # 将patch向量还原为网格及patch内部像素维度。
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()  # 按通道、行、patch内行、列、patch内列重排。
        x = x.view(B, C, H, W)  # 拼接patch，恢复为原图噪声张量形状。
        return x  # 返回与输入图像同形状的噪声预测。


# ---------------------- 扩散调度 + DDIM + CFG ----------------------
class SimpleDiffusion:  # 管理前向加噪日程以及DDIM/CFG反向采样。
    def __init__(self, T=1000, beta_start=3e-4, beta_end=0.02, device="cpu"):  # 构造beta、alpha及其累计乘积表。
        self.T = T  # 保存训练和采样共有的扩散总步数。
        self.device = device  # 保存噪声日程张量和采样张量的设备。
        self.beta = torch.linspace(beta_start, beta_end, T, device=device)  # 创建线性增长的每步噪声方差表。
        self.alpha = 1 - self.beta  # 计算每一步保留信号的系数。
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)  # 计算从起点到当前步的累计信号保留比例。

    def add_noise(self, x0, t):  # 按选定时间步将标准高斯噪声混入干净图像。
        a_bar = self.alpha_bar[t][:, None, None, None]  # 取每张图对应时间步的累计alpha并扩展到图像维度。
        noise = torch.randn_like(x0)  # 为每张训练图生成同形状标准高斯噪声。
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise  # 按前向扩散公式合成带噪图像。
        return xt, noise  # 同时返回带噪输入和训练目标噪声。

    @torch.no_grad()  # 采样仅执行前向推理，不构建梯度计算图。
    def ddim_sample(self, model, text_emb, shape, steps=100, eta=0.0):  # 使用普通条件预测执行DDIM反向采样。
        B = shape[0]  # 从目标张量形状读取生成批量大小。
        x = torch.randn(shape, device=self.device)  # 从纯高斯噪声开始反向生成。
        seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=self.device)  # 选取从高噪声到低噪声的采样时间步。
        for i in range(steps):  # 逐步估计并移除噪声。
            t = seq[i]  # 取当前反向采样时间步。
            t_batch = torch.full((B,), int(t), device=self.device, dtype=torch.long)  # 为批次内每个样本构造相同时间步输入。
            pred_noise = model(x, t_batch, text_emb)  # 根据当前图像、时间和条件预测噪声。
            alpha_bar = self.alpha_bar[t]  # 取得当前时间步的累计信号系数。
            alpha_bar_next = self.alpha_bar[seq[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)  # 取下一反向步系数，最后一步设为干净图像系数1。
            sigma = eta * torch.sqrt(torch.clamp(  # 计算DDIM随机项的标准差；eta=0时使用确定性采样。
                (1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next), min=0.0  # 将数值误差导致的负值截为0。
            ))
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)  # 从当前带噪图和噪声预测估计原图。
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise  # 计算沿噪声方向保留到下一步的分量。
            x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt  # 组合原图估计和方向项，得到下一步状态。
            if sigma > 0:  # 仅随机DDIM设置需要额外注入噪声。
                x = x + sigma * torch.randn_like(x)  # 按sigma加入独立高斯随机项。
        return x  # 返回最终生成的图像张量，仍处于训练归一化范围附近。

    @torch.no_grad()  # CFG生成阶段禁用梯度，减少推理资源开销。
    def ddim_sample_cfg(self, model, text_emb, uncond_emb, shape,  # 同时使用有条件和无条件预测执行CFG-DDIM。
                        steps=100, eta=0.0, guidance_scale=1.0):  # 设置采样步数、随机性系数和CFG引导强度。
        B = shape[0]  # 读取生成批量大小。
        x = torch.randn(shape, device=self.device)  # 初始化纯噪声图像状态。
        seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=self.device)  # 构造反向采样的时间步序列。
        for i in range(steps):  # 遍历每个反向去噪步。
            t = seq[i]  # 读取当前离散时间步。
            t_batch = torch.full((B,), int(t), device=self.device, dtype=torch.long)  # 扩展为当前批次的时间条件。

            pred_cond = model(x, t_batch, text_emb)  # 用目标类别条件预测噪声。
            pred_uncond = model(x, t_batch, uncond_emb)  # 用无条件embedding预测噪声。
            pred_noise = pred_uncond + guidance_scale * (pred_cond - pred_uncond)  # CFG放大条件预测相对无条件预测的方向。

            alpha_bar = self.alpha_bar[t]  # 读取当前步累计信号比例。
            alpha_bar_next = self.alpha_bar[seq[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)  # 获取下一个采样点的累计系数。
            sigma = eta * torch.sqrt(torch.clamp(  # 计算DDIM的随机噪声尺度。
                (1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next), min=0.0  # 截断舍入误差造成的负数。
            ))
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)  # 使用CFG合成噪声反推出当前原图估计。
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise  # 计算前往下一噪声等级的方向分量。
            x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt  # 更新当前样本为下一反向扩散状态。
            if sigma > 0:  # eta大于0时执行随机采样项。
                x = x + sigma * torch.randn_like(x)  # 添加与当前样本同形状的高斯随机量。
        return x  # 返回经过全部CFG反向步骤得到的图像。


# ---------------------- 类别条件编码器（201 = 200 类 + 1 无条件） ----------------------
class ToyTextEncoder(nn.Module):  # 用可学习embedding将离散类别ID转换为条件向量。
    def __init__(self, num_classes=201, embed_dim=128):  # 创建类别查找表。
        super().__init__()  # 初始化模块基类。
        self.emb = nn.Embedding(num_classes, embed_dim)  # 为类别ID及无条件ID学习稠密向量表。

    def forward(self, token_ids):  # 返回输入类别ID对应的embedding。
        return self.emb(token_ids)  # 将整数类别ID查表转换为连续条件向量。


# ---------------------- EMA ----------------------
class EMA:  # 为图像模型和类别编码器维护指数移动平均权重。
    def __init__(self, model, text_encoder, decay=0.999):  # 保存模块引用并复制初始影子权重。
        self.model = model  # 保存主模型引用，供更新和应用影子权重使用。
        self.text_encoder = text_encoder  # 保存类别embedding模块引用。
        self.decay = decay  # 保存指数移动平均的衰减率。
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}  # 独立复制DiT初始状态作为EMA影子权重。
        self.shadow_text = {k: v.detach().clone() for k, v in text_encoder.state_dict().items()}  # 独立复制条件编码器初始权重。

    @torch.no_grad()  # 权重滑动平均不需要构建反向传播图。
    def update(self):  # 将当前训练权重按decay系数融合进EMA副本。
        for k, v in self.model.state_dict().items():  # 遍历主模型的每个参数或持久状态。
            self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v  # 用当前权重对EMA影子权重做指数平滑。
        for k, v in self.text_encoder.state_dict().items():  # 遍历类别embedding参数。
            self.shadow_text[k] = self.decay * self.shadow_text[k] + (1 - self.decay) * v  # 同步平滑条件编码器权重。

    @torch.no_grad()  # 加载推理权重不需要梯度跟踪。
    def apply(self):  # 将两个模块的EMA影子权重载入活动模型。
        self.model.load_state_dict(self.shadow)  # 将EMA平滑后的DiT权重载入模型用于预览或推理。
        self.text_encoder.load_state_dict(self.shadow_text)  # 同时载入对应的EMA类别embedding。


# ---------------------- 学习率调度 ----------------------
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):  # 创建先线性预热、再余弦衰减的学习率调度器。
    def lr_lambda(current_step):  # 根据当前优化步返回相对初始学习率的倍率。
        if current_step < num_warmup_steps:  # 预热区间内逐步提高学习率倍率。
            return float(current_step) / float(max(1, num_warmup_steps))  # 以当前步数/预热步数形成线性倍率。
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))  # 计算预热后的归一化训练进度。
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))  # 用余弦曲线将倍率从1平滑降至0.05。
    return LambdaLR(optimizer, lr_lambda)  # 将倍率函数包装成PyTorch学习率调度器。


# ---------------------- 辅助：扩展 embedding 权重 ----------------------
def expand_emb_state(state_dict, new_rows):  # 将旧checkpoint的类别embedding矩阵扩展到新类别数。
    w = state_dict["emb.weight"]  # 取出checkpoint中的类别embedding矩阵。
    old_rows = w.shape[0]  # 读取checkpoint原有类别行数。
    if old_rows == new_rows:  # 若行数已匹配当前编码器，无需变换。
        return state_dict  # 原样返回传入的状态字典。
    new_w = torch.zeros(new_rows, w.shape[1], device=w.device, dtype=w.dtype)  # 创建目标行数的新矩阵并沿用原张量设备和类型。
    new_w[:old_rows] = w  # 保留旧checkpoint中已有类别的embedding。
    new_w[old_rows:] = w.mean(dim=0, keepdim=True)  # 新增类别行初始化为旧类别embedding的均值。
    state_dict["emb.weight"] = new_w  # 用扩展后的矩阵替换状态字典对应权重。
    return state_dict  # 返回可加载到新embedding层的状态字典。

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
def main():  # 根据开关执行Tiny-ImageNet训练、checkpoint保存或模型诊断采样。
    writer = None
    print_cfg_rich(cfg) # 打印配置表格，方便查看参数。
    pauseKey = input("按任意键继续，按 q 退出程序...")
    if pauseKey == "q":
        return
    log_dir = os.path.join(cfg.tblog_dir, "runs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # torch.set_num_threads(4)  # 限制PyTorch CPU线程数，避免线程过度竞争。
    print(f"使用设备Device: {device}")
    # ===== 加载 Tiny-ImageNet，筛选 10 类，每类最多 1000 张 =====
    print("加载 Tiny-ImageNet 数据集...")
    full_ds = load_dataset("zh-plus/tiny-imagenet", split="train", cache_dir="./cache")

    # 选取原始标签 0~9
    selected_raw_labels = set(range(200))
    per_class_limit = 1000
    counts = {k: 0 for k in selected_raw_labels}
    samples = []
    cfg.class_names = full_ds.features["label"].names

    for item in full_ds:
        lab = item["label"] # pyright: ignore[reportArgumentType, reportCallIssue]
        if lab in selected_raw_labels and counts[lab] < per_class_limit:
            samples.append(item)
            counts[lab] += 1
    dataset = Dataset.from_list(samples)
            
    loader = DataLoader(  # 将样本集包装成可迭代的小批次。
        dataset,  # DataLoader读取的底层Tiny-ImageNet数据集。 # pyright: ignore[reportArgumentType]
        batch_size=cfg.batch_size,  # 每个训练批次的样本数。
        shuffle=True,  # 每轮开始前打乱样本顺序。
        num_workers=cfg.num_workers,  # 在主进程加载数据，规避多进程文件句柄问题。
        collate_fn=collate_fn,
        multiprocessing_context="spawn",  # macOS 默认 spawn，显式写出避免 fork 问题
        persistent_workers=True,   # 保持数据加载器在训练过程中持续运行，避免数据加载阻塞训练。后续 epoch 复用，减少进程创建/fd 申请/释放的开销

    )

    # ===== 模型 =====
    model = TinyDiT(  # 根据当前配置构造噪声预测DiT网络。
        img_size=cfg.img_size,  # 设置输入和输出图像边长。
        patch_size=cfg.patch_size,  # 设置patch切分尺寸。
        img_ch=cfg.img_ch,  # 设置RGB输入通道数。
        dim=cfg.TinyDiT_Dim,  # 设置Transformer隐藏维度。
        depth=cfg.TinyDiT_Depth,  # 设置DiT块数。
        num_heads=cfg.TinyDiT_NumHeads,  # 设置每块的注意力头数。
        time_dim=cfg.TinyDiT_TimeDim,  # 设置扩散时间条件向量维度。
        text_dim=cfg.TinyDiT_TextDim,  # 设置类别条件向量维度。
    ).to(device)  # 将模型参数移动到所选计算设备。
    text_encoder = ToyTextEncoder(num_classes=cfg.num_classes + 1, embed_dim=cfg.text_dim).to(device)  # 建立10类加1个无条件ID的embedding表并放到设备上。
    diffusion = SimpleDiffusion(T=cfg.T, device=device)  # type: ignore # 创建与训练时间步数匹配的前向噪声表和反向采样器。

    ema = EMA(model, text_encoder, decay=cfg.ema_decay)  # 为DiT和类别embedding初始化指数移动平均副本。
    params = list(model.parameters()) + list(text_encoder.parameters())  # 合并两个模块的可训练参数供优化器更新。
    optimizer = torch.optim.Adam(params, lr=cfg.lr)  # 使用Adam根据损失梯度更新参数。

    steps_per_epoch = len(loader)  # 计算一轮遍历完全部训练集需要的批次数。
    total_steps = cfg.epochs * steps_per_epoch  # 计算完整训练计划的优化更新总数。
    warmup_steps = int(cfg.warmup_ratio * total_steps)  # 将预热比例转换为优化步数。
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)  # 创建预热加余弦衰减学习率计划。
    epoch = 0  # 初始化当前epoch计数器。
    gstep = 0  # 初始化全局优化步计数器。
    
    window_loss = 0.0
    window_samples = 0
    start_time = datetime.now()  # 记录训练起始时刻，用于输出运行耗时。
    # progress_bar = tqdm(total=epochs, desc=f"Training epoch / epochs")  # 创建按epoch推进的终端进度条。
    # ==================== 训练 ====================
    if cfg.train_model:  # 训练开关开启时执行训练阶段。
        print("训练模型 Starting...")  # 输出训练开始提示。
        model.train()  # 将DiT置于训练模式。
        text_encoder.train()  # 将类别编码器置于训练模式。
        start_epoch = 0  # 默认从第0轮开始训练。

        if cfg.resume_train:  # 续训开关开启时，从checkpoint恢复模型和优化状态。
            print("恢复训练模型 Starting...")  # 输出正在恢复训练的提示。
            checkpoint_files = glob(os.path.join("", f"epoch_*_{cfg.train_saved_model_name}"))  # 搜索所有轮次保存的checkpoint。
            if checkpoint_files:  # 有轮次checkpoint时选择epoch编号最大的文件。
                resume_path = max(checkpoint_files, key=lambda path: int(os.path.basename(path).split("_")[1]))
            else:  # 没有轮次checkpoint时尝试读取训练完成后的最终文件。
                resume_path = cfg.train_saved_model_name
            if not os.path.exists(resume_path):  # 两种checkpoint都没有时明确报错，避免静默从头训练。
                raise FileNotFoundError(f"No checkpoint found to resume from in {cfg.train_saved_model_name}")
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)  # 将checkpoint读取到当前GPU。
            # ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)  # 将checkpoint读取到当前设备。
            model.load_state_dict(ckpt["model"], strict=True)  # 严格恢复DiT所有参数，结构不匹配时抛出异常。
            text_encoder.load_state_dict(ckpt["text_encoder"], strict=True)  # 严格恢复类别embedding参数。
            optimizer.load_state_dict(ckpt["optimizer"])  # 恢复Adam的一阶、二阶动量等状态。
            scheduler.load_state_dict(ckpt["scheduler"])  # 恢复学习率调度器的当前进度。
            start_epoch = ckpt["epoch"] + 1  # 从checkpoint记录轮次的下一轮继续。
            gstep = ckpt["gstep"]  # 恢复累计优化步数。
            ema.shadow = ckpt["ema"]  # 恢复DiT的EMA影子权重。
            if "ema_text" in ckpt:  # 兼容checkpoint中可能缺少文本EMA的旧格式。
                ema.shadow_text = ckpt["ema_text"]  # 恢复类别embedding的EMA影子权重。
            resume_data = [
                [start_epoch, gstep, total_steps, steps_per_epoch, resume_path],
                
            ]
            headers = ["Resum Epoch", "Resume Gstep","Total Steps","Steps per Epoch","Resume Path"]
            print("\n")
            printTable(resume_data, headers)

        for epoch in range(start_epoch, cfg.epochs):  # 从起始轮次循环到配置的总轮数。
            total_loss = 0.0  # 清零本轮按样本累计的损失。
            mem_Check()  # 打印系统及训练进程内存占用。

            for batch_idx, (x, labels) in enumerate(loader):  # 逐批读取图像张量及其类别标签。
                x = x.to(device)  # 将图像数据移动到GPU或CPU。
                labels = labels.to(device)  # 将类别标签移动到相同设备。

                # CFG: 随机丢弃条件
                B = x.size(0)  # 读取当前批次实际样本数，末尾批次可能较小。
                drop_mask = torch.rand(B, device=device) < cfg.cond_drop_prob  # 为批次内各样本独立抽取是否丢弃条件的布尔掩码。
                labels = labels.clone()  # 复制标签，避免原地修改DataLoader返回的标签张量。
                labels[drop_mask] = cfg.uncond_id  # 将掩码命中的标签替换为无条件类别ID。

                t = torch.randint(0, cfg.T, (B,), device=device, dtype=torch.long)  # 为每张图独立均匀采样一个扩散时间步。
                xt, noise = diffusion.add_noise(x, t)  # 对干净图像加噪并保留实际加入的噪声作为监督目标。
                text_emb = text_encoder(labels)  # 将条件类别ID转换为模型可用的embedding。

                pred = model(xt, t, text_emb)  # 让DiT根据带噪图、时间和类别条件预测噪声。
                loss = F.mse_loss(pred, noise)  # 用均方误差衡量预测噪声与实际噪声的差距。

                optimizer.zero_grad()  # 清除上一个批次遗留的梯度。
                loss.backward()  # 反向传播，计算所有可训练参数的梯度。
                total_norm =torch.nn.utils.clip_grad_norm_(params, cfg.clip_norm)  # 对合并参数的梯度范数做裁剪。
                optimizer.step()  # 根据当前梯度执行一次Adam参数更新。
                scheduler.step()  # 在本次优化后推进学习率调度器一步。
                ema.update()  # 将新训练权重合并进EMA影子权重。
                gstep += 1  # 增加全局训练更新步数。
                total_loss += loss.item() * B  # 按样本数累计批次损失，便于计算样本加权平均值。
                window_loss += loss.item() * B
                window_samples += B
                
                    
                x, labels = next(iter(loader))
                x = x[:1].to(device)  # [1,3,64,64]

                animate_noise_process(
                    diffusion, x, T=cfg.T,
                    save_path="noise_process.gif",
                    step=max(1, cfg.T // 500),  # 约 100 帧
                )

                if gstep % 2 == 0:  # 每10次参数更新输出一次训练状态。
                    print("-" * 40 + "\n")  # 输出日志分隔线。
                    print(f"1000 Batch {batch_idx + 1}/{len(loader)}: avg_loss = {window_loss / window_samples:.6f}")
                    window_loss = 0.0
                    window_samples = 0
                    print(f"gStep: {gstep}/{total_steps} loss: {loss.item():.6f} "  # 输出当前累计步数和本批次损失。
                        f"LR: {scheduler.get_last_lr()[0]:.6f} epoch:{epoch+1} / {cfg.epochs}")  # 接上输出当前学习率和epoch编号。
                    print(f"Time now: {datetime.now()} || Time spend: {datetime.now() - start_time}\n")  # 输出当前时间和从训练开始累计的耗时。
                    print("*" * 40 + "\n")  # 输出另一条分隔线以区分日志块。
                    stats = get_system_stats(device)
                    
                    # swanlab.log({
                    #                     "train/total_loss": total_loss,
                    #                     "train/lr": scheduler.get_last_lr()[0],
                    #                     "train/total_grad_norm": total_norm.item(),   # 返回的是 Tensor    # type: ignore
                    #                     **stats, # type: ignore
                    #                 }, step=gstep)

            avg_loss = total_loss / len(dataset)  # 将本轮样本加权损失除以训练集大小得到平均loss。
            print(f"Epoch {epoch+1} / {cfg.epochs}, avg_loss = {avg_loss:.6f}")  # 输出当前epoch的平均噪声预测损失。
            # progress_bar.update(1)  # 将进度条推进一个完整epoch。
            stats = get_system_stats(device)
            if writer is not None:
                writer.add_scalar("train/avg_loss", avg_loss, epoch + 1)
                writer.add_scalar("train/loss_epoch", avg_loss, epoch + 1)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], gstep)
                swanlab.log({
                        "train/avg_loss": avg_loss,
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/total_grad_norm": total_norm.item(),   # 返回的是 Tensor    # type: ignore
                        **stats, # type: ignore
                    }, step=gstep)



            # 每 5 epoch 保存一次并预览（200 类太多，10000 样本较少）
            if (epoch + 1) % 50 == 0:  # 每5轮保存checkpoint并生成固定噪声种子的类别预览。
                torch.save({  # 将当前训练状态写入轮次专属checkpoint。
                    "model": model.state_dict(),  # 保存DiT当前参数。
                    "text_encoder": text_encoder.state_dict(),  # 保存类别embedding当前参数。
                    "optimizer": optimizer.state_dict(),  # 保存Adam动量等优化状态以支持续训。
                    "scheduler": scheduler.state_dict(),  # 保存学习率调度进度。
                    "ema": ema.shadow,  # 保存DiT的平滑权重副本。
                    "ema_text": ema.shadow_text,  # 保存类别embedding的平滑权重副本。
                    "epoch": epoch,  # 保存从0开始编号的当前epoch。
                    "gstep": gstep,  # 保存累计优化更新步数。
                }, os.path.join(cfg.ckpt_dir, f"epoch_{epoch}_{cfg.train_saved_model_name}"))  # 生成带epoch编号的checkpoint路径并写入。
                print(f"Saved checkpoint at epoch {epoch}\n")  # 报告checkpoint保存完成。
            if (epoch + 1) % 5 == 0:  # 每5轮保存checkpoint并生成固定噪声种子的类别预览。
                mem_Check()
                live_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}  # 暂存未平滑的训练模型权重。
                live_text_state = {k: v.detach().clone() for k, v in text_encoder.state_dict().items()}  # 暂存未平滑的条件embedding权重。（预览前代码会调用 ema.apply()，把平滑后的EMA权重载入模型；预览结束后再用 load_state_dict(live_model_state) 和 load_state_dict(live_text_state) 恢复这两份备份。这样后续训练仍从原来的实时训练权重继续，不会意外从EMA预览权重继续更新。）
                ema.apply()  # 将模型和类别编码器临时切换为EMA权重用于预览。
                model.eval()  # 关闭DiT中的训练模式行为，进入推理模式。
                text_encoder.eval()  # 将类别编码器设为推理模式。
                with torch.no_grad():  # 预览不需要梯度，可节省显存和计算。
                    uncond_emb = text_encoder(torch.tensor([cfg.uncond_id], device=device, dtype=torch.long))  # 取得无条件类别的embedding。
                    fig, axs = plt.subplots(2, 5, figsize=(10, 4))  # 创建两行五列画布显示10个类别。
                    for idx, cls in enumerate(cfg.preview_classes):  # 逐个遍历计划预览的类别。
                        torch.manual_seed(1000 + cls)  # 为各类别固定独立随机种子，便于跨epoch比较。
                        tid = torch.tensor([cls], device=device, dtype=torch.long)  # 将类别编号构造成设备上的一元素张量。
                        emb = text_encoder(tid)  # 查表取得该类别的条件embedding。
                        img = diffusion.ddim_sample_cfg(  # 使用classifier-free guidance执行DDIM采样。
                            model, emb, uncond_emb,  # 传入模型、条件embedding和无条件embedding。
                            shape=(1, 3, cfg.img_size, cfg.img_size), steps=100,  # 指定单张32×32 RGB输出及100个反向采样步。
                            guidance_scale=cfg.guidance_scale  # 使用全局CFG引导强度。
                        )
                        img = (img.clamp(-1, 1) + 1) / 2  # 限制输出到训练范围并映射至显示范围[0,1]。
                        img_np = img[0].permute(1, 2, 0).cpu().numpy()  # 去掉batch维、转为HWC并移至CPU供Matplotlib显示。
                        row, col = idx // 5, idx % 5  # 将类别序号换算为画布中的行列位置。
                        axs[row][col].imshow(img_np)  # 在对应子图中显示生成图像。
                        axs[row][col].set_title(cfg.class_names[cls], fontsize=8)  # 用类别名称标注子图标题。
                        axs[row][col].axis("off")  # 隐藏坐标轴以突出图像内容。
                    plt.tight_layout()  # 自动调整子图间距，避免标题和图片重叠。
                    plt.savefig(os.path.join(cfg.ckpt_dir, f"preMac_64x64_epoch_{epoch}.png"), dpi=150, bbox_inches="tight")  # 保存当前epoch的类别预览图。
                    print(f"Preview saved to preMac_64x64_epoch_{epoch}.png")  # 输出预览图路径提示。
                    plt.close()  # 释放当前Matplotlib画布资源。
                    if writer is not None:
                        img = Image.open(os.path.join(cfg.tblog_dir, f"preMac_64x64_epoch_{epoch}.png")).convert("RGB")
                        writer.add_image("preview/classes", np.array(img), epoch + 1, dataformats="HWC")

                model.load_state_dict(live_model_state)  # 恢复预览前暂存的训练模型权重。
                text_encoder.load_state_dict(live_text_state)  # 恢复预览前暂存的类别embedding权重。
                model.train()  # 恢复DiT训练模式以继续优化。
                text_encoder.train()  # 恢复类别编码器训练模式。

        torch.save({  # 训练结束后写出固定名称的最终checkpoint。
            "model": model.state_dict(),  # 保存最终DiT参数。
            "text_encoder": text_encoder.state_dict(),  # 保存最终类别embedding参数。
            "optimizer": optimizer.state_dict(),  # 保存优化器状态供未来续训。
            "scheduler": scheduler.state_dict(),  # 保存学习率调度状态。
            "ema": ema.shadow,  # 保存最终DiT EMA权重。
            "ema_text": ema.shadow_text,  # 保存最终类别embedding EMA权重。
            "epoch": epoch - 1,  # 记录最终epoch的0起始索引。
            "gstep": gstep,  # 记录训练累计优化步数。
        }, cfg.ckpt_path)  # 将状态字典写入配置的最终checkpoint路径。
        print(f"Final saved to {cfg.ckpt_path}, total time: {datetime.now() - start_time}")  # 输出最终文件路径和总训练耗时。
        if writer is not None:
            writer.flush()
            writer.close()
    # ==================== 测试（带完整诊断） ====================
    if cfg.test_model:  # 测试开关开启时运行checkpoint加载、诊断和图片生成。
        print("=" * 60)  # 打印测试区块的上边界。
        print("测试模型 Starting...")  # 输出测试开始提示。
        print("=" * 60)  # 打印标题下方分隔线。

        name_to_cls = {name: i for i, name in enumerate(cfg.class_names)}  # 建立类别名称到整数标签的反向查找表。

        # ---- 1. 加载 checkpoint ----
        print("\n[步骤1] 加载 checkpoint...")  # 标记加载步骤。
        ckpt = torch.load(os.path.join(cfg.ckpt_dir, cfg.test_model_name), map_location=device, weights_only=False)  # 读取checkpoint并将张量映射到当前设备。
        model.load_state_dict(ckpt["model"], strict=True)  # 严格载入模型权重，确保参数名称和形状匹配。

        te_state = ckpt["text_encoder"]  # 取出checkpoint中的类别embedding状态。
        old_rows = te_state["emb.weight"].shape[0]  # 读取checkpoint训练时使用的embedding行数。
        new_rows = text_encoder.emb.num_embeddings  # 读取当前模型要求的embedding行数。
        use_cfg = True  # 默认认为checkpoint包含无条件类别并可进行CFG采样。

        if old_rows != new_rows:  # checkpoint与当前编码器词表大小不一致时做兼容处理。
            print(f"  [兼容] 旧 checkpoint: {old_rows} 类 → 扩展为 {new_rows} 类")  # 显示旧、新embedding行数。
            te_state = expand_emb_state(te_state, new_rows)  # 复制已有行并为新增行创建均值初始化向量。
            use_cfg = old_rows >= cfg.num_classes + 1  # 只有原checkpoint含独立无条件行时才认定已训练CFG。
            if not use_cfg:  # 旧模型未见过无条件ID时不能有效使用CFG。
                print(f"  [兼容] 旧模型未训练 CFG，将使用普通 DDIM")  # 输出回退到无CFG采样的说明。
        text_encoder.load_state_dict(te_state, strict=True)  # 将兼容后的类别embedding权重严格载入当前编码器。

        ema.shadow = ckpt["ema"]  # 恢复checkpoint保存的DiT EMA权重。
        if "ema_text" in ckpt:  # 仅当checkpoint包含条件编码器EMA时恢复它。
            ema_text_state = ckpt["ema_text"]  # 取出类别embedding EMA状态。
            if ema_text_state["emb.weight"].shape[0] != new_rows:  # 检查EMA embedding行数是否需要同步扩展。
                ema_text_state = expand_emb_state(ema_text_state, new_rows)  # 按目标类别数扩展EMA embedding矩阵。
            ema.shadow_text = ema_text_state  # 将恢复或扩展后的状态设为文本编码器EMA影子权重。
        ema.apply()  # 将模型和文本编码器切换到EMA平滑参数用于推理。

        model.eval()  # 关闭DiT训练态行为，设置为推理模式。
        text_encoder.eval()  # 将类别embedding模块设为推理模式。
        print("  权重加载完成，EMA 已应用")  # 报告推理权重已就绪。

        # ---- 2. 检查权重 NaN ----
        print("\n[步骤2] 检查模型权重...")  # 标记权重数值检查步骤。
        model_nan = any(torch.isnan(p).any().item() for p in model.parameters())  # 检查DiT任意参数是否含NaN。
        text_nan = any(torch.isnan(p).any().item() for p in text_encoder.parameters())  # 检查类别embedding参数是否含NaN。
        print(f"  model 权重含 NaN: {model_nan}")  # 输出DiT的NaN检查结果。
        print(f"  text_encoder 权重含 NaN: {text_nan}")  # 输出类别编码器的NaN检查结果。

        # ---- 3. 诊断 ----
        print("\n[步骤3] 诊断 embedding 与模型输出...")  # 标记条件响应诊断步骤。
        with torch.no_grad():  # 该诊断仅做前向比较，不计算或保存梯度。
            # 取两个不同类别对比
            cls_a, cls_b = 0, 5  # 选CIFAR-10标签0与5作为条件对照。
            e_a = text_encoder(torch.tensor([cls_a], device=device))  # 计算第一个类别的embedding。
            
            print("cls_b =", cls_b, type(cls_b))  # 打印第二个类别ID及其Python类型，供排查标签输入。
            print("emb num_embeddings =", text_encoder.emb.num_embeddings)  # 打印embedding表支持的类别总数。
            print("emb weight shape =", text_encoder.emb.weight.shape)  # 打印embedding矩阵的实际形状。
            
            e_b = text_encoder(torch.tensor([cls_b], device=device))  # 计算第二个类别的embedding。
            emb_diff = (e_a - e_b).abs().mean().item()  # 求两类别embedding差的绝对值均值。
            print(f"  embedding diff (class_{cls_a} vs class_{cls_b}): {emb_diff:.6f}")  # 输出类别向量的区分程度。
            print(f"  embedding scale: {e_a.abs().mean().item():.6f}")  # 输出第一个类别embedding的平均绝对值尺度。

            torch.manual_seed(999)  # 固定诊断噪声输入，确保两个类别比较时输入相同。
            x_test = torch.randn(1, 3, cfg.img_size, cfg.img_size, device=device)  # 生成一张随机噪声图作为模型输入。
            t_test = torch.tensor([cfg.test_step], device=device)  # 选取扩散中间时间步500进行条件敏感度测试。
            out_a = model(x_test, t_test, e_a)  # 用类别A条件预测噪声。
            out_b = model(x_test, t_test, e_b)  # 对同一噪声和时间步用类别B条件预测噪声。

            out_diff = (out_a - out_b).abs().mean().item()  # 计算两种条件下噪声预测的平均绝对差。
            out_scale = out_a.abs().mean().item()  # 计算类别A预测的平均绝对尺度作为相对差异分母。
            out_nan = torch.isnan(out_a).any().item() or torch.isnan(out_b).any().item()  # 判断任一预测中是否有NaN。

            print(f"  model output diff: {out_diff:.6f}")  # 输出两条件预测结果差异。
            print(f"  model output scale: {out_scale:.6f}")  # 输出预测幅度参考值。
            print(f"  model output 含 NaN: {out_nan}")  # 输出模型预测是否包含非法数值。

            if out_nan:  # NaN优先级最高，后续相对差异计算将不具备参考意义。
                print("  *** 模型输出包含 NaN！***")  # 提示模型可能数值发散。
            elif out_diff / max(out_scale, 1e-8) < 0.001:  # 用最小分母保护避免除零，并检测相对条件差异是否低于0.1%。
                print("  *** 条件坍缩：模型几乎忽略了文本条件 ***")  # 提示模型输出可能基本不受类别条件影响。
            else:  # 条件差异达到阈值时打印其相对强度。
                print(f"  条件生效程度: {out_diff / max(out_scale, 1e-8) * 100:.2f}%")  # 将相对差异转成百分数显示。

            uncond_emb = text_encoder(torch.tensor([cfg.uncond_id], device=device, dtype=torch.long))  # 取得无条件ID对应的embedding供CFG采样使用。

        # ---- 4. 不同种子验证随机性 ----
        print("\n[步骤4] 不同种子采样验证...")  # 标记随机种子影响测试。
        imgs_seed_test = []  # 创建列表保存两个种子生成的图像数组。
        with torch.no_grad():  # 采样只做推理，不计算梯度。
            txt_emb_0 = text_encoder(torch.tensor([0], device=device, dtype=torch.long))  # 固定使用类别0作为随机性测试条件。
            for seed_val in [1111, 2222]:  # 使用两个不同种子比较随机初始噪声的影响。
                torch.manual_seed(seed_val)  # 固定本轮初始随机数状态。
                if use_cfg:  # checkpoint训练过无条件类别时启用CFG。
                    img = diffusion.ddim_sample_cfg(  # 使用条件和无条件噪声预测进行引导采样。
                        model, txt_emb_0, uncond_emb,  # 传入模型、类别0条件和无条件条件。
                        shape=(1, 3, cfg.img_size, cfg.img_size), steps=100,  # 生成单张RGB图并执行100步反向扩散。
                        guidance_scale=cfg.guidance_scale  # 应用配置的引导强度。
                    )
                else:  # 旧checkpoint没有训练无条件标签时不使用CFG。
                    img = diffusion.ddim_sample(model, txt_emb_0, shape=(1, 3, cfg.img_size, cfg.img_size), steps=100)  # 使用普通条件DDIM生成。
                imgs_seed_test.append(img[0].permute(1, 2, 0).cpu().numpy())  # 去掉batch维并转为CPU上的HWC数组。
            diff_val = np.nanmean(np.abs(imgs_seed_test[0] - imgs_seed_test[1]))  # 计算两张结果的平均像素差，忽略NaN。
            print(f"  不同 seed 输出差异: {diff_val:.6f}")  # 输出随机初始噪声造成的结果差异。

        # ---- 5. 正式生成 ----
        print("\n[步骤5] 正式生成图片...")  # 标记开始生成用于人工查看的类别样本。

        # 5a. 同噪声 + 不同条件
        print("  --- 5a: 同噪声(1234) + 不同条件 ---")  # 标记比较同一初始噪声下类别条件影响的实验。
        test_classes = [1, 3, 8, 11]  # 选择飞机、鸟、狗、卡车四个标签做对照。
        test_classes_names = [cfg.class_names[cls] for cls in test_classes]  # 获取对应类别名称。
        print(f"  测试类别: {test_classes_names}")  # 打印选中的类别名称。
        print(f"  测试类别ID: {test_classes}")  # 打印选中的类别ID。
        
        fig1, axs1 = plt.subplots(1, len(test_classes), figsize=(3 * len(test_classes), 3))  # 按类别数创建一行子图。
        same_noise_imgs = []  # 保存同噪声条件下每个类别的生成结果用于差异计算。
        for idx, cls in enumerate(test_classes):  # 逐个处理选中的类别。
            token_ids = torch.tensor([cls], device=device, dtype=torch.long)  # 将类别标签构造成模型输入张量。
            with torch.no_grad():  # 生成过程不计算梯度。
                txt_emb = text_encoder(token_ids)  # 查表获取当前类别条件向量。
                torch.manual_seed(1234)  # 对每个类别重置相同种子，令初始随机噪声一致。
                if use_cfg:  # 对受过CFG训练的模型使用条件引导采样。
                    img = diffusion.ddim_sample_cfg(  # 执行CFG版DDIM反向扩散。
                        model, txt_emb, uncond_emb,  # 同时提供当前类别与无条件embedding。
                        shape=(1, 3, cfg.img_size, cfg.img_size), steps=100,  # 生成单张指定尺寸图片并用100步去噪。
                        guidance_scale=cfg.guidance_scale  # 使用全局引导尺度。
                    )
                else:  # 兼容未进行无条件训练的旧checkpoint。
                    img = diffusion.ddim_sample(model, txt_emb, shape=(1, 3, cfg.img_size, cfg.img_size), steps=100)  # 使用普通条件DDIM采样。
                img = (img.clamp(-1, 1) + 1) / 2  # 限定并转换像素范围到[0,1]以供显示。
                img_np = img[0].permute(1, 2, 0).cpu().numpy()  # 取单张图、转HWC格式并搬到CPU。
                same_noise_imgs.append(img_np)  # 保存数组以便计算不同条件间的平均差异。
                print(f"    class_{cls}: mean={img_np.mean():.4f}, std={img_np.std():.4f}")  # 输出该图像像素均值和标准差。

            axs1[idx].imshow(img_np)  # 在当前类别对应的子图显示生成结果。
            axs1[idx].set_title(f"same noise | class_{cls} | {cfg.class_names[cls]}")  # 标明共用初始噪声及类别编号。
            axs1[idx].axis("off")  # 隐藏图像坐标轴。

        plt.tight_layout()  # 自动整理子图布局。
        plt.savefig(f"test_same_noise_diff_cond_{cfg.test_step}.png", dpi=300, bbox_inches="tight")  # 保存同噪声、不同条件对比图。

        # 计算同噪声下不同条件的差异
        if len(same_noise_imgs) >= 2:  # 至少有两张图时才可以比较类别条件差异。
            cond_diff = np.mean([  # 对各类别图像两两计算平均像素差，再对所有组合取均值。
                np.abs(same_noise_imgs[i] - same_noise_imgs[j]).mean()  # 计算一对类别结果的平均绝对像素差。
                for i in range(len(same_noise_imgs))  # 遍历每张生成结果作为组合左侧。
                for j in range(i + 1, len(same_noise_imgs))  # 只取右侧后续结果，避免重复和自身比较。
            ])
            print(f"  同噪声不同条件 平均差异: {cond_diff:.6f}")  # 输出整体类别条件变化幅度。

        # 5b. 不同噪声 + 不同条件
        print("  --- 5b: 不同噪声 + 不同条件 ---")  # 标记使用不同初始噪声生成样本的阶段。
        fig2, axs2 = plt.subplots(1, len(test_classes), figsize=(3 * len(test_classes), 3))  # 创建不同噪声结果的横向对比画布。
        diff_noise_imgs = []  # 保存不同噪声采样结果，供后续扩展统计使用。
        for idx, cls in enumerate(test_classes):  # 遍历同一组测试类别。
            token_ids = torch.tensor([cls], device=device, dtype=torch.long)  # 将当前类别编号转换为设备上的长整型张量。
            with torch.no_grad():  # 采样推理阶段关闭梯度计算。
                txt_emb = text_encoder(token_ids)  # 获取当前类别的条件向量。
                torch.manual_seed(4321 + idx * 777)  # 每个类别使用不同且可复现的随机种子。
                if use_cfg:  # checkpoint支持CFG时调用引导采样器。
                    img = diffusion.ddim_sample_cfg(  # 运行CFG条件DDIM生成。
                        model, txt_emb, uncond_emb,  # 提供模型、目标类别和无条件向量。
                        shape=(1, 3, cfg.img_size, cfg.img_size), steps=100,  # 设定单张RGB图形状和反向步数。
                        guidance_scale=cfg.guidance_scale  # 设置类别引导强度。
                    )
                else:  # 对旧的非CFG checkpoint使用普通条件采样。
                    img = diffusion.ddim_sample(model, txt_emb, shape=(1, 3, cfg.img_size, cfg.img_size), steps=100)  # 执行常规DDIM采样。
                img = (img.clamp(-1, 1) + 1) / 2  # 将模型输出转换为用于显示的[0,1]像素。
                img_np = img[0].permute(1, 2, 0).cpu().numpy()  # 转为Matplotlib要求的CPU端HWC数组。
                diff_noise_imgs.append(img_np)  # 保存当前类别生成数组。
                print(f"    class_{cls}: mean={img_np.mean():.4f}, std={img_np.std():.4f}")  # 输出图像统计值以辅助发现过平或异常输出。

            axs2[idx].imshow(img_np)  # 在子图中呈现当前样本。
            axs2[idx].set_title(f"diff noise | class_{cls} | {cfg.class_names[cls]}")  # 标注本图使用独立初始噪声及类别号。
            axs2[idx].axis("off")  # 隐藏坐标轴。

        plt.tight_layout()  # 调整图像和标题布局。
        plt.savefig(f"test_diff_noise_diff_cond_{cfg.test_step}.png", dpi=300, bbox_inches="tight")  # 保存不同初始噪声条件下的类别结果。
        print(f"  保存: test_same_noise_diff_cond_{cfg.test_step}.png / test_diff_noise_diff_cond_{cfg.test_step}.png")  # 列出两张诊断图的文件名。

        plt.show()  # 在交互式环境中显示当前绘制的图像窗口。

        # ---- 6. 总结 ----
        print("\n" + "=" * 60)  # 输出诊断总结的上边界。
        print(f" 诊断总结_{cfg.test_step}")  # 打印结果小节标题。
        print("=" * 60)  # 输出诊断总结的下边界。
        if model_nan or text_nan or out_nan:  # 任意权重或预测含NaN都归为数值异常。
            print("结论: 模型权重/输出包含 NaN，训练发散。需要重新训练。")  # 提示检查数值稳定性并重新训练。
        elif not use_cfg:  # 旧checkpoint未训练无条件类别时不具备有效CFG能力。
            print("结论: 旧 checkpoint 无 CFG，条件区分弱。建议重新训练。")  # 提示CFG兼容分支的限制。
        else:  # 数值正常且checkpoint支持CFG时汇总条件诊断指标。
            print(f"结论: 条件生效程度 {out_diff / max(out_scale, 1e-8) * 100:.2f}%, "  # 显示模型噪声预测对类别变化的相对响应。
                  f"同噪声条件差异 {cond_diff:.4f}") # type: ignore  # 同时显示固定噪声下生成图像的类别间差异。
            if cond_diff > 0.05: # type: ignore  # 将0.05作为当前脚本采用的类别结果差异经验阈值。
                print("  → 条件区分良好！")  # 提示生成结果存在一定类别区分。
            else:  # 差异未达到阈值时提示条件效果偏弱。
                print("  → 条件区分仍偏弱，建议调高 guidance_scale 或增加训练轮数")  # 给出当前诊断逻辑中的后续方向。




if __name__ == "__main__":  # 仅当文件作为主程序运行时执行训练或测试入口。
    main()  # 调用主函数启动脚本流程。
