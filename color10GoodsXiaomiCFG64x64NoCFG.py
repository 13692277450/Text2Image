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

import swanlab
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.net"
from datasets import load_dataset, Dataset

from zoneinfo import ZoneInfo
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import LambdaLR
from datetime import datetime, timezone
import psutil
from tqdm.auto import tqdm
from tabulate import tabulate
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
from rich.console import Console
from rich.table import Table

# ===================== 全局配置 =====================
torch.manual_seed(44)
torch.cuda.manual_seed_all(44)

class Config():
    # ===================== 运行模式 =====================
    train_model = True
    test_model = False
    resume_train = False
    CCP = False

    # ===================== 数据 =====================
    img_size = 64
    img_ch = 3
    transform_resize = 64
    num_classes = 201
    num_workers = 1

    # ===================== 训练 =====================
    T = 1000
    batch_size = 164
    epochs = 500
    lr = 3e-4
    warmup_ratio = 0.01
    ema_decay = 0.999
    clip_norm = 1.0

    # ===================== 模型 =====================
    patch_size = 4
    text_dim = 256
    TinyDiT_Dim = 256
    TinyDiT_TextDim = 256
    TinyDiT_TimeDim = 256
    TinyDiT_Depth = 8
    TinyDiT_NumHeads = 8

    # ===================== 采样 / 预览 =====================
    test_step = 2500
    class_names = [f"class_{i}" for i in range(num_classes)]
    preview_classes = list(range(0, num_classes, 20))
    swanlabEnable = False

    # ===================== 路径 =====================
    ckpt_dir = "./"
    os.makedirs(ckpt_dir, exist_ok=True)
    train_saved_model_name = "tiny-imagenet_64x64color_dit_nocfg.pth"
    resume_train_model_name = "epoch_249_tiny-imagenet_64x64color_dit_cfg.pth"
    test_model_name = "epoch_249_tiny-imagenet_64x64color_dit_cfg.pth"
    ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)
    tblog_dir = os.path.join("./", "tb_logs")
    os.makedirs(tblog_dir, exist_ok=True)

cfg = Config()
# ---------------------- Swanlab 配置项目 ----------------------

# 初始化 SwanLab 项目
# swanlab.init(
#     # 设置项目名
#     project="Text2Image-Color10GoodsXiaomi64x64NoCFG",
#     # mode="local",   # 或 "disabled"

#     # 设置超参数
#     config={
#         "learning_rate": cfg.lr,
#         "architecture": "ViT",
#         "dataset": "FinshionMNIST",
#         "epochs": cfg.epochs,
#     }
# )
# ---------------------- 打印cfg表格 ----------------------
def print_cfg_rich(cfg):
    table = Table(title="Parameters Config", show_lines=True, style="green")
    for i in range(1, 4):
        table.add_column("Key", style="bold blue")
        table.add_column("Value", style="#C9C60D")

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

# ---------------------- 内存检查 ----------------------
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

def dtcn(dt):
    if isinstance(dt, (int, float)):
        dt = datetime.fromtimestamp(dt, tz=timezone.utc)
    elif isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(CN_TZ)

def printTable(data, headers):
    print(tabulate(data, headers=headers, tablefmt="grid"))
    print("-" * 30)

# ---------------------- 系统统计 ----------------------

# 设备选择：优先 XPU，其次 CUDA，再次 MPS，最后 CPU
try:
    import pynvml
    pynvml.nvmlInit()
    HAS_NVML = True
except Exception:
    HAS_NVML = False
    
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
# device = torch.device("cpu" if torch.xpu.is_available() else "cpu")
stats = {}

def get_device_stats(device=None):
    """
    返回当前设备的显存/内存占用指标，兼容 xpu / cuda / mps / cpu。
    """
    assert device is not None
    device_type = device.type if isinstance(device, torch.device) else str(device)
    # 或者
    if isinstance(device, torch.device):
        device_type = device.type
        idx = device.index
    else:
        device_type = str(device).split(":")[0]  # "xpu" / "cuda"
        idx = None
    if device_type == "xpu":
        idx = device.index if device.index is not None else torch.xpu.current_device()
        stats.update({
            "mem/device_type": "xpu",
            "mem/xpu_alloc_gb": torch.xpu.memory_allocated(idx) / 1024**3,
            "mem/xpu_reserved_gb": torch.xpu.memory_reserved(idx) / 1024**3,
            "mem/xpu_max_alloc_gb": torch.xpu.max_memory_allocated(idx) / 1024**3,
            "mem/xpu_max_reserved_gb": torch.xpu.max_memory_reserved(idx) / 1024**3,
        })

    elif device_type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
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

    elif device_type == "mps":
        # MPS 没有细粒度的 allocator 统计，用驱动级内存近似
        stats.update({
            "mem/device_type": "mps",
            "mem/mps_alloc_gb": torch.mps.current_allocated_memory() / 1024**3,
        })

    else:  # cpu
        stats.update({
            "mem/device_type": "cpu",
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
# ---------------------- 图像预处理 ----------------------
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
        half = dim // 2

        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0))
            * torch.arange(0, half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs)

    def forward(self, t):
        # 用模型参数设备作为目标设备，避免 t 本身在 CPU 时误判
        device = self.freqs.device

        # XPU 上直接 int64 -> float32 会触发 UR error，
        # 所以先在 CPU 转换，再搬到目标设备。
        t_f = t.detach().cpu().to(dtype=torch.float32)
        t_f = t_f.to(device=device)

        freqs = self.freqs.to(device=device, dtype=torch.float32) # type: ignore
        args = t_f[:, None] * freqs[None, :] # type: ignore

        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        if self.dim % 2 == 1:
            emb = torch.cat([
                emb,
                torch.zeros_like(emb[:, :1], device=device) # type: ignore
            ], dim=-1)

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
    def __init__(self, img_size=cfg.img_size, patch_size=cfg.patch_size, img_ch=cfg.img_ch, dim=cfg.TinyDiT_Dim,
                 depth=cfg.TinyDiT_Depth, num_heads=cfg.TinyDiT_NumHeads,
                 time_dim=cfg.TinyDiT_TimeDim, text_dim=cfg.TinyDiT_TextDim):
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

# ---------------------- 扩散调度 + DDIM（去掉CFG） ----------------------
class SimpleDiffusion:
    def __init__(self, T=1000, beta_start=3e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.device = device
        self.beta = torch.linspace(beta_start, beta_end, T, device=device)
        self.alpha = 1 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
        self.alpha_bar_cpu = self.alpha_bar.detach().cpu()

    def add_noise(self, x0, t):
        t_cpu = t.detach().to("cpu", dtype=torch.long)
        a_bar = self.alpha_bar_cpu[t_cpu].to(x0.device)[:, None, None, None]
        noise = torch.randn_like(x0)
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise
        return xt, noise

    @torch.no_grad()
    def ddim_sample(self, model, text_emb, shape, steps=100, eta=0.0):
        B = shape[0]
        x = torch.randn(shape, device=self.device)
        seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long)
        for i in range(steps):
            t_idx = int(seq[i].item())
            t_batch = torch.full((B,), float(t_idx), device=self.device, dtype=torch.float32)
            pred_noise = model(x, t_batch, text_emb)
            alpha_bar = self.alpha_bar_cpu[t_idx].to(x.device)
            alpha_bar_next = (
                self.alpha_bar_cpu[int(seq[i + 1].item())].to(x.device)
                if i + 1 < steps else torch.tensor(1.0, device=x.device)
            )
            sigma = eta * torch.sqrt(torch.clamp(
                (1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next), min=0.0
            ))
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise
            x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt
            if sigma > 0:
                x = x + sigma * torch.randn_like(x)
        return x

# ---------------------- 类别条件编码器（200 类，无无条件 ID） ----------------------
class ToyTextEncoder(nn.Module):
    def __init__(self, num_classes=cfg.num_classes, embed_dim=cfg.text_dim):
        super().__init__()
        self.emb = nn.Embedding(num_classes, embed_dim)

    def forward(self, token_ids):
        return self.emb(token_ids)

# ---------------------- EMA ----------------------
class EMA:
    def __init__(self, model, text_encoder, decay=0.999):
        self.model = model
        self.text_encoder = text_encoder
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.shadow_text = {k: v.detach().clone() for k, v in text_encoder.state_dict().items()}

    @torch.no_grad()
    def update(self):
        for k, v in self.model.state_dict().items():
            self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v
        for k, v in self.text_encoder.state_dict().items():
            self.shadow_text[k] = self.decay * self.shadow_text[k] + (1 - self.decay) * v

    @torch.no_grad()
    def apply(self):
        self.model.load_state_dict(self.shadow)
        self.text_encoder.load_state_dict(self.shadow_text)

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

# ---------------------- 辅助：将对象移动到指定设备 ----------------------
def to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj
# ====================== 主函数 ======================
def main():
    # if torch.cuda.is_available():
    #     device = "cuda"
    # elif torch.backends.mps.is_available():
    #     device = "mps"
    # elif torch.xpu.is_available():
    #     device = "xpu"
    # else:
    #     device = "cpu"
    print(f"使用设备Device: {device}")
    # get_system_stats(device)

    writer = None
    print_cfg_rich(cfg)
    pauseKey = input("按任意键继续，按 q 退出程序...")
    if pauseKey == "q":
        return
    log_dir = os.path.join(cfg.tblog_dir, "tb_logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

  

    print("加载 Tiny-ImageNet 数据集...")
    full_ds = load_dataset("zh-plus/tiny-imagenet", split="train", cache_dir="./cache")

    selected_raw_labels = set(range(200))
    per_class_limit = 1000
    counts = {k: 0 for k in selected_raw_labels}
    samples = []
    cfg.class_names = full_ds.features["label"].names

    for item in full_ds:
        lab = item["label"] # type: ignore
        if lab in selected_raw_labels and counts[lab] < per_class_limit:
            samples.append(item)
            counts[lab] += 1
    dataset = Dataset.from_list(samples)

    loader = DataLoader(
        dataset, # type: ignore
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        multiprocessing_context="spawn",
        persistent_workers=True,
    )

    model = TinyDiT(
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        img_ch=cfg.img_ch,
        dim=cfg.TinyDiT_Dim,
        depth=cfg.TinyDiT_Depth,
        num_heads=cfg.TinyDiT_NumHeads,
        time_dim=cfg.TinyDiT_TimeDim,
        text_dim=cfg.TinyDiT_TextDim,
    ).to(device)
    text_encoder = ToyTextEncoder(num_classes=cfg.num_classes, embed_dim=cfg.text_dim).to(device)
    diffusion = SimpleDiffusion(T=cfg.T, device=device)  # type: ignore
    ema = EMA(model, text_encoder, decay=cfg.ema_decay)
    params = list(model.parameters()) + list(text_encoder.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
    
    steps_per_epoch = len(loader)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    epoch = 0
    gstep = 0

    window_loss = 0.0
    window_samples = 0
    start_time = datetime.now()

    # ==================== 训练 ====================
    if cfg.train_model:
        print("训练模型 Starting...")
        model.train()
        text_encoder.train()
        start_epoch = 0
        total_grad_norm = 0.0

        if cfg.resume_train:
            print("恢复训练模型 Starting...")
            checkpoint_files = glob(os.path.join("", f"epoch_*_{cfg.train_saved_model_name}"))
            if checkpoint_files:
                resume_path = max(checkpoint_files, key=lambda path: int(os.path.basename(path).split("_")[1]))
            else:
                resume_path = cfg.resume_train_model_name
            if not os.path.exists(resume_path):
                raise FileNotFoundError(f"No checkpoint found to resume from in {cfg.train_saved_model_name}")
            print(f"Resume from {resume_path}")
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            
            model.load_state_dict(ckpt["model"], strict=True)
            text_encoder.load_state_dict(ckpt["text_encoder"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1
            gstep = ckpt["gstep"]
            ema.shadow = ckpt["ema"]
            if "ema_text" in ckpt:
                ema.shadow_text = ckpt["ema_text"]

            resume_data = [[start_epoch, gstep, total_steps, steps_per_epoch, resume_path]]
            headers = ["Resum Epoch", "Resume Gstep", "Total Steps", "Steps per Epoch", "Resume Path"]
            print("\n")
            printTable(resume_data, headers)

        for epoch in range(start_epoch, cfg.epochs):
            total_loss = 0.0
            mem_Check()

            for batch_idx, (x, labels) in enumerate(loader):
                x = x.to(device)
                labels = labels.to(device)

                B = x.size(0)
                # 去掉 CFG 的条件丢弃：直接使用真实标签
                t = torch.randint(0, cfg.T, (B,), device="cpu", dtype=torch.long).to(device)
              

                
                xt, noise = diffusion.add_noise(x, t)
                text_emb = text_encoder(labels)
                # print("x:", x.device)
                # print("t:", t.device)
                # print("text_emb:", text_emb.device)
                pred = model(xt, t, text_emb)
                loss = F.mse_loss(pred, noise)

                optimizer.zero_grad()
                loss.backward()
                total_grad_norm =torch.nn.utils.clip_grad_norm_(params, cfg.clip_norm)
                optimizer.step()
                scheduler.step()
                ema.update()
                gstep += 1
                total_loss += loss.item() * B
                window_loss += loss.item() * B
                window_samples += B

                if gstep % 20== 0:
                    print("-" * 40 + "\n")
                    print(f"Batch {batch_idx + 1}/{len(loader)} || gstep avg_loss = {window_loss / max(window_samples, 1):.6f}")
                    window_loss = 0.0
                    window_samples = 0
                    print(f"gStep: {gstep}/{total_steps} || loss: {loss.item():.6f} || " 
                        f"LR: {scheduler.get_last_lr()[0]:.6f}  || epoch:{epoch+1} / {cfg.epochs}")
                    print(f"Time now: {datetime.now()} || Time spend: {datetime.now() - start_time}\n")
                    print("*" * 40 + "\n")
                    if writer is not None:
                                    writer.add_scalar("train/window_avg_loss", window_loss / max(window_samples, 1), epoch + 1)
                                    writer.add_scalar("train/gstep_loss", loss.item(), gstep)
                                    writer.add_scalar("train/gstep_lr", scheduler.get_last_lr()[0], gstep)

            avg_loss = total_loss / len(dataset)
            print(f"Epoch {epoch+1} / {cfg.epochs}, avg_loss = {avg_loss:.6f}")
            if writer is not None:
                writer.add_scalar("train/epoch_avg_loss", avg_loss, epoch + 1)
                writer.add_scalar("train/loss_epoch", avg_loss, epoch + 1)
                writer.add_scalar("train/epoch_lr", scheduler.get_last_lr()[0], gstep)
            if cfg.swanlabEnable:
                stats = get_system_stats(device)
                swanlab.log({
                        "train/avg_loss": avg_loss,
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/total_grad_norm": total_grad_norm.item(),   # 返回的是 Tensor    # type: ignore
                        **stats, # type: ignore
                    }, step=gstep)

            if (epoch + 1) % 50 == 0:
                torch.save({
                    "model": model.state_dict(),
                    "text_encoder": text_encoder.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema.shadow,
                    "ema_text": ema.shadow_text,
                    "epoch": epoch,
                    "gstep": gstep,
                }, os.path.join(cfg.ckpt_dir, f"epoch_{epoch}_{cfg.train_saved_model_name}"))
                print(f"Saved checkpoint at epoch {epoch}\n")

            if (epoch + 1) % 5 == 0:
                mem_Check()
                live_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                live_text_state = {k: v.detach().clone() for k, v in text_encoder.state_dict().items()}
                ema.apply()
                model.eval()
                text_encoder.eval()
                with torch.no_grad():
                    fig, axs = plt.subplots(2, 5, figsize=(10, 4))
                    for idx, cls in enumerate(cfg.preview_classes):
                        torch.manual_seed(1000 + cls)
                        tid = torch.tensor([cls], device=device, dtype=torch.long)
                        emb = text_encoder(tid)
                        img = diffusion.ddim_sample(
                            model, emb,
                            shape=(1, 3, cfg.img_size, cfg.img_size), steps=100,
                        )
                        img = (img.clamp(-1, 1) + 1) / 2
                        img_np = img[0].permute(1, 2, 0).cpu().numpy()
                        row, col = idx // 5, idx % 5
                        axs[row][col].imshow(img_np)
                        axs[row][col].set_title(cfg.class_names[cls], fontsize=8)
                        axs[row][col].axis("off")
                    plt.tight_layout()
                    preview_path = os.path.join(cfg.ckpt_dir, f"preMac_64x64_epoch_{epoch}.png")
                    plt.savefig(preview_path, dpi=150, bbox_inches="tight")
                    print(f"Preview saved to {preview_path}")
                    plt.close()
                    if writer is not None:
                        img = Image.open(preview_path).convert("RGB")
                        writer.add_image("preview/classes", np.array(img), epoch + 1, dataformats="HWC")

                model.load_state_dict(live_model_state)
                text_encoder.load_state_dict(live_text_state)
                model.train()
                text_encoder.train()

        torch.save({
            "model": model.state_dict(),
            "text_encoder": text_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "ema": ema.shadow,
            "ema_text": ema.shadow_text,
            "epoch": epoch - 1,
            "gstep": gstep,
        }, cfg.ckpt_path)
        print(f"Final saved to {cfg.ckpt_path}, total time: {datetime.now() - start_time}")
        if writer is not None:
            writer.flush()
            writer.close()

    # ==================== 测试（去掉 CFG） ====================
    if cfg.test_model:
        print("=" * 60)
        print("测试模型 Starting...")
        print("=" * 60)

        print("\n[步骤1] 加载 checkpoint...")
        ckpt = torch.load(os.path.join(cfg.ckpt_dir, cfg.test_model_name), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)

        te_state = ckpt["text_encoder"]
        old_rows = te_state["emb.weight"].shape[0]
        new_rows = text_encoder.emb.num_embeddings
        if old_rows != new_rows:
            print(f"  [兼容] 旧 checkpoint: {old_rows} 类 → 扩展为 {new_rows} 类")
            te_state = expand_emb_state(te_state, new_rows)
        text_encoder.load_state_dict(te_state, strict=True)

        ema.shadow = ckpt["ema"]
        if "ema_text" in ckpt:
            ema_text_state = ckpt["ema_text"]
            if ema_text_state["emb.weight"].shape[0] != new_rows:
                ema_text_state = expand_emb_state(ema_text_state, new_rows)
            ema.shadow_text = ema_text_state
        ema.apply()

        model.eval()
        text_encoder.eval()
        print("  权重加载完成，EMA 已应用")

        print("\n[步骤2] 检查模型权重...")
        model_nan = any(torch.isnan(p).any().item() for p in model.parameters())
        text_nan = any(torch.isnan(p).any().item() for p in text_encoder.parameters())
        print(f"  model 权重含 NaN: {model_nan}")
        print(f"  text_encoder 权重含 NaN: {text_nan}")

        print("\n[步骤3] 诊断 embedding 与模型输出...")
        with torch.no_grad():
            cls_a, cls_b = 0, 5
            e_a = text_encoder(torch.tensor([cls_a], device=device))
            e_b = text_encoder(torch.tensor([cls_b], device=device))
            emb_diff = (e_a - e_b).abs().mean().item()
            print(f"  embedding diff (class_{cls_a} vs class_{cls_b}): {emb_diff:.6f}")
            print(f"  embedding scale: {e_a.abs().mean().item():.6f}")

            torch.manual_seed(999)
            x_test = torch.randn(1, 3, cfg.img_size, cfg.img_size, device=device)
            t_test = torch.tensor([cfg.test_step], device=device)
            out_a = model(x_test, t_test, e_a)
            out_b = model(x_test, t_test, e_b)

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

        print("\n[步骤4] 不同种子采样验证...")
        imgs_seed_test = []
        with torch.no_grad():
            txt_emb_0 = text_encoder(torch.tensor([0], device=device, dtype=torch.long))
            for seed_val in [1111, 2222]:
                torch.manual_seed(seed_val)
                img = diffusion.ddim_sample(
                    model, txt_emb_0,
                    shape=(1, 3, cfg.img_size, cfg.img_size), steps=100
                )
                imgs_seed_test.append(img[0].permute(1, 2, 0).cpu().numpy())
            diff_val = np.nanmean(np.abs(imgs_seed_test[0] - imgs_seed_test[1]))
            print(f"  不同 seed 输出差异: {diff_val:.6f}")

        print("\n[步骤5] 正式生成图片...")
        test_classes = [1, 3, 8, 11]
        test_classes_names = [cfg.class_names[cls] for cls in test_classes]
        print(f"  测试类别: {test_classes_names}")
        print(f"  测试类别ID: {test_classes}")

        # 5a. 同噪声 + 不同条件
        print("  --- 5a: 同噪声(1234) + 不同条件 ---")
        fig1, axs1 = plt.subplots(1, len(test_classes), figsize=(3 * len(test_classes), 3))
        same_noise_imgs = []
        for idx, cls in enumerate(test_classes):
            token_ids = torch.tensor([cls], device=device, dtype=torch.long)
            with torch.no_grad():
                txt_emb = text_encoder(token_ids)
                torch.manual_seed(1234)
                img = diffusion.ddim_sample(
                    model, txt_emb,
                    shape=(1, 3, cfg.img_size, cfg.img_size), steps=100
                )
                img = (img.clamp(-1, 1) + 1) / 2
                img_np = img[0].permute(1, 2, 0).cpu().numpy()
                same_noise_imgs.append(img_np)
                print(f"    class_{cls}: mean={img_np.mean():.4f}, std={img_np.std():.4f}")

            axs1[idx].imshow(img_np)
            axs1[idx].set_title(f"same noise | class_{cls} | {cfg.class_names[cls]}")
            axs1[idx].axis("off")

        plt.tight_layout()
        plt.savefig(f"test_same_noise_diff_cond_{cfg.test_step}.png", dpi=300, bbox_inches="tight")

        if len(same_noise_imgs) >= 2:
            cond_diff = np.mean([
                np.abs(same_noise_imgs[i] - same_noise_imgs[j]).mean()
                for i in range(len(same_noise_imgs))
                for j in range(i + 1, len(same_noise_imgs))
            ])
            print(f"  同噪声不同条件 平均差异: {cond_diff:.6f}")

        # 5b. 不同噪声 + 不同条件
        print("  --- 5b: 不同噪声 + 不同条件 ---")
        fig2, axs2 = plt.subplots(1, len(test_classes), figsize=(3 * len(test_classes), 3))
        diff_noise_imgs = []
        for idx, cls in enumerate(test_classes):
            token_ids = torch.tensor([cls], device=device, dtype=torch.long)
            with torch.no_grad():
                txt_emb = text_encoder(token_ids)
                torch.manual_seed(4321 + idx * 777)
                img = diffusion.ddim_sample(
                    model, txt_emb,
                    shape=(1, 3, cfg.img_size, cfg.img_size), steps=100
                )
                img = (img.clamp(-1, 1) + 1) / 2
                img_np = img[0].permute(1, 2, 0).cpu().numpy()
                diff_noise_imgs.append(img_np)
                print(f"    class_{cls}: mean={img_np.mean():.4f}, std={img_np.std():.4f}")

            axs2[idx].imshow(img_np)
            axs2[idx].set_title(f"diff noise | class_{cls} | {cfg.class_names[cls]}")
            axs2[idx].axis("off")

        plt.tight_layout()
        plt.savefig(f"test_diff_noise_diff_cond_{cfg.test_step}.png", dpi=300, bbox_inches="tight")
        print(f"  保存: test_same_noise_diff_cond_{cfg.test_step}.png / test_diff_noise_diff_cond_{cfg.test_step}.png")

        plt.show()

        print("\n" + "=" * 60)
        print(f" 诊断总结_{cfg.test_step}")
        print("=" * 60)
        if model_nan or text_nan or out_nan:
            print("结论: 模型权重/输出包含 NaN，训练发散。需要重新训练。")
        else:
            print(f"结论: 条件生效程度 {out_diff / max(out_scale, 1e-8) * 100:.2f}%, "
                  f"同噪声条件差异 {cond_diff:.4f}") # type: ignore
            if cond_diff > 0.05: # type: ignore
                print("  → 条件区分良好！")
            else:
                print("  → 条件区分仍偏弱，建议增加训练轮数或调整条件注入")

if __name__ == "__main__":
    main()