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

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

from zoneinfo import ZoneInfo
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.optim.lr_scheduler import LambdaLR
from datetime import datetime, timezone
import psutil
from datasets import load_dataset
from PIL import Image


# ===================== 全局配置（Tiny-ImageNet） =====================
torch.manual_seed(44)
torch.cuda.manual_seed_all(44)

train_model = False
test_model = True
resume_train = False

CCP = False
ckpt_dir = "./"
os.makedirs(ckpt_dir, exist_ok=True)
# train_saved_model_name = "color_dit_cfg.pth"
train_saved_model_name = "color_dit_cfg.pth"
ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)

# 模型配置（64x64 图片 resize 到 32x32 以加速训练）
img_size = 64
img_ch = 3
patch_size = 4
text_dim = 128
T = 1000
batch_size = 512
epochs = 700
lr = 3e-4
warmup_ratio = 0.05
ema_decay = 0.99
clip_norm = 1.0

# ===== Tiny-ImageNet 有 200 个类别 =====
num_classes = 10
uncond_id = num_classes          # 200 = 无条件 token
cond_drop_prob = 0.1
guidance_scale = 6.0

# 类别名称（Tiny-ImageNet 用 WordNet ID，这里用 class_N）
class_names = [f"class_{i}" for i in range(num_classes)]

# 训练预览：从 200 类中选 10 个展示
preview_classes = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180]

# ===== 全局配置（改成 10 类类别） =====
# num_classes = 10a
# uncond_id = num_classes   # 10 作为无条件 token
# cond_drop_prob = 0.1
# guidance_scale = 1.0

# 类别名称
class_names = [f"class_{i}" for i in range(num_classes)]
preview_classes = list(range(num_classes))  # 预览全部 10 类
#==============================================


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


# ---------------------- 图像预处理 transform ----------------------
transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),  # 64x64 → 32x32
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


def collate_fn(batch):
    """将 HuggingFace Dataset 的 dict 格式转成 (images, labels) 张量"""
    imgs = []
    labels = []
    for item in batch:
        img = item['image']
        # 确保是 PIL RGB 图像
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert('RGB')
        img = transform(img)
        imgs.append(img)
        labels.append(item['label'])
    return torch.stack(imgs), torch.tensor(labels, dtype=torch.long)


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
    def __init__(self, img_size=32, patch_size=4, img_ch=3, dim=128,
                 depth=4, num_heads=4, time_dim=128, text_dim=128):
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
    def ddim_sample(self, model, text_emb, shape, steps=50, eta=0.0):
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
    def ddim_sample_cfg(self, model, text_emb, uncond_emb, shape,
                        steps=50, eta=0.0, guidance_scale=1.0):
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


# ====================== 主函数 ======================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)

    # ===== 加载 Tiny-ImageNet =====
    # print("加载 Tiny-ImageNet 数据集...")
    # dataset = load_dataset("zh-plus/tiny-imagenet", split="train[:10000]")
    # print(f"数据集大小: {len(dataset)}")
    # print(f"样本格式: {dataset[0].keys()}")
    # sample_img = dataset[0]['image']
    # print(f"图片类型: {type(sample_img)}, 尺寸: {sample_img.size if hasattr(sample_img, 'size') else 'N/A'}")
    # print(f"标签范围: 0 ~ {num_classes - 1}")

    
    # ===== 加载 Tiny-ImageNet，筛选 10 类，每类最多 1000 张 =====
    print("加载 Tiny-ImageNet 数据集...")
    full_ds = load_dataset("zh-plus/tiny-imagenet", split="train")

    # 选取原始标签 0~9
    selected_raw_labels = set(range(10))
    per_class_limit = 1000
    counts = {k: 0 for k in selected_raw_labels}
    samples = []

    for item in full_ds:
        lab = item["label"] # pyright: ignore[reportCallIssue, reportArgumentType]
        if lab in selected_raw_labels and counts[lab] < per_class_limit:
            samples.append(item)
            counts[lab] += 1

    # 重映射标签：原 0~9 → 新 0~9
    # 构建新 dataset，并且在 collate 里保证标签范围 0~9
    from datasets import Dataset
    dataset = Dataset.from_list(samples)
    print(f"筛选后数据集大小: {len(dataset)}")
    print("每类数量：", counts)
    print(f"新标签范围: 0 ~ {num_classes - 1}")
#==============================================



    # 使用 collate_fn 处理 HuggingFace dict 格式
    loader = DataLoader(
        dataset, # type: ignore
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,  # 关键：把 dict 转成 (images, labels)
    )

    # ===== 模型 =====
    model = TinyDiT(img_size=img_size, patch_size=patch_size, img_ch=img_ch, dim=128,
                    depth=4, num_heads=4, time_dim=128, text_dim=text_dim).to(device)
    text_encoder = ToyTextEncoder(num_classes=num_classes + 1, embed_dim=text_dim).to(device)  # 201
    diffusion = SimpleDiffusion(T=T, device=device)

    ema = EMA(model, text_encoder, decay=ema_decay)
    params = list(model.parameters()) + list(text_encoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    gstep = 0
    start_time = datetime.now()

    # ==================== 训练 ====================
    if train_model:
        print("训练模型 Starting...")
        model.train()
        text_encoder.train()
        start_epoch = 0

        if resume_train:
            print("恢复训练模型 Starting...")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            text_encoder.load_state_dict(ckpt["text_encoder"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1
            gstep = ckpt["gstep"]
            ema.shadow = ckpt["ema"]
            if "ema_text" in ckpt:
                ema.shadow_text = ckpt["ema_text"]

        for epoch in range(start_epoch, epochs):
            total_loss = 0.0
            for x, labels in loader:
                x = x.to(device)
                labels = labels.to(device)

                # CFG: 随机丢弃条件
                B = x.size(0)
                drop_mask = torch.rand(B, device=device) < cond_drop_prob
                labels = labels.clone()
                labels[drop_mask] = uncond_id  # 200 = 无条件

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
                ema.update()
                gstep += 1
                total_loss += loss.item() * B

                if gstep % 50 == 0:
                    mem_Check()
                    print("-" * 40 + "\n")
                    print(f"gStep: {gstep}/{total_steps} loss: {loss.item():.6f} "
                            f"LR: {scheduler.get_last_lr()[0]:.6f} epoch:{epoch}")
                    print(f"Time now: {datetime.now()} || Time spend: {datetime.now() - start_time}\n")
                    print(f"Epoch {epoch+1}/{epochs}, avg_loss = {avg_loss:.6f}") # pyright: ignore[reportPossiblyUnboundVariable]
                    print("*" * 40 + "\n")
            avg_loss = total_loss / len(dataset)
            

            # 每 50 epoch 保存一次并预览（200 类太多，10000 样本较少）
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
                }, os.path.join(ckpt_dir, f"epoch_{epoch}_{train_saved_model_name}"))
                print(f"Saved checkpoint at epoch {epoch}\n")

                ema.apply()
                model.eval()
                text_encoder.eval()
                with torch.no_grad():
                    uncond_emb = text_encoder(torch.tensor([uncond_id], device=device, dtype=torch.long))
                    fig, axs = plt.subplots(2, 5, figsize=(10, 4))
                    for idx, cls in enumerate(preview_classes):
                        torch.manual_seed(1000 + cls)
                        tid = torch.tensor([cls], device=device, dtype=torch.long)
                        emb = text_encoder(tid)
                        img = diffusion.ddim_sample_cfg(
                            model, emb, uncond_emb,
                            shape=(1, 3, img_size, img_size), steps=50,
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
                    print(f"Preview saved to preview_epoch_{epoch}.png")
                    plt.close()
                model.train()
                text_encoder.train()

        torch.save({
            "model": model.state_dict(),
            "text_encoder": text_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "ema": ema.shadow,
            "ema_text": ema.shadow_text,
            "epoch": epochs - 1,
            "gstep": gstep,
        }, ckpt_path)
        print(f"Final saved to {ckpt_path}, total time: {datetime.now() - start_time}")

    # ==================== 测试（带完整诊断） ====================
    if test_model:
        print("=" * 60)
        print("测试模型 Starting...")
        print("=" * 60)

        name_to_cls = {name: i for i, name in enumerate(class_names)}

        # ---- 1. 加载 checkpoint ----
        print("\n[步骤1] 加载 checkpoint...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)

        te_state = ckpt["text_encoder"]
        old_rows = te_state["emb.weight"].shape[0]
        new_rows = text_encoder.emb.num_embeddings
        use_cfg = True

        if old_rows != new_rows:
            print(f"  [兼容] 旧 checkpoint: {old_rows} 类 → 扩展为 {new_rows} 类")
            te_state = expand_emb_state(te_state, new_rows)
            use_cfg = old_rows >= num_classes + 1  # 只有训练过 CFG 才能用
            if not use_cfg:
                print(f"  [兼容] 旧模型未训练 CFG，将使用普通 DDIM")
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

        # ---- 2. 检查权重 NaN ----
        print("\n[步骤2] 检查模型权重...")
        model_nan = any(torch.isnan(p).any().item() for p in model.parameters())
        text_nan = any(torch.isnan(p).any().item() for p in text_encoder.parameters())
        print(f"  model 权重含 NaN: {model_nan}")
        print(f"  text_encoder 权重含 NaN: {text_nan}")

        # ---- 3. 诊断 ----
        print("\n[步骤3] 诊断 embedding 与模型输出...")
        with torch.no_grad():
            # 取两个不同类别对比
            cls_a, cls_b = 0, 5  # class_0 vs class_100
            e_a = text_encoder(torch.tensor([cls_a], device=device))
            
            print("cls_b =", cls_b, type(cls_b))
            print("emb num_embeddings =", text_encoder.emb.num_embeddings)
            print("emb weight shape =", text_encoder.emb.weight.shape)
            
            e_b = text_encoder(torch.tensor([cls_b], device=device))
            emb_diff = (e_a - e_b).abs().mean().item()
            print(f"  embedding diff (class_{cls_a} vs class_{cls_b}): {emb_diff:.6f}")
            print(f"  embedding scale: {e_a.abs().mean().item():.6f}")

            torch.manual_seed(999)
            x_test = torch.randn(1, 3, img_size, img_size, device=device)
            t_test = torch.tensor([500], device=device)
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

            uncond_emb = text_encoder(torch.tensor([uncond_id], device=device, dtype=torch.long))

        # ---- 4. 不同种子验证随机性 ----
        print("\n[步骤4] 不同种子采样验证...")
        imgs_seed_test = []
        with torch.no_grad():
            txt_emb_0 = text_encoder(torch.tensor([0], device=device, dtype=torch.long))
            for seed_val in [1111, 2222]:
                torch.manual_seed(seed_val)
                if use_cfg:
                    img = diffusion.ddim_sample_cfg(
                        model, txt_emb_0, uncond_emb,
                        shape=(1, 3, img_size, img_size), steps=50,
                        guidance_scale=guidance_scale
                    )
                else:
                    img = diffusion.ddim_sample(model, txt_emb_0, shape=(1, 3, img_size, img_size), steps=50)
                imgs_seed_test.append(img[0].permute(1, 2, 0).cpu().numpy())
            diff_val = np.nanmean(np.abs(imgs_seed_test[0] - imgs_seed_test[1]))
            print(f"  不同 seed 输出差异: {diff_val:.6f}")

        # ---- 5. 正式生成 ----
        print("\n[步骤5] 正式生成图片...")

        # 5a. 同噪声 + 不同条件
        print("  --- 5a: 同噪声(1234) + 不同条件 ---")
        test_classes = [0, 2, 5, 9]  # 选 4 个类别
        fig1, axs1 = plt.subplots(1, len(test_classes), figsize=(3 * len(test_classes), 3))
        same_noise_imgs = []
        for idx, cls in enumerate(test_classes):
            token_ids = torch.tensor([cls], device=device, dtype=torch.long)
            with torch.no_grad():
                txt_emb = text_encoder(token_ids)
                torch.manual_seed(1234)  # 同一初始噪声
                if use_cfg:
                    img = diffusion.ddim_sample_cfg(
                        model, txt_emb, uncond_emb,
                        shape=(1, 3, img_size, img_size), steps=50,
                        guidance_scale=guidance_scale
                    )
                else:
                    img = diffusion.ddim_sample(model, txt_emb, shape=(1, 3, img_size, img_size), steps=50)
                img = (img.clamp(-1, 1) + 1) / 2
                img_np = img[0].permute(1, 2, 0).cpu().numpy()
                same_noise_imgs.append(img_np)
                print(f"    class_{cls}: mean={img_np.mean():.4f}, std={img_np.std():.4f}")

            axs1[idx].imshow(img_np)
            axs1[idx].set_title(f"same noise | class_{cls}")
            axs1[idx].axis("off")

        plt.tight_layout()
        plt.savefig("test_same_noise_diff_cond.png", dpi=150, bbox_inches="tight")

        # 计算同噪声下不同条件的差异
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
                torch.manual_seed(4321 + idx * 777)  # 不同种子
                if use_cfg:
                    img = diffusion.ddim_sample_cfg(
                        model, txt_emb, uncond_emb,
                        shape=(1, 3, img_size, img_size), steps=50,
                        guidance_scale=guidance_scale
                    )
                else:
                    img = diffusion.ddim_sample(model, txt_emb, shape=(1, 3, img_size, img_size), steps=50)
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

        # ---- 6. 总结 ----
        print("\n" + "=" * 60)
        print("诊断总结")
        print("=" * 60)
        if model_nan or text_nan or out_nan:
            print("结论: 模型权重/输出包含 NaN，训练发散。需要重新训练。")
        elif not use_cfg:
            print("结论: 旧 checkpoint 无 CFG，条件区分弱。建议重新训练。")
        else:
            print(f"结论: 条件生效程度 {out_diff / max(out_scale, 1e-8) * 100:.2f}%, "
                  f"同噪声条件差异 {cond_diff:.4f}") # type: ignore
            if cond_diff > 0.05: # type: ignore
                print("  → 条件区分良好！")
            else:
                print("  → 条件区分仍偏弱，建议调高 guidance_scale 或增加训练轮数")


if __name__ == "__main__":
    main()