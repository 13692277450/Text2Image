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
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import LambdaLR
from datetime import datetime, timezone
import psutil


# ===================== 全局配置（CIFAR10 彩色） =====================
torch.manual_seed(44)
torch.cuda.manual_seed_all(44)

train_model = False
test_model = True
resume_train = False

ckpt_dir = "./"
os.makedirs(ckpt_dir, exist_ok=True)
# train_saved_model_name = "cifar10_color_dit.pth"
train_saved_model_name = "D:/Project/AI/Text2Image/epoch_299_cifar10_color_dit.pth"
ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)

# CIFAR10 配置
img_size = 32
img_ch = 3
patch_size = 4
text_dim = 128
T = 1000
batch_size = 64
epochs = 300
lr = 3e-4
warmup_ratio = 0.05
ema_decay = 0.999
clip_norm = 1.0
num_classes = 10
uncond_id = num_classes
cond_drop_prob = 0.1
guidance_scale = 3.0

# CIFAR10 类别名称
cifar10_class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


################ Memroy check #####################

def mem_Check():
    
    # 整机系统内存
    vm = psutil.virtual_memory()
    print(f"总 RAM:      {vm.total / (1024**3):.2f} GB")
    print(f"已用 RAM:    {vm.used / (1024**3):.2f} GB")
    print(f"可用 RAM:    {vm.available / (1024**3):.2f} GB")
    print(f"使用率:       {vm.percent:.1f} %")
    
    # 当前这个 python 进程（你的训练代码）占用
    proc = psutil.Process()
    rss_gb = proc.memory_info().rss / (1024**3)
    print(f"\n当前进程 RSS: {rss_gb:.3f} GB")
    print(" = " * 30)
mem_Check()
################## Convert Kaggle Time to CN local time #########################

CN_TZ = ZoneInfo("Asia/Shanghai")  # or timezone(timedelta(hours=8))

def dtcn(dt):
    if isinstance(dt, (int, float)): #类型判断
        dt = datetime.fromtimestamp(dt, tz=timezone.utc)
    elif isinstance(dt, str):
        dt = datetime.fromisoformat(dt)  # handle Z
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # assume naive is UTC
    return dt.astimezone(CN_TZ)
print(dtcn(datetime.now()), "\n")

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
        self.text_mlp = nn.Sequential(nn.SiLU(), nn.Linear(text_dim, dim * 2))

    def forward(self, x, t_emb, text_emb):
        t_params = self.time_mlp(t_emb).chunk(6, dim=-1)
        t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = t_params
        txt_bias = self.text_mlp(text_emb)
        txt_bias1, txt_bias2 = txt_bias.chunk(2, dim=-1)

        h = self.norm1(x)
        h = h * (1 + t_scale1[:, None, :]) + t_shift1[:, None, :] + txt_bias1[:, None, :]
        attn_out, _ = self.attn(h, h, h)
        x = x + t_gate1[:, None, :] * attn_out

        h = self.norm2(x)
        h = h * (1 + t_scale2[:, None, :]) + t_shift2[:, None, :] + txt_bias2[:, None, :]
        h = self.mlp(h)
        x = x + t_gate2[:, None, :] * h
        return x

# ---------------------- TinyDiT 主干 ----------------------
class TinyDiT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, img_ch=3, dim=128,
                depth=4, num_heads=4, time_dim=128, text_dim=128):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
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

        x = x.view(B, self.hw, self.hw, self.patch_dim)
        x = x.permute(0, 3, 1, 2)
        x = F.pixel_shuffle(x, self.patch_size)
        return x

# ---------------------- 扩散调度 + DDIM 采样 ----------------------
class SimpleDiffusion:
    def __init__(self, T=200, beta_start=3e-4, beta_end=0.02, device="cpu"):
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
            t_batch = torch.full((B,), t, device=self.device, dtype=torch.long) # type: ignore
            pred_noise = model(x, t_batch, text_emb)
            alpha_bar = self.alpha_bar[t]
            alpha_bar_next = self.alpha_bar[seq[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)
            sigma = eta * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_next))
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_next - sigma ** 2, min=0.0)) * pred_noise
            x = torch.sqrt(alpha_bar_next) * pred_x0 + dir_xt
            if sigma > 0:
                x = x + sigma * torch.randn_like(x)
        return x

    @torch.no_grad()
    def ddim_sample_cfg(self, model, text_emb, uncond_emb, shape,
                        steps=100, eta=0.0, guidance_scale=1.0):
        B = shape[0]
        x = torch.randn(shape, device=self.device)
        seq = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=self.device)
        for i in range(steps):
            t = seq[i]
            t_batch = torch.full((B,), t, device=self.device, dtype=torch.long) # pyright: ignore[reportCallIssue, reportArgumentType]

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

# ---------------------- 类别条件编码器 ----------------------
class ToyTextEncoder(nn.Module):
    def __init__(self, num_classes=11, embed_dim=128):
        super().__init__()
        self.emb = nn.Embedding(num_classes, embed_dim)

    def forward(self, token_ids):
        return self.emb(token_ids)

# ---------------------- EMA 工具 ----------------------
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

# ---------------------- 训练主函数 ----------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)

    # CIFAR10 RGB 归一化，范围 [-1,1]
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = datasets.CIFAR10(root="./data", train=True, download=False, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = TinyDiT(img_size=img_size, patch_size=patch_size, img_ch=img_ch, dim=128,
                    depth=4, num_heads=4, time_dim=128, text_dim=text_dim).to(device)
    text_encoder = ToyTextEncoder(num_classes=num_classes + 1, embed_dim=text_dim).to(device)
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

    if train_model:
        model.train()
        text_encoder.train()
        start_epoch = 0

        if resume_train:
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

                labels = labels.clone()
                drop_mask = torch.rand(x.size(0), device=device) < cond_drop_prob
                labels[drop_mask] = uncond_id

                t = torch.randint(0, T, (x.size(0),), device=device, dtype=torch.long)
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

                total_loss += loss.item() * x.size(0)

                if gstep % 1000 == 0:
                    mem_Check()
                    print(f"gStep: {gstep}/{total_steps} loss: {loss.item():.6f} LR: {scheduler.get_last_lr()[0]:.6f} epoch:{epoch}")
                    print(f"Time now: {dtcn(datetime.now())} || Time spend: {datetime.now() - start_time}")

            avg_loss = total_loss / len(dataset)
            print(f"Epoch {epoch+1}/{epochs}, avg_loss = {avg_loss:.6f}")

            if (epoch + 1) % 100 == 0:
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
                print(f"Saved checkpoint at epoch {epoch}")

                # 预览：彩色 2×5
                live_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                live_text_state = {k: v.detach().clone() for k, v in text_encoder.state_dict().items()}
                ema.apply()
                model.eval()
                text_encoder.eval()
                with torch.no_grad():
                    uncond_emb = text_encoder(torch.tensor([uncond_id], device=device))
                    fig, axs = plt.subplots(2, 5, figsize=(10, 4))
                    for cls in range(10):
                        torch.manual_seed(1000 + cls)
                        tid = torch.tensor([cls], device=device, dtype=torch.long)
                        emb = text_encoder(tid)
                        img = diffusion.ddim_sample_cfg(
                            model, emb, uncond_emb,
                            shape=(1, 3, 32, 32), steps=100,
                            guidance_scale=guidance_scale
                        )
                        img = (img.clamp(-1, 1) + 1) / 2
                        # 转 HWC，RGB
                        img_np = img[0].permute(1, 2, 0).cpu().numpy()
                        axs[cls // 5][cls % 5].imshow(img_np)
                        axs[cls // 5][cls % 5].set_title(cifar10_class_names[cls], fontsize=8)
                        axs[cls // 5][cls % 5].axis("off")
                    plt.tight_layout()
                    plt.savefig(os.path.join(ckpt_dir, f"color_epoch_{epoch}.png"), dpi=150, bbox_inches="tight")
                    print(f"Color preview saved to {os.path.join(ckpt_dir, f'color_epoch_{epoch}.png')}")
                    plt.close()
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
            "epoch": epochs - 1,
            "gstep": gstep,
        }, ckpt_path)
        print(f"Final saved to {ckpt_path}, total time: {datetime.now() - start_time}")

    if test_model:
        # 用类别名称映射
        name_to_cls = {name: i for i, name in enumerate(cifar10_class_names)}
        prompt = "bird"  # 改成你想要的：airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
        cls_id = name_to_cls[prompt]
        token_ids = torch.tensor([cls_id], device=device, dtype=torch.long)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)

        te_state = ckpt["text_encoder"]
        old_rows = te_state["emb.weight"].shape[0]
        new_rows = text_encoder.emb.num_embeddings
        use_cfg = old_rows >= new_rows
        if old_rows != new_rows:
            w = te_state["emb.weight"]
            expanded = torch.zeros(new_rows, w.shape[1], dtype=w.dtype)
            expanded[:old_rows] = w
            expanded[old_rows:] = w.mean(dim=0, keepdim=True)
            te_state = dict(te_state)
            te_state["emb.weight"] = expanded
        text_encoder.load_state_dict(te_state, strict=True)

        ema.shadow = ckpt["ema"]
        if "ema_text" in ckpt:
            ema_text_state = ckpt["ema_text"]
            old_text_rows = ema_text_state["emb.weight"].shape[0]
            if old_text_rows != new_rows:
                w = ema_text_state["emb.weight"]
                expanded = torch.zeros(new_rows, w.shape[1], dtype=w.dtype)
                expanded[:old_text_rows] = w
                expanded[old_text_rows:] = w.mean(dim=0, keepdim=True)
                ema_text_state = dict(ema_text_state)
                ema_text_state["emb.weight"] = expanded
            ema.shadow_text = ema_text_state
        ema.apply()

        model.eval()
        text_encoder.eval()
        with torch.no_grad():
            txt_emb = text_encoder(token_ids)
            uncond_emb = text_encoder(torch.tensor([uncond_id], device=device))
            torch.manual_seed(1234)
            if use_cfg:
                img = diffusion.ddim_sample_cfg(
                    model, txt_emb, uncond_emb,
                    shape=(1, 3, 32, 32), steps=100,
                    guidance_scale=guidance_scale
                )
            else:
                img = diffusion.ddim_sample(model, txt_emb, shape=(1, 3, 32, 32), steps=100)
            img = img.clamp(-1, 1)
            img = (img + 1) / 2
            img_np = img[0].permute(1, 2, 0).cpu().numpy()

        plt.imshow(img_np)
        plt.title(f"Generated: {prompt}")
        plt.axis("off")
        plt.savefig("cifar10_color_output.png", dpi=150, bbox_inches="tight")
        print("图片已保存为 cifar10_color_output.png")
        plt.show()

if __name__ == "__main__":
    main()
