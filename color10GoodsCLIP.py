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

# 下载慢时启用镜像（在导入 transformers 之前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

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
from transformers import CLIPTextModel, CLIPTokenizer


# ===================== 全局配置（CIFAR10 彩色 + CLIP） =====================
torch.manual_seed(44)
torch.cuda.manual_seed_all(44)

train_model = False
test_model =  True
resume_train = False

ckpt_dir = "./"
os.makedirs(ckpt_dir, exist_ok=True)
train_saved_model_name = "cifar10_color_dit_clip1220.pth"
ckpt_path = os.path.join(ckpt_dir, train_saved_model_name)

# CIFAR10 配置
img_size = 32
img_ch = 3
patch_size = 4
text_dim = 128                      # DiT 内部使用的文本条件维度
clip_model_name = "openai/clip-vit-base-patch32"
clip_dim = 512                      # CLIP ViT-B/32 文本输出维度
T = 1000
batch_size = 128
epochs = 400
lr = 4e-4
warmup_ratio = 0.05
ema_decay = 0.999
clip_norm = 1.0

cifar10_class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# 每个类别对应的自然语言提示词，CLIP 编码时使用
cifar10_prompts = [f"a photo of a {name}" for name in cifar10_class_names]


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


# ---------------------- DiT Block（时间 + 文本 scale/shift 调制） ----------------------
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


# ---------------------- 扩散调度 + DDIM 采样 ----------------------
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
            t_batch = torch.full((B,), t, device=self.device, dtype=torch.long) # pyright: ignore[reportArgumentType, reportCallIssue]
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


# ---------------------- CLIP 文本编码器 + 投影 ----------------------
class CLIPTextEncoder(nn.Module):
    """冻结 CLIP 文本编码器，只训练投影层。"""

    def __init__(self, model_name="openai/clip-vit-base-patch32", out_dim=128):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        # self.clip = CLIPTextModel.from_pretrained(model_name)
        self.clip = CLIPTextModel.from_pretrained(
            model_name,
            use_safetensors=False,   # 强制用 pytorch_model.bin
        )
        for p in self.clip.parameters():
            p.requires_grad = False
        self.clip.eval()
        self.proj = nn.Linear(self.clip.config.hidden_size, out_dim)

    def encode_prompts(self, texts, device):
        """把一批英文提示词编码为 [B, out_dim]。"""
        with torch.no_grad():
            inputs = self.tokenizer(
                texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(device)
            clip_out = self.clip(**inputs).pooler_output  # [B, 512]
        return self.proj(clip_out)                     # [B, out_dim]

    def forward(self, texts, device):
        return self.encode_prompts(texts, device)


# ---------------------- EMA 工具（跟踪 DiT + 投影层） ----------------------
class EMA:
    def __init__(self, model, ema_modules, decay=0.999):
        self.model = model
        self.ema_modules = ema_modules  # 需要跟踪的其他模块，如 text_encoder.proj
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.shadow_text = {}
        for name, mod in ema_modules.items():
            self.shadow_text[name] = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    @torch.no_grad()
    def update(self):
        for k, v in self.model.state_dict().items():
            self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v
        for name, mod in self.ema_modules.items():
            for k, v in mod.state_dict().items():
                self.shadow_text[name][k] = self.decay * self.shadow_text[name][k] + (1 - self.decay) * v

    @torch.no_grad()
    def apply(self):
        self.model.load_state_dict(self.shadow)
        for name, mod in self.ema_modules.items():
            mod.load_state_dict(self.shadow_text[name])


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

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = datasets.CIFAR10(root="./data", train=True, download=False, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = TinyDiT(img_size=img_size, patch_size=patch_size, img_ch=img_ch, dim=128,
                    depth=4, num_heads=4, time_dim=128, text_dim=text_dim).to(device)

    # CLIP 编码器（冻结） + 可训练投影层
    text_encoder = CLIPTextEncoder(model_name=clip_model_name, out_dim=text_dim).to(device)

    diffusion = SimpleDiffusion(T=T, device=device)

    # 只跟踪 model 和 text_encoder.proj 的 EMA，CLIP 本身冻结
    ema = EMA(model, {"text_proj": text_encoder.proj}, decay=ema_decay)

    # 优化器只训练 DiT + text_encoder 的投影层
    params = list(model.parameters()) + list(text_encoder.proj.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    gstep = 0
    start_time = datetime.now()

    # 预先缓存每个类别的 CLIP embedding，训练时按 label 查表，省去反复编码
    with torch.no_grad():
        class_embeds = text_encoder.encode_prompts(cifar10_prompts, device)  # [10, text_dim]

    if train_model:
        print("训练模型Starting...")
        model.train()
        text_encoder.proj.train()
        start_epoch = 0

        if resume_train:
            print("恢复训练模型Starting...")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            text_encoder.proj.load_state_dict(ckpt["text_proj"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1
            gstep = ckpt["gstep"]
            ema.shadow = ckpt["ema"]
            if "ema_text" in ckpt:
                ema.shadow_text = ckpt["ema_text"]
            # 恢复后重新计算类别的缓存 embedding
            with torch.no_grad():
                class_embeds = text_encoder.encode_prompts(cifar10_prompts, device)

        for epoch in range(start_epoch, epochs):
            total_loss = 0.0
            for x, labels in loader:
                x = x.to(device)
                labels = labels.to(device)

                t = torch.randint(0, T, (x.size(0),), device=device, dtype=torch.long)
                xt, noise = diffusion.add_noise(x, t)

                # 用缓存的类别 CLIP embedding，不用每个 batch 重新跑 tokenizer/CLIP
                text_emb = class_embeds[labels]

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
                    print("n-" * 40 + "\n")
                    print(f"gStep: {gstep}/{total_steps} loss: {loss.item():.6f} LR: {scheduler.get_last_lr()[0]:.6f} epoch:{epoch}")
                    print(f"Time now: {datetime.now()} || Time spend: {datetime.now() - start_time}\n")

            avg_loss = total_loss / len(dataset)
            print(f"Epoch {epoch+1}/{epochs}, avg_loss = {avg_loss:.6f}")
            print("*" * 40 + "\n")

            if (epoch + 1) % 200 == 0:
                torch.save({
                    "model": model.state_dict(),
                    "text_proj": text_encoder.proj.state_dict(),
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
                text_encoder.proj.eval()
                with torch.no_grad():
                    # 用 EMA 后的 proj 重新编码类别 prompt
                    eval_class_embeds = text_encoder.encode_prompts(cifar10_prompts, device)
                    fig, axs = plt.subplots(2, 5, figsize=(10, 4))
                    for cls in range(10):
                        torch.manual_seed(1000 + cls)
                        emb = eval_class_embeds[cls:cls + 1]
                        img = diffusion.ddim_sample(model, emb, shape=(1, 3, 32, 32), steps=50)
                        img = (img.clamp(-1, 1) + 1) / 2
                        img_np = img[0].permute(1, 2, 0).cpu().numpy()
                        axs[cls // 5][cls % 5].imshow(img_np)
                        axs[cls // 5][cls % 5].set_title(cifar10_class_names[cls], fontsize=8)
                        axs[cls // 5][cls % 5].axis("off")
                    plt.tight_layout()
                    plt.savefig(os.path.join(ckpt_dir, f"color_epoch_{epoch}.png"), dpi=150, bbox_inches="tight")
                    print(f"Color preview saved to {os.path.join(ckpt_dir, f'color_epoch_{epoch}.png')}")
                    plt.close()
                model.train()
                text_encoder.proj.train()

        torch.save({
            "model": model.state_dict(),
            "text_proj": text_encoder.proj.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "ema": ema.shadow,
            "ema_text": ema.shadow_text,
            "epoch": epochs - 1,
            "gstep": gstep,
        }, ckpt_path)
        print(f"Final saved to {ckpt_path}, total time: {datetime.now() - start_time}")

    if test_model:
        print("测试模型Starting...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        text_encoder.proj.load_state_dict(ckpt["text_proj"], strict=True)
        ema.shadow = ckpt["ema"]
        if "ema_text" in ckpt:
            ema.shadow_text = ckpt["ema_text"]
            ema.apply()

        model.eval()
        text_encoder.proj.eval()

        # 这里可以写任意英文提示词了
        prompts = ["a photo of a deer", "a photo of a bird", "a red airplane flying in the sky"]

        with torch.no_grad():
            embs = text_encoder.encode_prompts(prompts, device)

        fig, axs = plt.subplots(1, len(prompts), figsize=(3 * len(prompts), 3))
        if len(prompts) == 1:
            axs = [axs]
        for idx, prompt in enumerate(prompts):
            with torch.no_grad():
                torch.manual_seed(1234)
                img = diffusion.ddim_sample(model, embs[idx:idx + 1], shape=(1, 3, 32, 32), steps=50)
                img = img.clamp(-1, 1)
                img = (img + 1) / 2
                img_np = img[0].permute(1, 2, 0).cpu().numpy()

            axs[idx].imshow(img_np)
            axs[idx].set_title(prompt, fontsize=8)
            axs[idx].axis("off")

        plt.tight_layout()
        plt.savefig("cifar10_clip_output.png", dpi=150, bbox_inches="tight")
        print("图片已保存为 cifar10_clip_output.png")
        plt.show()


if __name__ == "__main__":
    main()