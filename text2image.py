# %% [code]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

# import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
# %% [code]
from diffusers import StableDiffusionPipeline # type: ignore
from PIL import Image

def mainProcess():
    # 加载模型，这里用轻量的 sd-v1-5
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16
    )

    # 有 cuda 就放 GPU，否则 CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)

    # 提示词
    prompt = "a cute bird sitting on a wooden table, soft lighting, realistic photo"
    negative_prompt = "ugly, blurry, low quality, deformed, extra limbs"

    # 生成
    image: Image.Image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0] # type: ignore

    # 保存
    image.save("output.png")
    print("图片已保存为 output.png")
    image.show()

# if __name__ == "__main__":
#     mainProcess()


# %% [code]


# ---------------------- 1. 简单的时间嵌入（扩散时间步编码） ----------------------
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


# ---------------------- 2. 简单残差块（给 UNet 用） ----------------------
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, text_dim):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch)
        )
        self.text_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(text_dim, out_ch)
        )
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb, text_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)

        # 时间 + 文本条件注入
        t_bias = self.time_mlp(t_emb)[:, :, None, None]
        txt_bias = self.text_mlp(text_emb)[:, :, None, None]
        h = h + t_bias + txt_bias

        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h)
        return h + self.shortcut(x)


# ---------------------- 3. 极简条件 UNet（文生图核心） ----------------------
class TinyUNet(nn.Module):
    def __init__(self, img_ch=3, base_ch=64, time_dim=128, text_dim=128):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.text_proj = nn.Linear(text_dim, text_dim)

        self.in_conv = nn.Conv2d(img_ch, base_ch, 3, padding=1)

        # 下采样
        self.down1 = ResBlock(base_ch, base_ch * 2, time_dim, text_dim)
        self.down2 = ResBlock(base_ch * 2, base_ch * 4, time_dim, text_dim)
        self.downsample = nn.MaxPool2d(2)

        # 中间
        self.mid = ResBlock(base_ch * 4, base_ch * 4, time_dim, text_dim)

        # 上采样
        self.up2 = ResBlock(base_ch * 4, base_ch * 2, time_dim, text_dim)
        self.up1 = ResBlock(base_ch * 2, base_ch, time_dim, text_dim)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear")

        self.out_conv = nn.Conv2d(base_ch, img_ch, 3, padding=1)

    def forward(self, x, t, text_emb):
        t_emb = self.time_emb(t)
        txt_emb = self.text_proj(text_emb)

        x = self.in_conv(x)
        x1 = self.down1(x, t_emb, txt_emb)
        x = self.downsample(x1)
        x2 = self.down2(x, t_emb, txt_emb)
        x = self.downsample(x2)

        x = self.mid(x, t_emb, txt_emb)

        x = self.upsample(x)
        x = self.up2(x + x2, t_emb, txt_emb)
        x = self.upsample(x)
        x = self.up1(x + x1, t_emb, txt_emb)

        return self.out_conv(x)


# ---------------------- 4. 扩散调度（加噪、去噪） ----------------------
class SimpleDiffusion:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        self.T = T
        self.beta = torch.linspace(beta_start, beta_end, T)
        self.alpha = 1 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def add_noise(self, x0, t):
        a_bar = self.alpha_bar[t][:, None, None, None]
        noise = torch.randn_like(x0)
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise
        return xt, noise

    @torch.no_grad()
    def sample(self, model, text_emb, shape, device):
        x = torch.randn(shape, device=device)
        for t in reversed(range(self.T)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            pred_noise = model(x, t_batch, text_emb)
            beta_t = self.beta[t].to(device)
            alpha_t = self.alpha[t].to(device)
            alpha_bar_t = self.alpha_bar[t].to(device)

            mu = (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * pred_noise) / torch.sqrt(alpha_t)
            if t > 0:
                sigma = torch.sqrt(beta_t)
                x = mu + sigma * torch.randn_like(x)
            else:
                x = mu
        return x


# ---------------------- 5. 假文本编码器（玩具版，替代 CLIP） ----------------------
class ToyTextEncoder(nn.Module):
    """真实项目换成 CLIP 文本编码器"""
    def __init__(self, vocab_size=1000, embed_dim=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)

    def forward(self, token_ids):
        # 简单平均池化
        return self.emb(token_ids).mean(dim=1)


# ---------------------- 6. 演示：生成 ----------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size = 32
    text_dim = 128

    model = TinyUNet(img_ch=3, base_ch=64, time_dim=128, text_dim=text_dim).to(device)
    text_encoder = ToyTextEncoder().to(device)
    diffusion = SimpleDiffusion(T=200)

    # 模拟一句提示词的 token（玩具，无实际语义）
    prompt_tokens = torch.tensor([[10, 20, 30, 40]], device=device)
    txt_emb = text_encoder(prompt_tokens)

    # 采样
    model.eval()
    with torch.no_grad():
        img = diffusion.sample(model, txt_emb, shape=(1, 3, img_size, img_size), device=device)
    img = img.clamp(-1, 1)
    img = (img + 1) / 2
    img = img[0].permute(1, 2, 0).cpu()
    
    torch.save(model.state_dict(), "model.pth")
    print("模型已保存为 txt2image_model.pth")    
    
    plt.imshow(img)
    plt.title("Handmade diffusion sample (untrained, noise)")
    plt.show()
    plt.savefig("txt2image_output.png")


if __name__ == "__main__":
    main()
