import swanlab
from torchvision import transforms, datasets
from torchvision.utils import save_image
from monitor_utils import *

# ---------- SwanLab 初始化 ----------
swanlab.init(
    project="gan-imagenet64",
    config={
        "epochs": 500,
        "batch_size": 64,
        "z_dim": 100,
        "num_classes": 1000,
        "lr_g": 2e-4,
        "lr_d": 2e-4,
    },
)

device = "cuda"
z_dim = 100
num_classes = 1000

# ---------- 固定噪声，用于预览一致性 ----------
fixed_z = torch.randn(64, z_dim, device=device)
fixed_labels = torch.randint(0, num_classes, (64,), device=device)

# ---------- 真实数据 & 生成图 DataLoader（FID/IS 用）----------
eval_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])
real_dataset = datasets.ImageFolder("path/to/imagenet_val", transform=eval_transform)
real_loader = torch.utils.data.DataLoader(
    real_dataset, batch_size=64, shuffle=False, num_workers=2
)

# 定期生成并保存到 gen_imgs/，再构建 loader
gen_img_dir = "gen_imgs"
gen_loader = None  # 评估时再构建

# ---------- 训练 ----------
global_step = 0
for epoch in range(start_epoch, 500):
    G.train()
    D.train()
    epoch_g_loss, epoch_d_loss = 0.0, 0.0
    t0 = time.time()

    for real_imgs, real_labels in train_loader:
        real_imgs = real_imgs.to(device)
        real_labels = real_labels.to(device)
        bs = real_imgs.size(0)

        # 采样 z
        z = torch.randn(bs, z_dim, device=device)
        labels = torch.randint(0, num_classes, (bs,), device=device)

        # ---------- 更新 D ----------
        opt_d.zero_grad()
        fake_imgs = G(z, labels).detach()
        d_real = D(real_imgs, real_labels)
        d_fake = D(fake_imgs, labels)
        if isinstance(d_real, (tuple, list)):
            d_real = d_real[0]
        if isinstance(d_fake, (tuple, list)):
            d_fake = d_fake[0]
        d_loss = (
            F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
            + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
        ) * 0.5
        d_loss.backward()
        d_grad_norm = get_grad_norm(D)
        opt_d.step()

        # ---------- 更新 G ----------
        opt_g.zero_grad()
        fake_imgs = G(z, labels)
        g_out = D(fake_imgs, labels)
        if isinstance(g_out, (tuple, list)):
            g_out = g_out[0]
        g_loss = F.binary_cross_entropy_with_logits(g_out, torch.ones_like(g_out))
        g_loss.backward()
        g_grad_norm = get_grad_norm(G)
        opt_g.step()

        # ---------- Step 级监控 ----------
        global_step += 1
        if global_step % 100 == 0:
            # 注意：step 级记录不要每次都算 D 输出统计，开销大
            d_stats = d_output_stats(D, real_imgs[:16], fake_imgs[:16], labels[:16])
            swanlab.log(
                {
                    "train/G_loss": g_loss.item(),
                    "train/D_loss": d_loss.item(),
                    "train/G_grad_norm": g_grad_norm,
                    "train/D_grad_norm": d_grad_norm,
                    "train/G_param_norm": get_param_norm(G),
                    "train/D_param_norm": get_param_norm(D),
                    "train/lr_g": opt_g.param_groups[0]["lr"],
                    "train/lr_d": opt_d.param_groups[0]["lr"],
                    **d_stats,
                    **get_system_stats(),
                },
                step=global_step,
            )

        epoch_g_loss += g_loss.item()
        epoch_d_loss += d_loss.item()

    # ---------- Epoch 级汇总 ----------
    n_batches = len(train_loader)
    epoch_time = time.time() - t0
    swanlab.log(
        {
            "epoch/G_loss": epoch_g_loss / n_batches,
            "epoch/D_loss": epoch_d_loss / n_batches,
            "epoch/time_sec": epoch_time,
            "epoch/samples_per_sec": (n_batches * train_loader.batch_size) / epoch_time,
        },
        step=epoch,
    )

    # ---------- 固定噪声预览图 ----------
    if epoch % 5 == 0:
        grid = make_preview_grid(G, fixed_z, fixed_labels)
        swanlab.log(
            {"preview/fixed_noise": swanlab.Image(grid, caption=f"epoch {epoch}")},
            step=epoch,
        )
        save_image(grid, f"preview_epoch_{epoch}.png")

    # ---------- FID / IS 评估 ----------
    if epoch % 20 == 0 and epoch > 0:
        G.eval()
        generate_and_save(
            G, gen_img_dir, num_images=2000, batch_size=64,
            z_dim=z_dim, num_classes=num_classes, device=device,
        )
        gen_dataset = FlatImageDataset(gen_img_dir, transform=eval_transform)
        gen_loader = torch.utils.data.DataLoader(
            gen_dataset, batch_size=64, shuffle=False, num_workers=2
        )
        fid = compute_fid(real_loader, gen_loader, device)
        is_mean, is_std = compute_is(gen_loader, device)
        swanlab.log(
            {
                "eval/fid": fid,
                "eval/is_mean": is_mean,
                "eval/is_std": is_std,
            },
            step=epoch,
        )
        # 评估后释放内存
        del gen_loader, gen_dataset
        torch.cuda.empty_cache()
        G.train()