
import torch                                    # 导入 PyTorch 主库，提供张量、自动求导等基础功能
import torch.nn as nn                           # 导入神经网络模块，包含 Conv2d、Linear、GroupNorm 等层
import torch.nn.functional as F                 # 导入函数式接口，提供 silu、mse_loss 等无状态操作
import matplotlib.pyplot as plt                 # 导入绘图库，用于把生成的图像显示并保存
from torch.utils.data import DataLoader         # 导入数据加载器，负责按 batch 迭代数据集
from torchvision import datasets, transforms    # 导入 torchvision 的数据集和图像变换工具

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

# ---------------------- 2. 残差块 ----------------------
class ResBlock(nn.Module):                      # 定义带时间条件和文本条件的残差块
    def __init__(self, in_ch, out_ch, time_dim, text_dim):  # 构造函数，输入/输出通道数、时间/文本嵌入维度
        super().__init__()                      # 调用父类初始化
        self.time_mlp = nn.Sequential(          # 定义时间条件投影网络
            nn.SiLU(),                          # 先做 SiLU 激活，增加非线性
            nn.Linear(time_dim, out_ch)         # 把 time_dim 维映射到 out_ch 维，便于加到特征图上
        )
        self.text_mlp = nn.Sequential(          # 定义文本条件投影网络
            nn.SiLU(),                          # 先做 SiLU 激活
            nn.Linear(text_dim, out_ch)         # 把 text_dim 维映射到 out_ch 维
        )
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)  # 第一个 3x3 卷积，保持空间尺寸不变
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1) # 第二个 3x3 卷积，通道数保持 out_ch
        self.norm1 = nn.GroupNorm(8, out_ch)    # 第一个组归一化，8 组，稳定训练
        self.norm2 = nn.GroupNorm(8, out_ch)    # 第二个组归一化
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()  # 通道不同时用 1x1 卷积对齐，否则恒等映射

    def forward(self, x, t_emb, text_emb):      # 前向传播，x 是特征图，t_emb 和 text_emb 是条件向量
        h = self.conv1(x)                       # 第一次卷积提取特征
        h = self.norm1(h)                       # 组归一化
        h = F.silu(h)                           # SiLU 激活
        h = h + self.time_mlp(t_emb)[:, :, None, None] + self.text_mlp(text_emb)[:, :, None, None]  # 把时间/文本条件广播到空间维度并加到特征上
        h = self.conv2(h)                       # 第二次卷积
        h = self.norm2(h)                       # 第二次组归一化
        h = F.silu(h)                           # 第二次 SiLU 激活
        return h + self.shortcut(x)             # 残差连接：主分支输出加捷径分支输出

# ---------------------- 3. 条件 UNet ----------------------
class TinyUNet(nn.Module):                      # 定义小型条件 UNet，用于预测噪声
    def __init__(self, img_ch=1, base_ch=32, time_dim=128, text_dim=128):  # 构造函数，图像通道、基础通道、时间/文本维度
        super().__init__()                      # 调用父类初始化
        self.time_emb = SinusoidalTimeEmbedding(time_dim)  # 实例化正弦时间嵌入模块
        self.text_proj = nn.Linear(text_dim, text_dim)     # 文本嵌入的线性投影，保持维度
        self.in_conv = nn.Conv2d(img_ch, base_ch, 3, padding=1)  # 输入卷积，把图像通道映射到基础通道

        self.down1 = ResBlock(base_ch, base_ch * 2, time_dim, text_dim)      # 第一层下采样残差块，通道翻倍
        self.down2 = ResBlock(base_ch * 2, base_ch * 4, time_dim, text_dim)  # 第二层下采样残差块，通道再翻倍
        self.downsample = nn.MaxPool2d(2)       # 2x2 最大池化，空间尺寸减半

        self.mid = ResBlock(base_ch * 4, base_ch * 4, time_dim, text_dim)    # 瓶颈层残差块，通道数不变

        self.up2 = ResBlock(base_ch * 4, base_ch * 2, time_dim, text_dim)    # 第一层上采样后的残差块，通道减半
        self.up1 = ResBlock(base_ch * 2, base_ch, time_dim, text_dim)        # 第二层上采样后的残差块，通道再减半
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)  # 双线性上采样，空间尺寸翻倍

        self.out_conv = nn.Conv2d(base_ch, img_ch, 3, padding=1)             # 输出卷积，把通道映射回图像通道

    def forward(self, x, t, text_emb):          # 前向传播，x 是加噪图像，t 是时间步，text_emb 是文本条件
        t_emb = self.time_emb(t)                # 把时间步编码为向量
        txt_emb = self.text_proj(text_emb)      # 对文本嵌入做线性投影
        x = self.in_conv(x)                     # 输入卷积，得到基础特征图
        x1 = self.down1(x, t_emb, txt_emb)      # 第一层下采样残差块，保存跳跃连接特征 x1
        x = self.downsample(x1)                 # 池化，空间尺寸减半
        x2 = self.down2(x, t_emb, txt_emb)      # 第二层下采样残差块，保存跳跃连接特征 x2
        x = self.downsample(x2)                 # 再次池化，空间尺寸再减半
        x = self.mid(x, t_emb, txt_emb)         # 瓶颈层处理
        x = self.upsample(x)                    # 上采样，空间尺寸翻倍
        x = self.up2(x + x2, t_emb, txt_emb)    # 与 x2 相加做跳跃连接，再过残差块
        x = self.upsample(x)                    # 再次上采样，回到原始空间尺寸
        x = self.up1(x + x1, t_emb, txt_emb)    # 与 x1 相加做跳跃连接，再过残差块
        return self.out_conv(x)                 # 输出卷积，得到与输入同形状的噪声预测

# ---------------------- 4. 扩散调度 ----------------------
class SimpleDiffusion:                          # 定义扩散调度类，管理加噪和采样
    def __init__(self, T=200, beta_start=1e-4, beta_end=0.02, device="cpu"):  # 构造函数，T 是总时间步
        self.T = T                              # 保存总时间步数
        self.device = device                    # 保存设备，供调度张量放置
        self.beta = torch.linspace(beta_start, beta_end, T, device=device)  # 线性生成 beta 序列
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

# ---------------------- 6. 训练 + 采样 ----------------------
def main():                                     # 主函数，组织训练和采样流程
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 有 GPU 用 GPU，否则用 CPU
    img_size = 28                               # MNIST 图像尺寸为 28x28
    img_ch = 1                                  # MNIST 是单通道灰度图
    text_dim = 128                              # 文本嵌入维度
    T = 200                                     # 扩散总时间步数
    batch_size = 128                            # 每个 batch 的样本数
    epochs = 5                                  # 训练轮数

    transform = transforms.Compose([            # 定义图像预处理流水线
        transforms.ToTensor(),                  # 把 PIL 图像转为 [0,1] 范围的张量
        transforms.Normalize([0.5], [0.5]),     # 归一化到 [-1,1]，匹配扩散模型假设
    ])
    dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)  # 下载并加载 Fashion-MNIST 训练集
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)  # 构造数据加载器，打乱顺序，2 个 worker

    model = TinyUNet(img_ch=img_ch, base_ch=32, time_dim=128, text_dim=text_dim).to(device)  # 实例化条件 UNet 并放到设备
    text_encoder = ToyTextEncoder(num_classes=10, embed_dim=text_dim).to(device)  # 实例化文本编码器并放到设备
    diffusion = SimpleDiffusion(T=T, device=device)  # 实例化扩散调度器

    params = list(model.parameters()) + list(text_encoder.parameters())  # 收集模型和文本编码器的全部可训练参数
    optimizer = torch.optim.Adam(params, lr=2e-3)  # 用 Adam 优化器，学习率 2e-3

    model.train()                               # 把 UNet 设为训练模式
    text_encoder.train()                        # 把文本编码器设为训练模式
    for epoch in range(epochs):                 # 遍历每个训练轮次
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
            total_loss += loss.item() * x.size(0)  # 累加本 batch 的 loss 乘以样本数，便于求平均
        avg_loss = total_loss / len(dataset)    # 计算本轮平均 loss
        print(f"Epoch {epoch+1}/{epochs}  loss={avg_loss:.4f}")  # 打印本轮平均 loss

    torch.save({                                # 保存训练好的模型
        "model": model.state_dict(),            # 保存 UNet 的权重
        "text_encoder": text_encoder.state_dict(),  # 保存文本编码器的权重
    }, "txt2mnist_model.pth")                   # 保存到指定文件
    print("模型已保存为 txt2mnist_model.pth")   # 打印保存提示

    word_to_class = {                           # 定义英文数字词到类别 ID 的映射
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,  # 0 到 4 的映射
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,  # 5 到 9 的映射
    }
    prompt = "seven"                            # 测试提示词，想生成数字 7
    cls_id = word_to_class[prompt]              # 把提示词映射为类别 ID
    token_ids = torch.tensor([cls_id], device=device, dtype=torch.long)  # 构造类别 token 张量

    model.eval()                                # 把 UNet 设为评估模式，关闭 dropout 等训练行为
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
    plt.show()                                  # 弹出窗口显示图像

if __name__ == "__main__":                      # 如果脚本被直接运行
    main()                                      # 调用主函数
