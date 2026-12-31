# Text2Image
Learn Text2Image AI technology

Before run test_model, pls remove CCP first then there is not error any more. pls dont heistate contact with me if you have any question or good idea or help support.

Good experience, intel 220H cpu does't support xpu int64 -> float32 by torch yet, but try to modify training calculate device from xpu to cpu then back to xpu solved this issue, now this core GPU can training LLM with XPU now! nice! share solution with you:

step 1:
sudo apt update

sudo apt install -y intel-opencl-icd intel-level-zero-gpu level-zero

python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/xpu

python -m pip install intel-extension-for-pytorch==2.8.10+xpu --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/


step 2:

In class SinusoidalTimeEmbedding convert in CPU then move to XPU.

class SinusoidalTimeEmbedding(nn.Module):
  
    def forward(self, t):
        # 用模型参数设备作为目标设备，避免 t 本身在 CPU 时误判
        device = self.freqs.device

        # XPU 上直接 int64 -> float32 会触发 UR error，
        # 所以先在 CPU 转换，再搬到目标设备。
        t_f = t.detach().cpu().to(dtype=torch.float32)

step 3:
In class SimpleDiffusion convert in CPU then move to XPU.

class SimpleDiffusion:
   
        self.alpha_bar_cpu = self.alpha_bar.detach().cpu()

        t_cpu = t.detach().to("cpu", dtype=torch.long)
        a_bar = self.alpha_bar_cpu[t_cpu].to(x0.device)[:, None, None, None]
       
    
            alpha_bar = self.alpha_bar_cpu[t_idx].to(x.device)
                self.alpha_bar_cpu[int(seq[i + 1].item())].to(x.device)

Sure, there is a little bit performance loss but compare with pure CPU training, the training speed prompted several times faster already.

![alt text](image-1.png)


![alt text](image-2.png)