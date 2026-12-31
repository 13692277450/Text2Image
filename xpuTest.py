# import torch
# print(torch.xpu.get_device_name(0))
# print(torch.xpu.get_device_properties(0))

# x = torch.randn(1024, 1024, device="xpu")
# y = torch.randn(1024, 1024, device="xpu")
# z = x @ y
# torch.xpu.synchronize()
# print("matmul ok:", z.shape, z.mean().item())

# # 测试简单模型前反向
# model = torch.nn.Linear(1024, 1024).to("xpu")
# opt = torch.optim.Adam(model.parameters(), lr=1e-3)
# loss = model(x).sum()
# loss.backward()
# opt.step()
# torch.xpu.synchronize()
# print("train step ok")

import torch
import time
 
size = 2000
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)
start = time.time()
torch.matmul(a_cpu, b_cpu)
print("CPU:", time.time() - start)
 
a_xpu = a_cpu.to("xpu")
b_xpu = b_cpu.to("xpu")
torch.xpu.synchronize()
start = time.time()
torch.matmul(a_xpu, b_xpu)
torch.xpu.synchronize()
print("XPU:", time.time() - start)

import torch
print(torch.xpu.device_count())
print(torch.xpu.get_device_name(0))