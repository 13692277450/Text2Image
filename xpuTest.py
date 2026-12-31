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

# import torch
# import time
 
# size = 2000
# a_cpu = torch.randn(size, size)
# b_cpu = torch.randn(size, size)
# start = time.time()
# torch.matmul(a_cpu, b_cpu)
# print("CPU:", time.time() - start)
 
# a_xpu = a_cpu.to("xpu")
# b_xpu = b_cpu.to("xpu")
# torch.xpu.synchronize()
# start = time.time()
# torch.matmul(a_xpu, b_xpu)
# torch.xpu.synchronize()
# print("XPU:", time.time() - start)

# import torch
# print(torch.xpu.device_count())
# print(torch.xpu.get_device_name(0))

# import torch

# device = torch.device("xpu")
# t = torch.randint(0, 1000, (64,), device=device, dtype=torch.long)

# # 原来的写法
# try:
#     t_f = t.to(dtype=torch.float32)
#     print("direct cast ok")
# except Exception as e:
#     print("direct cast failed:", repr(e))

# # 修复写法
# try:
#     t_f = t.detach().cpu().float().to(device)
#     print("cpu cast ok:", t_f.device, t_f.dtype)
# except Exception as e:
#     print("cpu cast failed:", repr(e))


import torch

device = torch.device("xpu")

p = torch.randn(4, 4, device=device, requires_grad=True)
p.grad = torch.randn_like(p)

try:
    z = torch.zeros_like(p)
    print("zeros_like ok:", z.device, z.dtype)
except Exception as e:
    print("zeros_like failed:", repr(e))

try:
    z = torch.zeros(p.shape, device=p.device, dtype=p.dtype)
    print("zeros ok:", z.device, z.dtype)
except Exception as e:
    print("zeros failed:", repr(e))

try:
    z = torch.zeros_like(p.detach().cpu()).to(device)
    print("cpu zeros then xpu ok:", z.device, z.dtype)
except Exception as e:
    print("cpu zeros then xpu failed:", repr(e))

