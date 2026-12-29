import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

img1 = np.array(Image.open("preMac_64x64_epoch_129.png").convert("RGB"), dtype=np.float32)
img2 = np.array(Image.open("preMac_64x64_epoch_124.png").convert("RGB"), dtype=np.float32)

diff = np.abs(img2 - img1)
# 放大差异，避免太暗看不清
diff_vis = np.clip(diff * 5, 0, 255).astype(np.uint8)

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1); plt.imshow(img1.astype(np.uint8)); plt.title("epoch 24"); plt.axis("off")
plt.subplot(1, 3, 2); plt.imshow(img2.astype(np.uint8)); plt.title("epoch 29"); plt.axis("off")
plt.subplot(1, 3, 3); plt.imshow(diff_vis); plt.title("abs diff x5"); plt.axis("off")
plt.tight_layout()
plt.savefig("diff_mac_124_129.png", dpi=300)
plt.close()

print("mean diff:", diff.mean(), "max diff:", diff.max())

diff_gray = diff.mean(axis=2)
plt.imshow(diff_gray, cmap="hot")
plt.colorbar()
plt.title("diff heatmap")
plt.savefig("diff_mac_124_129_heatmap.png", dpi=300)
plt.show()
plt.close()