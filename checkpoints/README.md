# GmNet-S3 checkpoint

| ImageNet-1K validation | Top-1 | Top-5 |
| --- | --- | --- |
| 50,000 images, single crop | 79.228% (39,614) | 94.682% (47,341) |

These are measured results for this file. The paper reports 79.3% Top-1. The checkpoint contains regular weights from epoch index 287 (seed 42, no EMA), with 7,822,744 parameters and 535 state entries.

### Loading the weights

Run the following example from the repository root. The checkpoint uses BatchNorm in `f1`, `g` and `dwconv2`. The default factory omits two of these, so instantiate the model explicitly. No BatchNorm folding is needed.

```python
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
from gment import Block, Model

data = Path("checkpoints/gmnet_s3.npy").read_bytes()
expected = "1c3ce51d51b13380219c8b66eb274928c0fa8515bb25a7f53e02a13c344e4b3a"
if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError("Checksum mismatch. Download checkpoints/gmnet_s3.npy again.")
arrays = np.load(io.BytesIO(data), allow_pickle=True).item()
model = Model(
    embed_dim=[48, 96, 192, 384], depths=[3, 3, 8, 3],
    mlp_ratio=[4] * 4, kernel_size=7, block=Block,
    f12_bn=True, g_bn=True, dwconv2_bn=True,
    act=nn.ReLU6, downsampler_act=nn.Identity,
)
model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)
model.eval()
```

Use RGB images, bicubic resize to a shorter edge of 256, a 224 × 224 center crop (`crop_pct=0.875`), and ImageNet normalization (mean 0.485, 0.456, 0.406 and std 0.229, 0.224, 0.225 after scaling to [0, 1]). We used FP32, batch size 128, with autocast and TF32 disabled.
