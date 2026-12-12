"""BiRefNet foreground matting: DIR/<item>_input.png (white-bg render) -> DIR/<item>.png RGBA cutout, cropped square with margin.
Same cutout feeds all three arms. Runs on the VM (GPU) in any env with torch+transformers+timm.
"""
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

src = Path(sys.argv[1])
m = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).cuda().eval().half()
tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
for p in sorted(src.glob("*_input.png")):
    im = Image.open(p).convert("RGB")
    with torch.no_grad():
        mask = m(tf(im)[None].cuda().half())[-1].sigmoid().float().cpu()[0, 0]
    alpha = transforms.ToPILImage()(mask).resize(im.size)
    rgba = im.copy()
    rgba.putalpha(alpha)
    bbox = alpha.point(lambda v: 255 if v > 32 else 0).getbbox()
    x0, y0, x1, y1 = bbox
    s = int(max(x1 - x0, y1 - y0) * 1.15)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    canvas.paste(rgba.crop((x0, y0, x1, y1)), ((s - (x1 - x0)) // 2, (s - (y1 - y0)) // 2))
    canvas.resize((1024, 1024), Image.LANCZOS).save(src / f"{p.name.removesuffix('_input.png')}.png")
    print("cutout", p.name, bbox)
