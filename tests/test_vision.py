"""Compare the C vision encoder with the official Hugging Face implementation.

usage: python test_vision.py VKLLM_EXE MODEL.vklm HF_MODEL_DIR [IMAGE]

Checks two things:
  1. the vision transformer alone, on exactly the same preprocessed patches;
  2. the whole path from an image file (decoding, resizing, patching) to the tokens.
Without IMAGE a test picture is drawn."""
import json, os, subprocess, sys, tempfile
import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open
from transformers import AutoImageProcessor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

exe, model, hf_dir = sys.argv[1:4]
MAX_PIXELS = 1024 * 1024
tmp = tempfile.mkdtemp()
if len(sys.argv) > 4:
    img_path = sys.argv[4]
else:
    img = Image.new("RGB", (900, 600), (30, 90, 200))
    d = ImageDraw.Draw(img)
    d.ellipse((100, 100, 400, 400), fill=(220, 30, 30))
    d.rectangle((500, 150, 800, 450), fill=(250, 220, 40))
    for i in range(0, 900, 30):
        d.line((i, 550, i + 15, 600), fill=(255, 255, 255), width=3)
    img_path = os.path.join(tmp, "test.png")
    img.save(img_path)

cfg = json.load(open(os.path.join(hf_dir, "config.json")))
vcfg = Qwen3_5VisionConfig(**cfg["vision_config"])
vis = Qwen3_5VisionModel(vcfg).float().eval()
state = {}
for f in os.listdir(hf_dir):
    if f.endswith(".safetensors"):
        with safe_open(os.path.join(hf_dir, f), "pt") as sf:
            for k in sf.keys():
                if k.startswith("model.visual."):
                    state[k[len("model.visual."):]] = sf.get_tensor(k).float()
missing = vis.load_state_dict(state, strict=False)
assert not missing.missing_keys, missing.missing_keys

proc = AutoImageProcessor.from_pretrained(hf_dir)
inp = proc(images=[Image.open(img_path).convert("RGB")], size={"shortest_edge": 65536, "longest_edge": MAX_PIXELS},
           return_tensors="pt")
pv, grid = inp["pixel_values"].float(), inp["image_grid_thw"]
with torch.no_grad():
    ref = vis(pv, grid_thw=grid).pooler_output.numpy()
gh, gw = int(grid[0, 1]), int(grid[0, 2])
print("grid", gh, "x", gw, "->", ref.shape[0], "tokens")


def run(args):
    out = os.path.join(tmp, "emb.bin")
    r = subprocess.run([exe, "-m", model, "--vision-test", *args, out], capture_output=True, text=True)
    if r.returncode:
        sys.exit("vkllm failed: " + r.stderr)
    return np.fromfile(out, dtype=np.float32).reshape(-1, ref.shape[1])


def report(name, got):
    if got.shape != ref.shape:
        print(name, "SHAPE MISMATCH", got.shape, ref.shape); return False
    err = np.abs(got - ref).max()
    cos = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1))
    print("%-28s max|err| %.3e (std %.3f)  cosine min %.5f mean %.5f" % (name, err, ref.std(), cos.min(), cos.mean()))
    return cos.min() > 0.99


pfile = os.path.join(tmp, "patches.bin")
pv.numpy().astype(np.float32).tofile(pfile)
ok = report("same patches:", run([pfile, str(gh), str(gw)]))
ok = report("from the image file:", run([img_path, "0", "0"])) and ok
print("OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
