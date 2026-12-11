# rmbg

remove backgrounds from images. locally. no uploads. no accounts. just vibes.

<table>
  <tr>
    <td><strong>original</strong></td>
    <td><strong>background removed</strong></td>
  </tr>
  <tr>
    <td><img src="preview_original.jpg" width="400" /></td>
    <td><img src="preview_no_bg.png" width="400" /></td>
  </tr>
</table>

uses [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) by default. it runs locally on apple silicon mps, cuda, or cpu.

## setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision pillow kornia timm transformers huggingface_hub einops rich
```

## usage

```bash
./rmbg                            # → quick start
./rmbg photo.jpg                  # → photo_no_bg.png
rmbg photo.jpg output.png         # → custom path
rmbg photo.jpg -o ~/Desktop/      # → output folder
rmbg photo.jpg --open             # → open in preview
rmbg photo.jpg --overwrite        # → replace original
rmbg photos/                      # → batch mode
rmbg photo.jpg --model rmbg2      # → use BRIA RMBG 2.0
rmbg --help                       # → all flags
```

run `./rmbg` from the checkout, or add the checkout directory to your `PATH` to run `rmbg` from anywhere. the optional [BRIA RMBG 2.0](https://huggingface.co/briaai/RMBG-2.0) model requires Hugging Face access and login.

## requirements

- python 3.10+
- apple silicon mps or cuda recommended for faster inference
- ~450mb disk for default model weights (auto-cached after first run)

## how it works

1. loads BiRefNet at fp16 on gpu or fp32 on cpu
2. preprocesses image to 1024x1024
3. runs inference on mps/cuda/cpu
4. generates alpha mask
5. composites transparent png
