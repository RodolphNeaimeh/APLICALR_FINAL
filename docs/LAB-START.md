# APLICALR first U-Net pilot

The pilot dataset includes 156 training, 18 validation and 19 test pairs at 512 × 512. The masks use 0 for background and 1 for nerve. The test frames all come from Image012. Source videos stay in one split and patient overlap is unknown. Use your university-approved location and transfer method for this ultrasound dataset.

## 1. Set up the lab PC

Open the project folder in VS Code. Put the copied group-a-pilot folder under data/06_dataset/runs/ or install it from a mounted Drive folder using python scripts/install_pilot_data.py followed by the Drive folder path. Open a terminal in the project folder. Use Python 3.11 or later. These example commands are for Windows PowerShell.

    py -3 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-training.txt
    nvidia-smi

On Linux, use python3 -m venv .venv and source .venv/bin/activate. If the lab already provides a working PyTorch environment, activate it and install the two data dependencies there.

For an NVIDIA GPU, choose your operating system and a compatible CUDA build using the [official PyTorch installer](https://pytorch.org/get-started/locally/). Run the generated installation command inside this environment. Then check that PyTorch can see the GPU.

    python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU visible')"
    python scripts/train_pilot.py verify

## 2. Run the four-pair check

    python scripts/train_pilot.py train --smoke --epochs 20 --batch-size 2 --output runs/smoke

Look at runs/smoke/history.json and panels under runs/smoke/previews. The loss should fall and predictions should begin to overlap the reference masks. These four training images are a setup check. If GPU memory is insufficient, use --batch-size 1 and a fresh output directory. With a CPU-only PyTorch build, add --device cpu.

## 3. Train the pilot

    python scripts/train_pilot.py train --epochs 30 --batch-size 2 --output runs/pilot

The script shuffles whole image-mask pairs each epoch, scales the ultrasound to 0–1, preserves the mask class IDs and excludes padding from loss and metrics. It selects best.pt using mean validation Dice. The log also records IoU. The small grayscale U-Net starts from random initialization.

## 4. Evaluate the selected checkpoint

    python scripts/train_pilot.py evaluate --checkpoint runs/pilot/best.pt --output runs/test

Read runs/test/metrics.json, per_frame.csv and the prediction previews. Report the result as held-out-video performance. The source labels include provisional and tracked masks.
