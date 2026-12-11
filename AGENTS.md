# AGENTS.md

## What this is
Scripts to run the DeepSeek-VL2-Tiny vision-language model locally on an NVIDIA Jetson (FP16, `device_map="auto"`) and describe an image, plus a camera capture test.

## Layout
- `deepseek_local.py` loads the model from the hardcoded `MODEL_PATH`, imports classes from the `deepseek_vl2` package (installed separately from the DeepSeek-VL2 repo), and prints a description of the image given as the first argument.
- `test_cam.py` grabs one frame from camera 0 and saves `test.jpg`.
- `requirements.txt` torch, torchvision, transformers, accelerate, pillow, opencv-python, huggingface-hub, numpy.
- `README.md` and `INSTALLATION_GUIDE.txt` Jetson setup, model download and troubleshooting.

## Run (on a Jetson)
```bash
pip install -r requirements.txt   # on Jetson, install PyTorch from NVIDIA wheels first (see INSTALLATION_GUIDE.txt)
python test_cam.py                # saves test.jpg
python deepseek_local.py test.jpg
```
`deepseek_local.py` needs the `deepseek_vl2` package (`pip install -e .` inside a DeepSeek-VL2 clone), the model weights on disk and a CUDA GPU. Without an argument it uses `/home/jetson/DeepSeek-VL2/test.jpg`.

## Checks
There are no tests. An offline syntax check that needs no install:
```bash
python3 -m py_compile deepseek_local.py test_cam.py
```

## Conventions
- `MODEL_PATH` points at a specific Hugging Face snapshot directory on the Jetson; keep it configurable rather than adding more hardcoded paths.
- Keep the `collections.MutableMapping` compatibility patch and the FP16 cast of `pixel_values`; the README explains why.

## Do not
- Do not commit model weights, Hugging Face caches or captured images such as `test.jpg` (the repo has no `.gitignore`, so check `git status`).
- Do not commit a Hugging Face token or run `huggingface-cli login` with real credentials.
- Do not download multi-GB model weights in CI or sandboxes.
