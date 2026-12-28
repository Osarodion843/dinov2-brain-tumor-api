<img src="assets/banner.svg" alt="DINOv2 Brain Tumour API: tumour probability from a single MRI slice" width="100%">

<p align="center">
  <a href="https://dinov2-brain-tumor-api.onrender.com/docs"><b>Try the live API</b></a> ·
  <a href="#api">API reference</a> ·
  <a href="#results">Results</a> ·
  <a href="https://github.com/Jayy268/brain-tumor-ssa-dinov2">Training code</a> ·
  <a href="#citation">Cite</a>
</p>

A small FastAPI service that classifies a brain MRI slice as `tumor` or `healthy`. It runs a DINOv2 vision transformer, quantised to a 24 MB INT8 ONNX model, on CPU with no PyTorch at inference time.

It accompanies the paper *Toward Edge-Deployable Brain Tumour Detection in Sub-Saharan Africa: A Self-Supervised Vision Transformer with Dynamic Quantisation* (IEEE NIGERCON 2026).

> [!WARNING]
> This is a research proof of concept, not a medical device. Do not use it to diagnose or rule out disease, and do not upload scans that could identify a patient.

## Try it

**In the browser:** open the [interactive docs](https://dinov2-brain-tumor-api.onrender.com/docs), expand `POST /predict`, choose **Try it out**, pick an image and choose **Execute**.

**From a terminal** (in Windows PowerShell, use `curl.exe`):

```bash
curl -F "file=@scan.jpg" https://dinov2-brain-tumor-api.onrender.com/predict
```

**From Python** (`pip install requests`):

```python
import requests

with open("scan.jpg", "rb") as f:
    response = requests.post(
        "https://dinov2-brain-tumor-api.onrender.com/predict",
        files={"file": f},
    )
print(response.json())
```

For meaningful output, use an axial, contrast-enhanced T1 (T1c) slice. The model returns a prediction for any image, including ones that are not brain scans.

## API

| Method | Path | Purpose |
| :-- | :-- | :-- |
| `GET` | `/` | Health check |
| `POST` | `/predict` | Classify one image, sent as the multipart form field `file` |
| `GET` | `/docs` | Interactive documentation |

Example response from `/predict` (values are illustrative):

```json
{
  "filename": "scan.jpg",
  "tumor_probability": "97.41%",
  "prediction": "tumor"
}
```

`tumor_probability` is a string with a percent sign. A missing `file` field returns `422`; a file that cannot be read as an image returns `500`.

## How it works

<img src="assets/pipeline.svg" alt="Pipeline: MRI slice, preprocessing, frozen DINOv2 ViT-S/14 backbone, classifier head, prediction" width="100%">

The backbone stays frozen, so only the classifier head (about 49,000 parameters) was trained. No skull-stripping is needed.

## Results

All figures come from the paper. Sensitivity was measured on 190 held-out tumour slices from 38 BraTS-Africa patients, and specificity on 25 healthy slices from 5 subjects in the Nigerian Brain Dataset.

### The model served here

This API serves the **INT8** model from seed 2026. Quantisation makes it smaller and faster, but it misses more tumours than the full-precision version. Both were benchmarked on a Raspberry Pi 3B:

| | FP32 | INT8 (served here) |
| :-- | --: | --: |
| Sensitivity | 98.95% | **91.58%** |
| Specificity | 96.00% | **100.00%** |
| Model size | 88.60 MB | **24.22 MB** |
| Median latency | 2049.2 ms | **1504.6 ms** |
| Peak memory | 219.43 MB | **124.94 MB** |

### Across four training seeds

These are full-precision results, before quantisation:

| Seed | Validation accuracy | Sensitivity | Specificity |
| :-- | --: | --: | --: |
| 12 | 98.39% | 100.00% | 92.00% |
| 23 | 98.21% | 97.89% | 96.00% |
| 42 | 98.39% | 100.00% | 96.00% |
| 2026 | 98.04% | 97.37% | 96.00% |
| **Mean ± SD** | **98.26 ± 0.17%** | **98.82 ± 1.38%** | **95.00 ± 2.00%** |

Seed 2026 has a sensitivity of 97.37% here and 98.95% above because this table was evaluated in PyTorch and the one above in ONNX Runtime.

### Limitations

- The external test sets are small, and each class comes from a single source. One healthy slice changing class moves specificity by four points.
- Tumour slices were chosen for their large visible tumour area, so sensitivity on full volumes or unfiltered slices is unknown.
- Robustness to different scanners and to motion artefacts is untested.

## Run it locally

```bash
git clone https://github.com/Osarodion843/dinov2-brain-tumor-api.git
cd dinov2-brain-tumor-api
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then send it a scan:

```bash
curl -F "file=@scan.jpg" http://localhost:8000/predict
```

Use `curl` or Python for local requests: **Try it out** on the local `/docs` page sends them to the hosted API. Set the `PORT` environment variable to change the port.

<details>
<summary><b>Rebuild the ONNX model</b></summary>

<br>

`export_onnx.py` converts a full-precision PyTorch checkpoint to the INT8 ONNX file. The checkpoint, `full_model_fp32.pth`, is not included in this repository; place it beside the script first.

```bash
pip install torch onnx onnxruntime
python export_onnx.py
```

This overwrites `dinov2_mri_int8.onnx`.

</details>

## Repository contents

| File | Description |
| :-- | :-- |
| [`app.py`](app.py) | FastAPI service: preprocessing, inference and endpoints |
| `dinov2_mri_int8.onnx` | Quantised model loaded by the service |
| [`export_onnx.py`](export_onnx.py) | PyTorch to INT8 ONNX conversion |
| [`requirements.txt`](requirements.txt) | Runtime dependencies |

Slice extraction, training and evaluation code is in [Jayy268/brain-tumor-ssa-dinov2](https://github.com/Jayy268/brain-tumor-ssa-dinov2).

## Citation

```bibtex
@inproceedings{umeadi2026edge,
  title     = {Toward Edge-Deployable Brain Tumour Detection in Sub-Saharan Africa:
               A Self-Supervised Vision Transformer with Dynamic Quantisation},
  author    = {Umeadi, Jideofor J. and John, Fulfilment and Agidigbi, Osarodion S.},
  booktitle = {IEEE NIGERCON},
  year      = {2026}
}
```

## Acknowledgements

Built at the Department of Electrical and Electronics Engineering, University of Lagos, using [DINOv2](https://github.com/facebookresearch/dinov2), the [BraTS-Africa dataset](https://doi.org/10.1148/ryai.240528), the [Nigerian Brain Dataset](https://doi.org/10.25663/brainlife.pub.61) and the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

## Licence

The code in this repository is released under the [MIT Licence](LICENSE). The model file includes weights derived from Meta's DINOv2, which is licensed under [Apache 2.0](https://github.com/facebookresearch/dinov2/blob/main/LICENSE). The datasets have their own terms.
