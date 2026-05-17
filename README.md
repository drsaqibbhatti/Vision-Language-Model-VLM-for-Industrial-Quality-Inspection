# Vision-Language Model for Industrial Quality Inspection

End-to-end project for industrial visual defect inspection using:

- CV detection outputs
- CLIP-based zero-shot/few-shot defect classification
- optional CLIP fine-tuning on image-text defect pairs
- optional LLaVA Visual Question Answering
- structured JSON reasoning output
- FastAPI production service

The Hugging Face `CLIPProcessor` wraps image preprocessing and text tokenization for CLIP, while LLaVA is available through `LlavaForConditionalGeneration`/`AutoProcessor` in Transformers. The API uses FastAPI file uploads, which require `python-multipart`.

## Project structure

```text
industrial_vlm_quality_inspection/
  configs/config.yaml
  src/industrial_vlm_inspection/
    api.py
    clip_classifier.py
    config.py
    datatypes.py
    detector.py
    llava_vqa.py
    pipeline.py
    reasoning.py
    utils.py
  scripts/
    run_inference.py
    train_clip.py
    build_dataset.py
  sample_data/
  requirements.txt
  Dockerfile
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For GPU inference, install the correct PyTorch build for your CUDA version first.

## Quick inference

```bash
python scripts/run_inference.py --image sample_data/test.jpg --question "Is there a scratch near the edge?"
```

By default, `use_llava: false` to avoid loading a very large model. The pipeline still performs CV detection + CLIP zero-shot reasoning. To enable VQA, set:

```yaml
models:
  use_llava: true
```

## API service

```bash
uvicorn src.industrial_vlm_inspection.api:app --host 0.0.0.0 --port 8000
```

Test:

```bash
curl -X POST "http://localhost:8000/inspect" ^
  -F "file=@sample_data/test.jpg" ^
  -F "question=Is there a scratch near the edge?"
```

## CLIP fine-tuning dataset

Create a JSONL file:

```jsonl
{"image":"D:/data/ok/img1.jpg","text":"normal clean surface","label":"normal"}
{"image":"D:/data/ng/img2.jpg","text":"thin scratch close to the left edge","label":"scratch"}
```

Train:

```bash
python scripts/train_clip.py --train-jsonl data/train.jsonl --out-dir checkpoints/clip_defect --epochs 5 --batch-size 8
```

Then update config:

```yaml
models:
  clip_checkpoint: checkpoints/clip_defect
```

## Output format

The pipeline returns structured results:

```json
{
  "image_name": "test.jpg",
  "question": "Is there a scratch near the edge?",
  "final_answer": "Yes. The image likely contains a scratch near the edge.",
  "defect_summary": {...},
  "detections": [...],
  "clip_predictions": [...],
  "vqa_answer": null,
  "recommendation": "FAIL: send to review station."
}
```

## Notes for production

1. Replace the OpenCV detector with your trained detector/segmenter outputs.
2. Use TensorRT/ONNX for CV models if real-time speed is required.
3. Keep LLaVA optional for production because it is heavier than CLIP.
4. For factory deployment, save every input image, model version, output JSON, and operator decision for traceability.
