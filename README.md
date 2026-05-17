project_name: industrial-vlm-quality-inspection
runtime:
  device: auto
  dtype: auto
  seed: 42
models:
  clip_model_name: openai/clip-vit-base-patch32
  llava_model_name: llava-hf/llava-1.5-7b-hf
  use_llava: false
  use_4bit: false
  clip_checkpoint: null
inspection:
  defect_labels:
    - scratch
    - particle
    - contamination
    - pinhole
    - crack
    - stain
    - edge chip
    - normal
  confidence_threshold: 0.30
  detector_mode: opencv
  cv_output_json: null
api:
  host: 0.0.0.0
  port: 8000
