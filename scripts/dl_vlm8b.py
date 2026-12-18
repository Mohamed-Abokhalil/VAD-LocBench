from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-VL-8B-Instruct", local_dir=r"data/raw/hf_models/Qwen3-VL-8B-Instruct")
print("VLM8B_DL_DONE", p)
