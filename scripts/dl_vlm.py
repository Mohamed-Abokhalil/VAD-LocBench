from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_dir=r"data/raw/hf_models/Qwen3-VL-4B-Instruct")
print("VLM_DL_DONE", p)
