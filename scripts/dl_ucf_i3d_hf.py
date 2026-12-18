"""Download UCF-Crime ten-crop I3D features (HF mirror jinmang2/ucf_crime_tencrop_i3d_seg32, branch 'authors')."""
from huggingface_hub import hf_hub_download
out = r"data/raw/ucf_i3d_hf"
for f in ["README.md", "ground_truth.json", "test.zip", "train.zip"]:
    p = hf_hub_download("jinmang2/ucf_crime_tencrop_i3d_seg32", f, repo_type="dataset", revision="authors", local_dir=out)
    print("done", p, flush=True)
print("HF_DL_DONE")
