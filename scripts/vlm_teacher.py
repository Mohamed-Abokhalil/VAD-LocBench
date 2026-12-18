"""VLM teacher: probability-weighted Yes/No readout (Song & Lee, arXiv 2608.21244) over short windows of
TRAINING videos (train / val splits only — never test) of UCF-Crime, XD-Violence or ShanghaiTech.
Resumable cache per video. The decoded-answer readout (1 if the Yes logit beats the No logit) is stored from the
same forward pass in a sibling cache '<cache>_dec' (readout ablation).

score(window) = P("Yes") / (P("Yes") + P("No")) for the first answer token.
Windows: W snippets (16 frames each), stride W//2, F frames sampled uniformly; snippet score = mean of
covering windows.

python scripts/vlm_teacher.py --split val [--only-anom] [--model Qwen3-VL-4B-Instruct]
"""
import os
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.utils import read_split  # noqa: E402

VIDEO_ROOT = Path(os.path.join(os.environ.get("VAD_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "external")), r"datasets/UCF-Crime/Videos"))
PROMPT = ("These are consecutive frames from a surveillance video. Is a crime, an accident, violence, or another "
          "abnormal event happening in these frames? Answer with Yes or No.")


CLASS_TEXT = {"Abuse": "abuse (someone hitting or mistreating a person or animal)", "Arrest": "an arrest (police restraining someone)",
              "Arson": "arson (someone setting a fire) or a fire", "Assault": "an assault (someone attacking a person)",
              "Burglary": "a burglary (someone breaking in or stealing inside a building)", "Explosion": "an explosion",
              "Fighting": "a fight between people", "RoadAccidents": "a road accident (a vehicle crash or collision)",
              "Robbery": "a robbery (someone threatening a person to take property)", "Shooting": "a shooting (someone firing a gun)",
              "Shoplifting": "shoplifting (someone hiding goods to steal them)", "Stealing": "stealing (someone taking property that is not theirs)",
              "Vandalism": "vandalism (someone damaging property)"}


XD_TEXT = {"B1": "fighting", "B2": "shooting", "B4": "a riot", "B5": "abuse (someone hitting or mistreating a person)",
           "B6": "a car accident", "G": "an explosion"}
SH_PROMPT = ("These are consecutive frames from a campus surveillance camera. Is an abnormal event happening in these frames, "
             "such as fighting, chasing, robbery, someone falling or throwing an object, or a bicycle, skateboard or vehicle "
             "on the pedestrian walkway? Answer with Yes or No.")
XD_ROOT = ROOT / "data/raw/xd_videos"
SH_ROOT = ROOT / "data/raw/sh_videos/shanghaitech"


def class_question(ds, cls):
    if ds == "ucf" and cls in CLASS_TEXT:
        return f"These are consecutive frames from a surveillance video. Is {CLASS_TEXT[cls]} happening in these frames? Answer with Yes or No."
    if ds == "xd":
        codes = [c for c in cls.split("-") if c in XD_TEXT]
        if codes:
            ev = " or ".join(XD_TEXT[c] for c in codes)
            return f"These are consecutive frames from a video. Is {ev} happening in these frames? Answer with Yes or No."
    return None


def read_frames_dir(d, idxs):
    files = sorted(Path(d).glob("*.jpg"))
    out = {}
    for i in set(int(i) for i in idxs):
        if i < len(files):
            out[i] = cv2.cvtColor(cv2.imread(str(files[i])), cv2.COLOR_BGR2RGB)
    return out


def read_frames(path, idxs):
    """Sequential decode; returns {idx: RGB array} for requested frame indices."""
    want = set(int(i) for i in idxs)
    cap = cv2.VideoCapture(str(path))
    out, i = {}, 0
    last = max(want) if want else -1
    while i <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ucf", choices=["ucf", "xd", "sh"])
    ap.add_argument("--split", required=True, choices=["train", "val", "train_sub", "test"])
    ap.add_argument("--only-anom", action="store_true")
    ap.add_argument("--model", default="Qwen3-VL-4B-Instruct")
    ap.add_argument("--W", type=int, default=8)
    ap.add_argument("--F", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--class-prompt", action="store_true", help="use the video's weak class label in the question")
    ap.add_argument("--max-side", type=int, default=320, help="resize frames so the long side is <= this (UCF-Crime is "
                    "320x240 natively, so UCF is unaffected; XD/SH frames are brought to the same scale)")
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    mp = ROOT / "data/raw/hf_models" / a.model
    proc = AutoProcessor.from_pretrained(mp)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(mp, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")]
    if a.split == "test" and a.class_prompt:
        raise SystemExit("test-time VLM baseline must not use the (test) class label")
    cache = ROOT / "data/vlm_cache" / a.model / ((f"{a.ds}_" if a.ds != "ucf" else "") + ("test_" if a.split == "test" else "")
                                                 + f"W{a.W}_F{a.F}" + ("_cls" if a.class_prompt else ""))
    cache.mkdir(parents=True, exist_ok=True)
    cdec = cache.parent / (cache.name + "_dec"); cdec.mkdir(exist_ok=True)
    if a.ds == "ucf":
        index = {p.stem: p for p in VIDEO_ROOT.rglob("*.mp4")}
    elif a.ds == "xd":
        index = {p.stem: p for p in XD_ROOT.rglob("*.mp4")}
    else:
        index = {p.name: p for p in (SH_ROOT / "testing/frames").iterdir()}
        index.update({p.stem: p for p in (SH_ROOT / "training/videos").glob("*.avi")})
    rows = read_split(a.ds, a.split)
    if a.only_anom:
        rows = [r for r in rows if int(r["label"]) == 1]
    if a.max_videos:
        rows = rows[:a.max_videos]
    t0 = time.time(); done = 0
    for r in rows:
        out_f = cache / f"{r['video']}.npy"
        if out_f.exists() and (cdec / out_f.name).exists():
            continue
        T = int(r["n_snip"])
        W = min(a.W, T); stride = max(1, W // 2)
        stride = max(stride, -(-T // 1000))   # cap ~1000 windows for very long videos (max UCF train video: 61k snippets)
        starts = list(range(0, max(1, T - W + 1), stride))
        if starts[-1] + W < T:
            starts.append(T - W)
        frame_idx = {s: np.linspace(s * 16, (s + W) * 16 - 1, a.F).round().astype(int) for s in starts}
        if r["video"] not in index:
            print(json.dumps(dict(video=r["video"], missing=True)), flush=True); continue
        src = index[r["video"]]
        allidx = np.concatenate(list(frame_idx.values()))
        frames = read_frames_dir(src, allidx) if src.is_dir() else read_frames(src, allidx)
        win_scores, win_dec = [], []
        for b in range(0, len(starts), a.batch):
            texts, imgs = [], []
            for s in starts[b:b + a.batch]:
                ims = [Image.fromarray(frames[i]) for i in frame_idx[s] if i in frames]
                ims = [im if max(im.size) <= a.max_side else im.resize((round(im.size[0] * a.max_side / max(im.size)),
                                                                         round(im.size[1] * a.max_side / max(im.size)))) for im in ims]
                if not ims:
                    ims = [Image.fromarray(next(iter(frames.values())))]
                q = SH_PROMPT if a.ds == "sh" else PROMPT
                if a.class_prompt:
                    q = class_question(a.ds, r["cls"]) or q
                msg = [{"role": "user", "content": [*({"type": "image"} for _ in ims), {"type": "text", "text": q}]}]
                texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
                imgs.append(ims)
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                logits = model(**inp).logits[:, -1].float()
            p = torch.softmax(logits, -1)
            py, pn = p[:, yes].sum(-1), p[:, no].sum(-1)
            win_scores += (py / (py + pn + 1e-12)).cpu().tolist()
            win_dec += (logits[:, yes].max(-1).values > logits[:, no].max(-1).values).float().cpu().tolist()
        for ws, of in ((win_scores, out_f), (win_dec, cdec / out_f.name)):
            snip = np.zeros(T); cnt = np.zeros(T)
            for s, sc in zip(starts, ws):
                snip[s:s + W] += sc; cnt[s:s + W] += 1
            np.save(of, (snip / np.maximum(cnt, 1)).astype(np.float32))
        done += 1
        print(json.dumps(dict(video=r["video"], T=T, windows=len(starts), sec=round(time.time() - t0, 1), done=done)), flush=True)
    print("VLM_TEACHER_DONE")


if __name__ == "__main__":
    main()
