"""Efficiency per detector head — parameters (total / trainable), FLOPs and GPU latency for ONE minute of
video (113 snippets at 30 fps = 1800 frames / 16), measured with the repo's own inference path on an RTX 4090
(fp32, batch = 1 video, mean of 50 runs after 10 warm-ups). Feature-extractor cost (CLIP ViT-B/16 image encoder) is
measured the same way; the VLM-teacher cost is read from its logs (one-time, training only).
Run on an otherwise idle GPU:  python scripts/efficiency.py            (driver; one subprocess per model)
Writes results/efficiency/heads.json
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T1MIN = 113
MODELS = ["lfmil", "lfmil_tta", "lfmil_av", "vadclip", "vadclip_av", "dsanet", "setas", "hlnet", "macil", "hypervd", "clip_image"]


def measure(fn, warm=10, reps=50):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad():
        try:
            with FlopCounterMode(display=False) as fc:
                fn()
            flops = fc.get_total_flops()
        except Exception:   # e.g. DSANet: the counter's autograd hooks fail on its modules; latency is still measured
            flops = None
        for _ in range(warm):
            fn()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    return flops, (time.time() - t0) / reps * 1000


def params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


def run_one(name):
    import torch
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
    dev = "cuda"
    if name.startswith("lfmil"):
        from vadlf.models.lf import LFNet
        ind = 640 if name == "lfmil_av" else 512
        m = LFNet(ind, 256, 2, 4, 8, 0.1, "mil", "center").to(dev).eval()
        x = torch.randn(T1MIN, ind, device=dev)
        crops = 10 if name in ("lfmil_tta", "lfmil_av") else 1
        fn = lambda: [m.infer_video(x) for _ in range(crops)]  # noqa: E731
        tot, tr = params(m)
    elif name in ("vadclip", "vadclip_av", "dsanet", "setas"):
        src = ROOT / ("third_party/SETAS_VAD/src" if name == "setas" else "third_party/" + ("DSANet" if name == "dsanet" else "VadCLIP") + "/src")
        sys.path.insert(0, str(src)); os.chdir(src.parent if name == "setas" else src)
        import importlib
        opt = importlib.import_module("ucf_option_setasvad" if name == "setas" else "ucf_option")
        args = opt.parser.parse_args([])
        tools = importlib.import_module("utils.tools")
        lm = {'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault',
              'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents',
              'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing',
              'Vandalism': 'vandalism'}
        prompt = tools.get_prompt_text(lm)
        if name == "setas":
            from model_setasvad import SETASVAD
            m = SETASVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                         args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, args, dev).to(dev)
            m.build_rich_prototypes({k: v for k, v in lm.items()})
        elif name == "dsanet":
            mm = importlib.import_module("model")
            m = mm.DSANet(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                          args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, args, dev).to(dev)
        else:
            mm = importlib.import_module("model")
            m = mm.CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                           args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, dev).to(dev)
        m.eval()
        x = torch.randn(1, args.visual_length, 512, device=dev)
        lens = torch.tensor([T1MIN]); mask = tools.get_batch_mask(lens, args.visual_length).to(dev)
        extra = 0
        if name == "vadclip_av":
            proj = torch.nn.Sequential(torch.nn.LayerNorm(128), torch.nn.Linear(128, 512)).to(dev)
            a = torch.randn(1, args.visual_length, 128, device=dev)
            extra = sum(p.numel() for p in proj.parameters())
            fn = lambda: m(x + proj(a), mask, prompt, lens)  # noqa: E731
        elif name == "setas":
            fn = lambda: m(x, None, prompt, lens.int(), category_indices=None, use_refiner=False)  # noqa: E731
        elif name == "dsanet":
            fn = lambda: m(x, mask, prompt, lens, args.DNP_use)  # noqa: E731
        else:
            fn = lambda: m(x, mask, prompt, lens)  # noqa: E731
        tot, tr = params(m); tot += extra; tr += extra
        clip_p = sum(p.numel() for n, p in m.named_parameters() if n.startswith("clipmodel."))
        tr = tot - clip_p if tr == tot else tr   # frozen CLIP text encoder is not trained
    elif name in ("hlnet", "macil", "hypervd"):
        repo = {"hlnet": "XDVioDet", "macil": "MACIL_SD", "hypervd": "HyperVD"}[name]
        src = ROOT / "third_party" / repo
        sys.path.insert(0, str(src)); os.chdir(src)
        import option
        args = option.parser.parse_args([])
        if name == "macil":
            from avce_network import AVCE_Model as M
        else:
            from model import Model as M
        if name == "hypervd":
            args.device = dev
        m = M(args).to(dev).eval()
        xv = torch.randn(5, T1MIN, 1024, device=dev); xa = torch.randn(5, T1MIN, 128, device=dev)
        if name == "macil":
            fn = lambda: m(xa, xv, seq_len=None)  # noqa: E731
        elif name == "hlnet":
            fn = lambda: m(inputs=torch.cat([xv, xa], -1), seq_len=None)  # noqa: E731
        else:
            fn = lambda: m(torch.cat([xv, xa], -1), None)  # noqa: E731
        tot, tr = params(m)
    elif name == "clip_image":
        sys.path.insert(0, str(ROOT / "third_party/VadCLIP/src"))
        import clip
        m, _ = clip.load("ViT-B/16", dev)
        m = m.float().eval()
        x = torch.randn(1, 3, 224, 224, device=dev)
        fn = lambda: m.encode_image(x)  # noqa: E731
        tot = sum(p.numel() for p in m.visual.parameters()); tr = 0
    flops, ms = measure(fn)
    print(json.dumps(dict(model=name, params_total=tot, params_trainable=tr, flops_per_call=flops, ms_per_call=ms)))


def vlm_hours():
    out = {}
    for tag, files in {"ucf": ["logs/vlm_train_cls.out", "logs/vlm_val_cls.out"], "sh": ["logs/vlm_sh.out"],
                       "xd": ["logs/vlm_xd.out"]}.items():
        secs, n = 0.0, 0
        for f in files:
            p = ROOT / f
            if not p.exists():
                continue
            last = 0.0
            for line in open(p, encoding="utf-8", errors="ignore"):
                mm = re.search(r'"sec": ([0-9.]+), "done": ([0-9]+)', line)
                if mm:
                    s = float(mm.group(1))
                    if s < last:
                        secs += last
                    last = s; n += 1
            secs += last
        out[tag] = dict(gpu_hours=secs / 3600, videos=n)
    return out


def main():
    if len(sys.argv) > 1:
        run_one(sys.argv[1]); return
    res = {}
    for name in MODELS:
        r = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True, cwd=ROOT,
                           env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        res[name] = json.loads(line[-1]) if line else {"error": r.stderr[-600:]}
        print(name, res[name])
    res["vlm_teacher"] = vlm_hours()
    sys.path.insert(0, str(ROOT / "src"))
    from vadlf.utils import write_json
    write_json(ROOT / "results/efficiency/heads.json", res, gpu="RTX 4090", note="1 video-minute = 113 snippets; fp32")


if __name__ == "__main__":
    main()
