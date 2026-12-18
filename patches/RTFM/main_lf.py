"""[LF patch] RTFM training without test-set evaluation/selection (final iterate), with:
 - list files taken from --rgb-list / --test-rgb-list (original Dataset hard-codes them),
 - in-RAM feature cache (speed only; identical data),
 - visdom Visualizer replaced by a no-op, --seed added.
Everything else (Model, RTFM_loss/train step, lr schedule, batch size, 15000 steps) is the official code.
"""
import os
import sys
import random
import argparse

import types
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.modules.setdefault("visdom", types.SimpleNamespace(Visdom=lambda *a, **k: None))  # [LF patch] visdom stub
if not hasattr(np, "int"):
    np.int = int  # [LF patch] removed alias in NumPy>=1.24 (used by utils.process_feat)
import option
from config import Config
from model import Model
import dataset as ds_mod
from train import train
from utils import process_feat

_CACHE = {}


class DatasetLF(ds_mod.Dataset):
    def __init__(self, args, is_normal=True, transform=None, test_mode=False):
        self._lf_list = args.test_rgb_list if test_mode else args.rgb_list
        self._lf_n_abn = args.n_abnormal
        super().__init__(args, is_normal, transform, test_mode)

    def _parse_list(self):
        self.list = list(open(self._lf_list))
        if self.test_mode is False:
            self.list = self.list[self._lf_n_abn:] if self.is_normal else self.list[:self._lf_n_abn]

    def __getitem__(self, index):
        label = self.get_label()
        p = self.list[index].strip("\n")
        if p not in _CACHE:
            f = np.array(np.load(p, allow_pickle=True), dtype=np.float32).transpose(1, 0, 2)
            _CACHE[p] = np.array([process_feat(x, 32) for x in f], dtype=np.float32)
        return _CACHE[p], label


class NoViz:
    def __getattr__(self, k):
        return lambda *a, **kw: None


if __name__ == "__main__":
    option.parser.add_argument("--seed", type=int, default=0)
    option.parser.add_argument("--n-abnormal", type=int, required=True)
    option.parser.add_argument("--out", required=True)
    args = option.parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    config = Config(args)
    nl = DataLoader(DatasetLF(args, test_mode=False, is_normal=True), batch_size=args.batch_size, shuffle=True,
                    num_workers=0, pin_memory=False, drop_last=True)
    al = DataLoader(DatasetLF(args, test_mode=False, is_normal=False), batch_size=args.batch_size, shuffle=True,
                    num_workers=0, pin_memory=False, drop_last=True)
    model = Model(args.feature_size, args.batch_size).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr[0], weight_decay=0.005)
    viz = NoViz()
    for step in range(1, args.max_epoch + 1):
        if step > 1 and config.lr[step - 1] != config.lr[step - 2]:
            for g in optimizer.param_groups:
                g["lr"] = config.lr[step - 1]
        if (step - 1) % len(nl) == 0:
            ni = iter(nl)
        if (step - 1) % len(al) == 0:
            ai = iter(al)
        train(ni, ai, model, args.batch_size, optimizer, viz, torch.device("cuda"))
        if step % 1000 == 0:
            print("step", step, flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)
