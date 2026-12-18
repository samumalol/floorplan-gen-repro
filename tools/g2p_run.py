"""Run Graph2Plan's Network/train.py unmodified on a modern PyTorch.

pytorch-ignite 0.2.1 (pinned by the repo) imports torch._six, which PyTorch
removed in 2.0. This launcher registers a minimal torch._six with the same
names, then executes train.py as __main__ with the given arguments.

usage (from Graph2plan/Network):
  python ../../tools/g2p_run.py --skip_train 1 --pretrain ../Interface/model/model.pth --workers 0
"""
import collections.abc, math, runpy, sys, types

import torch

six = types.ModuleType('torch._six')
six.string_classes = (str, bytes)
six.int_classes = int
six.container_abcs = collections.abc
six.inf = math.inf
six.nan = math.nan
sys.modules['torch._six'] = six
torch._six = six

import os
sys.path.insert(0, os.getcwd())  # train.py does `from model...` relative to Network/
sys.argv = ['train.py'] + sys.argv[1:]
runpy.run_path('train.py', run_name='__main__')
