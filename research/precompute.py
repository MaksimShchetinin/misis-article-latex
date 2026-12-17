"""Populate the shared embedding cache before the experiment."""
import argparse
import json
from pathlib import Path
import torch
from models import encode_news, load_encoder, read_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("corpus", type=Path)
parser.add_argument("--models", type=Path)
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--device", default="cpu", choices=("mps", "cpu"))
args = parser.parse_args()
torch.set_num_threads(4)
cfg = read_config()
rows = [json.loads(line) for line in args.corpus.open()]
print(f"Encoding {len(rows)} documents on {args.device}", flush=True)
print(encode_news(rows, load_encoder(cfg, args.models, args.device), args.cache, cfg, args.device)[1])
