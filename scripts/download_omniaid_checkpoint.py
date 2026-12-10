#!/usr/bin/env python3
"""Download the pinned public OmniAID v2 CLIP checkpoint and verify its SHA-256."""
import argparse,hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO='Yunncheng/OmniAID'
REVISION='279cae7398ac6636f46fc4668f755f11210b36bf'
FILENAME='ckpt/checkpoint_omniaid_v2.pth'
SHA256='919338928cab88cef1e6e4b85777749c74bdff6a1796fcd7e43a91422327f906'

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='outputs/pretrained/omniaid_v2');a=p.parse_args()
    path=Path(hf_hub_download(repo_id=REPO,filename=FILENAME,revision=REVISION,token=False,local_dir=a.out))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=SHA256:raise SystemExit(f'Checkpoint hash mismatch: got {digest}, expected {SHA256}')
    print(f'checkpoint={path}\nsha256={digest}')
if __name__=='__main__':main()
