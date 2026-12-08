#!/usr/bin/env python3
"""Download the public CIFAKE parquet release (pinned revision, ~48 MiB)."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

REPO='dragonintelligence/CIFAKE-image-dataset'
REVISION='6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31'
def main():
    out=Path('data/cifake_source');out.mkdir(parents=True,exist_ok=True)
    local=snapshot_download(repo_id=REPO,repo_type='dataset',revision=REVISION,
      allow_patterns=['README.md','data/train-*.parquet','data/test-*.parquet'],local_dir=str(out),token=False)
    (out/'download_manifest.json').write_text(json.dumps({'repo':REPO,'revision':REVISION,'local_dir':str(out)},indent=2))
    print(local)
if __name__=='__main__':main()
