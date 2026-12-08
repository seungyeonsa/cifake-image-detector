#!/usr/bin/env python3
"""Materialize the official CIFAKE train/test files and carve validation from train."""
import csv,hashlib,json,random
from io import BytesIO
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image

SEED=20261207;SRC=Path('data/cifake_source/data');OUT=Path('data/cifake')

def records(path,official_split):
    table=pq.read_table(path)
    # Label convention in source card: 0=FAKE, 1=REAL. Normalize our target: 1=AI.
    rows=table.to_pylist();by={0:[],1:[]}
    for i,r in enumerate(rows):
        label=1 if int(r['label'])==0 else 0
        raw=r['image']['bytes'];sha=hashlib.sha256(raw).hexdigest()
        by[label].append((i,raw,sha))
    return by

def main():
    train_path=SRC/'train-00000-of-00001.parquet';test_path=SRC/'test-00000-of-00001.parquet'
    if not train_path.exists() or not test_path.exists():raise SystemExit('Run scripts/download_cifake.py first')
    rng=random.Random(SEED);train=records(train_path,'train');test=records(test_path,'test')
    # Deduplicate byte-identical images, retain official-test copies on train/test overlap,
    # and assign each remaining content hash wholly to train or validation.
    test_hashes={x[2] for label in (0,1) for x in test[label]}
    dropped_train_test_overlap=0;dropped_train_duplicate=0;train_unique={0:[],1:[]};seen=set()
    for label in (0,1):
        for row in train[label]:
            if row[2] in test_hashes:
                dropped_train_test_overlap+=1;continue
            if row[2] in seen:
                dropped_train_duplicate+=1;continue
            seen.add(row[2]);train_unique[label].append(row)
    # Deduplicate official test too; these are exact byte duplicates within the source split.
    test_unique={0:[],1:[]};seen_test=set()
    for label in (0,1):
        for row in test[label]:
            if row[2] not in seen_test:
                seen_test.add(row[2]);test_unique[label].append(row)
    val={};tr={}
    for label in (0,1):
        rng.shuffle(train_unique[label]);nval=min(5000,max(1,round(len(train_unique[label])*.1)))
        val[label]=train_unique[label][:nval];tr[label]=train_unique[label][nval:]
    rows=[];hash_splits={};counts={}
    def save(samples,split,label,source_split):
        count=0
        for source_index,raw,sha in samples:
            with Image.open(BytesIO(raw)) as im:
                im.load()
                if im.size!=(32,32):raise ValueError(f'Expected CIFAKE 32x32, got {im.size}')
            previous=hash_splits.setdefault(sha,split)
            if previous!=split:raise RuntimeError('Exact image duplicate crosses splits')
            sample_id=f'{source_split}_{source_index:06d}'
            dest=OUT/'images'/split/('ai' if label else 'real')/(sample_id+'.jpg');dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
            rows.append({'sample_id':sample_id,'source_id':sample_id,'original_image_id':sample_id,'label':label,
              'kind':'full_ai_generated' if label else 'real_photo','dataset':'CIFAKE','usage_rights':'MIT as stated by CIFAKE authors; cite CIFAR-10 and Bird & Lotfi (2024)',
              'source_class':'Stable Diffusion v1.4 synthetic' if label else 'CIFAR-10 photograph','generator':'stable-diffusion-v1-4' if label else 'not applicable',
              'generator_version':'Stable Diffusion 1.4' if label else 'not applicable','generation_date':'not reported' if label else 'not applicable',
              'image_path':str(dest),'mask_path':'','mask_kind':'not applicable','mask_confidence':'not applicable',
              'jpeg_quality':'source JPEG; original bytes preserved','postprocess':'same 32x32 RGB decode and tensor normalization; no class-dependent transforms',
              'split':split,'original_group_id':sample_id,'sha256':sha})
            count+=1
        return count
    for label in (0,1):
        counts[f'train_{label}']=save(tr[label],'train',label,'train')
        counts[f'validation_{label}']=save(val[label],'validation',label,'train')
        counts[f'test_{label}']=save(test_unique[label],'test',label,'test')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    audit={'dataset':'CIFAKE','seed':SEED,'source_label_map':{'0':'FAKE -> AI label 1','1':'REAL -> real label 0'},
      'official_test_preserved':True,'validation_method':'seeded 10% stratified by class after exact-hash grouping/deduplication',
      'train_rows_removed_for_cross_split_hash_overlap':dropped_train_test_overlap,
      'duplicate_train_rows_removed':dropped_train_duplicate,
      'official_test_exact_duplicates_removed':sum(len(test[label])-len(test_unique[label]) for label in (0,1)),
      'counts':counts,'manifest_rows':len(rows),'unique_sha256':len(hash_splits),'cross_split_duplicate_hashes':0,
      'image_dimensions':'32x32 RGB/JPEG'}
    (OUT/'data_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
