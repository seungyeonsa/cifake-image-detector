#!/usr/bin/env python3
"""Pinned OmniAID v2 baseline, CIFAKE router/head adaptation, and held-out eval."""
import argparse,csv,hashlib,json,random,time,types,os
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageFile
from sklearn.metrics import accuracy_score,average_precision_score,confusion_matrix,precision_score,recall_score,roc_auc_score
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from foodproof.omniaid_v2 import OmniAID

SEED=20261207
CKPT_DEFAULT=str(Path(__file__).resolve().parents[1]/'outputs/pretrained/omniaid_v2/ckpt/checkpoint_omniaid_v2.pth')
BASE_SHA256='919338928cab88cef1e6e4b85777749c74bdff6a1796fcd7e43a91422327f906'
MEAN=[.48145466,.4578275,.40821073]; STD=[.26862954,.26130258,.27577711]

class Samples(Dataset):
    def __init__(self,rows,train=False):
        self.rows=rows
        ops=[transforms.Resize((336,336),interpolation=transforms.InterpolationMode.BILINEAR)]
        if train: ops.append(transforms.RandomHorizontalFlip())
        ops.extend([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
        self.tf=transforms.Compose(ops)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        try:
            with Image.open(r['image_path']) as im: x=self.tf(im.convert('RGB'))
        except Exception as e: raise RuntimeError(f"bad image {r['sample_id']}: {e}") from e
        return x,int(r['label']),r['sample_id']

def read_manifest(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))

def config():
    return types.SimpleNamespace(CLIP_path='openai/clip-vit-large-patch14-336',num_experts=6,
        rank_per_expert=1,moe_lambda_orth=.001,moe_lambda_sv=0.,moe_lambda_balance=.001,
        moe_lambda_gating_cls=.1,moe_router_hidden_dim=256,moe_top_k=2,dropout=.1,
        gradient_checkpointing_enable=True,is_hybrid=True,checkpoint_initialization=True)

def load_model(path,device):
    model=OmniAID(config())
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck.get('format')=='omniaid_adapter_v1':
        base_path=Path(os.environ.get('OMNIAID_BASE_CHECKPOINT',CKPT_DEFAULT))
        if not base_path.is_file():
            raise FileNotFoundError(f'OmniAID base checkpoint missing: {base_path}; run scripts/download_omniaid_checkpoint.py')
        digest=hashlib.sha256(base_path.read_bytes()).hexdigest()
        if digest!=ck.get('base_sha256') or digest!=BASE_SHA256:
            raise RuntimeError(f'OmniAID adapter base SHA-256 mismatch: {digest}')
        base=torch.load(base_path,map_location='cpu',weights_only=False)
        base_state=base.get('model',base.get('state_dict',base))
        base_state={k.removeprefix('module.'):v for k,v in base_state.items()}
        incompatible=model.load_state_dict(base_state,strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f'Official base checkpoint mismatch: missing={incompatible.missing_keys[:8]}, unexpected={incompatible.unexpected_keys[:8]}')
        adapter_result=model.load_state_dict(ck['state_dict'],strict=False)
        if adapter_result.unexpected_keys or len(ck['state_dict'])!=6:
            raise RuntimeError(f'Invalid OmniAID adapter tensors: unexpected={adapter_result.unexpected_keys[:8]}, loaded={len(ck["state_dict"])}')
        info={'checkpoint_epoch':ck.get('epoch'),'checkpoint_keys':len(ck['state_dict']),
              'loaded_keys':len(ck['state_dict']),'adapter':True,'base_checkpoint':str(base_path),'base_sha256':digest}
        return model.to(device),info
    # Official release checkpoints use `model`; our fine-tuned checkpoint stores
    # the same full parameter mapping under `state_dict` with epoch/eval metadata.
    state=ck.get('model',ck.get('state_dict',ck))
    state={k.removeprefix('module.'):v for k,v in state.items()}
    incompatible=model.load_state_dict(state,strict=False)
    loaded=len(state)-len(incompatible.unexpected_keys)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: loaded={loaded}/{len(model.state_dict())}, missing={incompatible.missing_keys[:8]}, unexpected={incompatible.unexpected_keys[:8]}")
    if loaded!=len(model.state_dict()): raise RuntimeError(f'Only loaded {loaded} weights')
    return model.to(device),{'checkpoint_epoch':ck.get('epoch'),'checkpoint_keys':len(state),'loaded_keys':loaded}

def metrics(rows,scores):
    y=np.array([int(r['label']) for r in rows]);s=np.asarray(scores);p=(s>=.5).astype(int)
    cm=confusion_matrix(y,p,labels=[0,1]);return {'n':int(len(y)),'real_n':int((y==0).sum()),'ai_n':int((y==1).sum()),
      'auroc':float(roc_auc_score(y,s)),'auprc':float(average_precision_score(y,s)),'accuracy_at_0_5':float(accuracy_score(y,p)),
      'precision_ai_at_0_5':float(precision_score(y,p,zero_division=0)),'recall_ai_at_0_5':float(recall_score(y,p,zero_division=0)),
      'fpr_at_0_5':float(cm[0,1]/max(1,cm[0].sum())),'confusion_tn_fp_fn_tp':cm.tolist()}

@torch.inference_mode()
def predict(model,rows,device,batch,limit=0):
    if limit: rows=rows[:limit]
    model.eval();scores=[];ys=[];ids=[];lat=[]
    loader=DataLoader(Samples(rows),batch_size=batch,shuffle=False,num_workers=4,pin_memory=True)
    for x,y,sid in loader:
        x=x.to(device,non_blocking=True);t=time.perf_counter();p=model(x)['prob'].float().cpu().numpy();torch.cuda.synchronize()
        lat.extend([(time.perf_counter()-t)*1000/len(y)]*len(y));scores.extend(p.tolist());ys.extend(y.tolist());ids.extend(sid)
    return np.asarray(ys),np.asarray(scores),ids,np.asarray(lat)

def save_predictions(path,rows,scores):
    with open(path,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','label','generator','split','score_ai'])
        for r,s in zip(rows,scores):w.writerow([r['sample_id'],r['label'],r['generator_version'],r['split'],float(s)])

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='data/cifake/manifest.csv');p.add_argument('--checkpoint',default=CKPT_DEFAULT)
    p.add_argument('--out',default='outputs/omniaid_v2_cifake_trial');p.add_argument('--batch',type=int,default=2)
    p.add_argument('--epochs',type=int,default=1);p.add_argument('--max-train',type=int,default=4096)
    p.add_argument('--limit-val',type=int,default=0);p.add_argument('--limit-test',type=int,default=0)
    p.add_argument('--mode',choices=['smoke','baseline','train'],default='smoke');a=p.parse_args()
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    if not torch.cuda.is_available():raise SystemExit('OmniAID run requires CUDA; no CPU fallback')
    device=torch.device('cuda:0');torch.backends.cudnn.benchmark=False;torch.backends.cudnn.enabled=False
    torch.backends.cuda.matmul.allow_tf32=False
    rows=read_manifest(a.manifest);tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='validation'];te=[r for r in rows if r['split']=='test']
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    model,loadinfo=load_model(a.checkpoint,device)
    print(json.dumps({'status':'checkpoint_loaded','gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
      'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),'load':loadinfo},ensure_ascii=False),flush=True)
    if a.mode=='smoke':
        y,s,ids,lat=predict(model,te[:4],device,a.batch)
        print(json.dumps({'status':'smoke_ok','n':len(s),'scores':s.tolist(),'latency_ms_per_image_median':float(np.median(lat))},ensure_ascii=False),flush=True);return
    if a.mode=='baseline':
        vy,vs,_,_=predict(model,va,device,a.batch,a.limit_val)
        ty,ts,ids,lat=predict(model,te,device,a.batch,a.limit_test)
        used=te[:len(ts)];result={'model':'OmniAID v2 ViT-L/14@336 official checkpoint, unmodified',
          'split_counts':{'validation_used':len(vs),'test_used':len(ts),'validation_manifest':len(va),'test_manifest':len(te)},
          'validation':metrics(va[:len(vs)],vs),'test':metrics(used,ts),'latency_ms_per_image_median':float(np.median(lat)),
          'latency_ms_per_image_p95':float(np.quantile(lat,.95)),'checkpoint':loadinfo}
        (out/'omniaid_pretrained_baseline.json').write_text(json.dumps(result,indent=2));save_predictions(out/'omniaid_pretrained_test_predictions.csv',used,ts)
        print(json.dumps(result,indent=2),flush=True);return
    # Fine-tune only the official model's router and binary head; keep the ViT/MoE experts frozen.
    model.set_training_mode('router_training');model.train()
    for n,m in model.named_modules():
        if n=='feature_extractor':m.eval()
    train_rows=tr
    if a.max_train and len(train_rows)>a.max_train:
        rng=random.Random(SEED);by={0:[],1:[]}
        for r in train_rows:by[int(r['label'])].append(r)
        for v in by.values():rng.shuffle(v)
        n0=a.max_train//2;n1=a.max_train-n0;train_rows=by[0][:n0]+by[1][:n1];rng.shuffle(train_rows)
    ys=np.array([int(r['label']) for r in train_rows]);counts=np.bincount(ys,minlength=2)
    weights=torch.tensor([len(ys)/(2*max(1,x)) for x in counts],device=device,dtype=torch.float32)
    lossfn=nn.CrossEntropyLoss(weight=weights);opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=.01)
    dl=DataLoader(Samples(train_rows,True),batch_size=a.batch,shuffle=True,num_workers=4,pin_memory=True)
    best=-1.;history=[];best_val_scores=None;target=out/'omniaid_v2_cifake_router_head.pt'
    for ep in range(1,a.epochs+1):
        model.train();model.feature_extractor.eval();losses=[];start=time.time()
        for step,(x,y,_) in enumerate(dl,1):
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);opt.zero_grad(set_to_none=True)
            try: pred=model(x);loss=lossfn(pred['cls'],y)+model.moe_lambda_balance*pred['balance_loss'];loss.backward();opt.step()
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache();raise RuntimeError('GPU OOM: lower --batch (Titan Xp recommended --batch 1).') from e
            losses.append(float(loss.detach()))
            if step%100==0:print(json.dumps({'epoch':ep,'step':step,'steps':len(dl),'loss':float(np.mean(losses[-100:]))}),flush=True)
        vy,vs,_,_=predict(model,va,device,a.batch,a.limit_val);m=metrics(va[:len(vs)],vs)
        row={'epoch':ep,'train_n':len(train_rows),'mean_loss':float(np.mean(losses)),'validation':m,'seconds':time.time()-start};history.append(row);print(json.dumps(row),flush=True)
        if m['auroc']>best:
            best=m['auroc'];best_val_scores=vs.copy();torch.save({'state_dict':model.cpu().state_dict(),'epoch':ep,'validation':m,'seed':SEED,
              'train_n':len(train_rows),'base_checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()},target);model.to(device)
    if best_val_scores is not None:
        save_predictions(out/'omniaid_v2_validation_predictions.csv',va[:len(best_val_scores)],best_val_scores)
    (out/'omniaid_v2_training_log.json').write_text(json.dumps({'model':'OmniAID v2 CLIP ViT-L/14@336','adaptation':'router + binary head only; all ViT/MoE weights frozen',
      'dataset':'CIFAKE, split manifest seed 20261207','seed':SEED,'gpu':torch.cuda.get_device_name(0),'batch_size':a.batch,'history':history,
      'validation_checkpoint_selection':'highest validation AUROC','trained_checkpoint':str(target)},indent=2))
    # Reload the selected validation checkpoint and perform one final held-out test pass.
    ck=torch.load(target,map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict']);model.to(device).eval()
    ty,ts,ids,lat=predict(model,te,device,a.batch,a.limit_test);used=te[:len(ts)]
    result={'model':'OmniAID v2 adapted on CIFAKE, router + binary head only','selected_epoch':ck['epoch'],
      'selected_validation_auroc':best,'split_counts':{'train_used':len(train_rows),'validation_used':len(va) if not a.limit_val else min(a.limit_val,len(va)),
      'test_used':len(ts),'test_manifest':len(te)},'test':metrics(used,ts),
      'latency_ms_per_image_median':float(np.median(lat)),'latency_ms_per_image_p95':float(np.quantile(lat,.95))}
    (out/'omniaid_v2_finetuned_test.json').write_text(json.dumps(result,indent=2));save_predictions(out/'omniaid_v2_finetuned_test_predictions.csv',used,ts)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
