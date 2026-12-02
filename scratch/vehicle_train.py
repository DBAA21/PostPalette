"""CPU-only, per-batch resumable vehicle refinement with validation-only selection.

The independent test set is read only by --evaluate after training has stopped.
No default model is replaced by this experiment.
"""
import argparse
from hashlib import sha256
import json
import time

import numpy as np
import torch
from torch.nn import functional as F
from .config import DATA, ARTIFACTS
from .train import save_checkpoint, save_json
from .vehicle_refiner import LABELS, VehicleRefiner, metrics, thresholds


def pixel_hashes(ids):
    from .photo_tags import decode_photo
    folder=DATA/'vehicle_refiner/originals'
    return [sha256(decode_photo((folder/(str(int(key))+'.jpg')).read_bytes(),128).tobytes()).hexdigest() for key in ids]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes',type=float,default=20)
    parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    if args.minutes<=0 or args.epochs<1:parser.error('Positive training limits are required')
    torch.set_num_threads(4);torch.manual_seed(2026)
    directory=ARTIFACTS/'vehicle_refiner';directory.mkdir(exist_ok=True)
    base_hash=sha256((ARTIFACTS/'photo_tags/best.pt').read_bytes()).hexdigest()
    if args.evaluate:
        record=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
        assert record['base_sha256']==base_hash
        data=np.load(DATA/'vehicle_refiner/test.npz',allow_pickle=False)
        assert str(data['base_sha256'])==base_hash
        excluded=set(record['training_pixel_hashes'])|set(record['validation_pixel_hashes'])
        kept=np.asarray([value not in excluded for value in pixel_hashes(data['ids'])])
        model=VehicleRefiner(**record['config']).eval();model.load_state_dict(record['model'])
        if record['config'].get('strategy')=='cnn':
            from .vehicle_prepare import pixels_for_ids
            from .vehicle_finetune import predict
            probabilities=predict(model,pixels_for_ids('test',data['ids'][kept]))
        else:
            with torch.inference_mode():probabilities=model(torch.from_numpy(data['features'][kept])).sigmoid().numpy()
        baseline_record=torch.load(ARTIFACTS/'photo_tags/best.pt',map_location='cpu',weights_only=True)
        baseline_gates=[baseline_record['suggestion_thresholds'][baseline_record['labels'].index(key)] for key in LABELS]
        validation=json.loads((directory/'validation_summary.json').read_text())
        enabled=validation['enabled_labels']
        hybrid=data['probabilities'][kept].copy();hybrid_gates=list(baseline_gates)
        for i,key in enumerate(LABELS):
            if key in enabled:hybrid[:,i]=probabilities[:,i];hybrid_gates[i]=record['thresholds'][i]
        report={'split':'independent_test','images':len(probabilities),'exact_duplicates_excluded':int((~kept).sum()),'source_sha256':base_hash,
                'enabled_labels':enabled,
                'baseline':metrics(data['probabilities'][kept],data['targets'][kept],baseline_gates),
                'candidate':metrics(probabilities,data['targets'][kept],record['thresholds']),
                'hybrid':metrics(hybrid,data['targets'][kept],hybrid_gates),
                'threshold_source':'validation only','epoch':record['epoch']}
        save_json(directory/'test_metrics.json',report);print(json.dumps(report),flush=True);return
    train=np.load(DATA/'vehicle_refiner/train.npz',allow_pickle=False)
    val=np.load(DATA/'vehicle_refiner/val.npz',allow_pickle=False)
    assert str(train['base_sha256'])==str(val['base_sha256'])==base_hash
    assert not set(train['ids'])&set(val['ids'])
    val_hashes=pixel_hashes(val['ids']);train_hashes=pixel_hashes(train['ids'])
    forbidden=set(val_hashes)
    kept=np.asarray([value not in forbidden for value in train_hashes])
    x=torch.from_numpy(train['features'][kept]);y=torch.from_numpy(train['targets'][kept])
    training_hashes=[value for value,keep in zip(train_hashes,kept) if keep]
    print('Exact train/validation duplicates removed:',int((~kept).sum()),flush=True)
    vx=torch.from_numpy(val['features'])
    model=VehicleRefiner(features=x.shape[1]);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    model.mean.copy_(x.mean(0));model.scale.copy_(x.std(0).clamp_min(.05))
    step=0;epoch=0;offset=0;order=None;best=-1.;history=[]
    if args.resume:
        record=torch.load(directory/'last.pt',map_location='cpu',weights_only=True)
        assert record['base_sha256']==base_hash
        model.load_state_dict(record['model']);optimizer.load_state_dict(record['optimizer'])
        step=record['step'];epoch=record['epoch'];offset=record['offset'];order=record['order']
        best=record['best_validation_ap'];history=record['history'];torch.set_rng_state(record['torch_rng'])
    elif (directory/'last.pt').exists():
        raise FileExistsError('Use --resume to preserve an existing run')
    started=time.monotonic();stopped=False
    while epoch<args.epochs and time.monotonic()-started<args.minutes*60:
        if order is None:order=torch.randperm(len(x));offset=0
        model.train()
        while offset<len(x):
            if (directory/'STOP').exists() or time.monotonic()-started>=args.minutes*60:
                stopped=True;break
            indices=order[offset:offset+128]
            logits=model(x[indices]);loss=F.binary_cross_entropy_with_logits(logits,y[indices])
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);optimizer.step()
            step+=1;offset+=len(indices)
            record={'task':'vehicle_refiner','initialization':'random','base_initialization':'team scratch residual_v3',
                    'base_sha256':base_hash,'config':{'features':x.shape[1],'hidden':128},'labels':list(LABELS),
                    'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'epoch':epoch,
                    'training_ids':train['ids'][kept].tolist(),'validation_ids':val['ids'].tolist(),
                    'training_pixel_hashes':training_hashes,'validation_pixel_hashes':val_hashes,
                    'offset':offset,'order':order,'torch_rng':torch.get_rng_state(),
                    'best_validation_ap':best,'history':history,'device':'cpu'}
            save_checkpoint(directory/'last.pt',record)
        if stopped:break
        epoch+=1;model.eval()
        with torch.inference_mode():probabilities=model(vx).sigmoid().numpy()
        gates,evidence=thresholds(probabilities,val['targets'])
        report=metrics(probabilities,val['targets'],gates)
        history.append({'epoch':epoch,'step':step,'loss':float(loss.detach()),'seconds':time.monotonic()-started,**report})
        # Rank quality is primary. At near-equal AP prefer better supported suggestions.
        quality=report['macro_ap']
        if quality>best:
            best=quality
            record.update({'epoch':epoch,'best_validation_ap':best,'history':history,'thresholds':gates,'evidence':evidence})
            save_checkpoint(directory/'best.pt',record)
        order=None;offset=0
        record.update({'epoch':epoch,'offset':0,'order':None,'best_validation_ap':best,'history':history,'torch_rng':torch.get_rng_state()})
        save_checkpoint(directory/'last.pt',record);save_json(directory/'history.json',history)
        if epoch%5==0 or epoch==1:print(json.dumps(history[-1]),flush=True)
    baseline_record=torch.load(ARTIFACTS/'photo_tags/best.pt',map_location='cpu',weights_only=True)
    baseline_gates=[baseline_record['suggestion_thresholds'][baseline_record['labels'].index(key)] for key in LABELS]
    if not (directory/'best.pt').exists():
        print('Paused before the first validation; last.pt is saved.',flush=True);return
    best_record=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    best_report=next(row for row in history if row['epoch']==best_record['epoch'])
    summary={'split':'validation','images':len(vx),'baseline':metrics(val['probabilities'],val['targets'],baseline_gates),
             'candidate':best_report,'thresholds':best_record['thresholds'],'selection':'best validation vehicle macro AP; no test-set tuning',
             'base_sha256':base_hash,'device':'cpu','stopped':stopped}
    summary['enabled_labels']=[key for i,key in enumerate(LABELS)
        if best_report['per_class_ap'][key]>=summary['baseline']['per_class_ap'][key]+.005]
    save_json(directory/'validation_summary.json',summary);print('VALIDATION',json.dumps(summary),flush=True)


if __name__=='__main__':main()
