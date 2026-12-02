"""Short CPU fine-tune of the team's V3 final stage; no external pretrained weights."""
import argparse
from hashlib import sha256
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from .config import ARTIFACTS, DATA
from .photo_tags import LABELS as OBJECTS
from .vehicle_refiner import LABELS, VehicleRefiner, metrics, thresholds
from .vehicle_prepare import pixels_for_ids
from .vehicle_train import pixel_hashes
from .train import save_checkpoint, save_json


@torch.inference_mode()
def predict(model, images):
    model.eval();outputs=[]
    for offset in range(0,len(images),48):
        pixels=torch.from_numpy(np.array(images[offset:offset+48],copy=True)).float()/255
        outputs.append(model(pixels).sigmoid().numpy())
    return np.concatenate(outputs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes',type=float,default=4)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(8);torch.manual_seed(2026)
    directory=ARTIFACTS/'vehicle_cnn';directory.mkdir(exist_ok=True)
    train=np.load(DATA/'vehicle_refiner/train.npz');val=np.load(DATA/'vehicle_refiner/val.npz')
    # Reuse the completed duplicate audit, not a new split or a changed training target.
    audit=torch.load(ARTIFACTS/'vehicle_refiner/last.pt',map_location='cpu',weights_only=True)
    assert set(audit['training_ids'])<=set(train['ids'].tolist())
    positions={int(key):i for i,key in enumerate(train['ids'])}
    indexes=[positions[key] for key in audit['training_ids']]
    targets=torch.from_numpy(train['targets'][indexes]);teacher=torch.from_numpy(train['probabilities'][indexes]).clamp(.001,.999).logit()
    images=pixels_for_ids('train',audit['training_ids']);validation_images=pixels_for_ids('val',val['ids'])
    base=torch.load(ARTIFACTS/'photo_tags/best.pt',map_location='cpu',weights_only=True)
    digest=sha256((ARTIFACTS/'photo_tags/best.pt').read_bytes()).hexdigest()
    assert digest==audit['base_sha256']==str(train['base_sha256'])==str(val['base_sha256'])
    config={'features':384,'hidden':128,'strategy':'cnn','width':base['config']['width']}
    model=VehicleRefiner(**config)
    state={key:value.clone() for key,value in base['model'].items()}
    subset=[OBJECTS.index(key) for key in LABELS]
    state['head.1.weight']=state['head.1.weight'][subset];state['head.1.bias']=state['head.1.bias'][subset]
    model.cnn.load_state_dict(state,strict=True)
    for name,parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(('cnn.features.6.','cnn.features.7.','cnn.head.')))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.00003,weight_decay=.01)
    gates=[base['suggestion_thresholds'][OBJECTS.index(key)] for key in LABELS]
    baseline=metrics(val['probabilities'],val['targets'],gates)
    step=0;history=[];best=baseline['macro_ap'];best_report=None
    if args.resume:
        saved=torch.load(directory/'last.pt',map_location='cpu',weights_only=True)
        assert saved['base_sha256']==digest
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['torch_rng'])
        step=saved['step'];history=saved['history'];best=saved['best_validation_ap']
    elif (directory/'last.pt').exists():raise FileExistsError('Use --resume')
    started=time.monotonic();last_eval=0
    print('CPU final-stage fine-tune; trainable parameters',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    while time.monotonic()-started<args.minutes*60 and not (directory/'STOP').exists():
        model.train();indices=torch.randint(len(images),(24,))
        pixels=torch.from_numpy(np.array(images[indices.numpy()],copy=True)).float()/255
        flip=torch.rand(len(pixels))<.5;pixels[flip]=pixels[flip].flip(-1)
        output=model(pixels);target=targets[indices]
        loss=F.binary_cross_entropy_with_logits(output,target)+.03*F.mse_loss(output,teacher[indices])
        single=target.sum(1)==1
        if single.any():
            selected=output[single];truth=target[single];correct=(selected*truth).sum(1,keepdim=True)
            loss+=.1*(F.relu(selected-correct+.3)*(1-truth)).mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);optimizer.step();step+=1
        record={'task':'vehicle_refiner','initialization':'random','base_initialization':'continued team scratch V3; final stage only',
                'base_sha256':digest,'labels':list(LABELS),'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'step':step,'epoch':step,'history':history,'torch_rng':torch.get_rng_state(),'best_validation_ap':best,
                'training_ids':audit['training_ids'],'validation_ids':audit['validation_ids'],
                'training_pixel_hashes':audit['training_pixel_hashes'],'validation_pixel_hashes':audit['validation_pixel_hashes']}
        if step%60==0 or time.monotonic()-started-last_eval>45:
            probabilities=predict(model,validation_images);calibration,evidence=thresholds(probabilities,val['targets'])
            report=metrics(probabilities,val['targets'],calibration)
            history.append({'step':step,'epoch':step,'seconds':time.monotonic()-started,'loss':float(loss.detach()),**report})
            print(json.dumps(history[-1]),flush=True);last_eval=time.monotonic()-started
            if report['macro_ap']>best:
                best=report['macro_ap'];best_report=history[-1]
                record.update({'thresholds':calibration,'evidence':evidence,'best_validation_ap':best})
                save_checkpoint(directory/'best.pt',record)
            save_json(directory/'history.json',history)
        record['best_validation_ap']=best
        save_checkpoint(directory/'last.pt',record)
    if not (directory/'best.pt').exists():
        save_json(directory/'validation_summary.json',{'improved':False,'baseline':baseline,'history':history})
        print('No validation improvement; V3 remains active.',flush=True);return
    record=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    best_report=next(row for row in history if row['step']==record['step'])
    enabled=[key for key in LABELS if best_report['per_class_ap'][key]>=baseline['per_class_ap'][key]+.005]
    summary={'split':'validation','images':len(val['ids']),'baseline':baseline,'candidate':best_report,
             'enabled_labels':enabled,'thresholds':record['thresholds'],'base_sha256':digest,
             'selection':'validation vehicle macro AP; no test predictions read','device':'cpu','strategy':'cnn'}
    save_json(directory/'validation_summary.json',summary);print('VALIDATION',json.dumps(summary),flush=True)


if __name__=='__main__':main()
