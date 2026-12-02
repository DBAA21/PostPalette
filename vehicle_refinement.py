"""Optional local vehicle refinement using only the team's own vision weights."""
from functools import lru_cache
from hashlib import sha256
import json
import math

import torch
from models import ModelError
from scratch.config import ARTIFACTS
from scratch.photo_tags import LABELS as OBJECTS
from scratch.vehicle_refiner import LABELS, VehicleRefiner
from scratch.vehicle_group import aggregate


@lru_cache(maxsize=1)
def _load(signature):
    directory=ARTIFACTS/'vehicle_refiner'
    release=json.loads((directory/'activated.json').read_text(encoding='utf-8'))
    record=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    digest=sha256((ARTIFACTS/'photo_tags/best.pt').read_bytes()).hexdigest()
    if (record.get('task')!='vehicle_refiner' or record.get('initialization')!='random'
            or record.get('base_sha256')!=digest or release.get('base_sha256')!=digest
            or release.get('epoch')!=record.get('epoch') or record.get('labels')!=list(LABELS)
            or len(record.get('thresholds',[]))!=len(LABELS)
            or any(not math.isfinite(value) or not 0<=value<=1.1 for value in record['thresholds'])
            or len(release.get('enabled_labels',[]))==0
            or any(key not in LABELS for key in release['enabled_labels'])):
        raise ModelError('Vehicle refinement does not match the installed object model; restore its matching release or disable it.')
    model=VehicleRefiner(**record['config']).cpu().eval();model.load_state_dict(record['model'],strict=True)
    return model,record,release


def refine_objects(features, probabilities, gates, pixels=None):
    directory=ARTIFACTS/'vehicle_refiner'
    active=directory/'activated.json'
    if not active.exists():return probabilities,gates,[]
    paths=(active,directory/'best.pt',ARTIFACTS/'photo_tags/best.pt')
    signature=tuple((path.stat().st_mtime_ns,path.stat().st_size) for path in paths)
    model,record,release=_load(signature)
    inputs=pixels if record['config'].get('strategy')=='cnn' else features
    if inputs is None:raise ModelError('Vehicle refinement is missing its photo input.')
    refined=model(inputs).sigmoid()[0]
    output=probabilities.clone();gates=list(gates)
    for index,key in enumerate(LABELS):
        if key in release['enabled_labels']:
            target=OBJECTS.index(key);output[target]=refined[index];gates[target]=record['thresholds'][index]
    return output,gates,release['enabled_labels']


@lru_cache(maxsize=1)
def _load_group(signature):
    policy=json.loads((ARTIFACTS/'vehicle_group/policy.json').read_text(encoding='utf-8'))
    digest=sha256((ARTIFACTS/'photo_tags/best.pt').read_bytes()).hexdigest()
    if (policy.get('base_sha256')!=digest or policy.get('method') not in ('max','noisy_or','top_two_mean')
            or not 0<=policy.get('threshold',-1)<=1 or policy.get('test',{}).get('precision',0)<.75
            or policy.get('test',{}).get('correct',0)<20 or policy.get('validation_precision',0)<.8
            or policy.get('labels')!=list(LABELS)):
        raise ModelError('Vehicle group calibration is incompatible with this object model.')
    return policy


def broad_vehicle(predictions):
    path=ARTIFACTS/'vehicle_group/policy.json'
    if (not path.exists() or any(row.get('refined') for row in predictions)
            or any(row['suggested'] for row in predictions if row['id'] in LABELS)):return None
    base=ARTIFACTS/'photo_tags/best.pt'
    policy=_load_group((path.stat().st_mtime_ns,base.stat().st_mtime_ns,base.stat().st_size))
    scores={row['id']:row['score'] for row in predictions}
    import numpy as np
    score=float(aggregate(np.asarray([scores[key] for key in LABELS]),policy['method']))
    return {'id':'vehicle','name':'Vehicle (type uncertain)','score':score,'suggested':score>=policy['threshold'],
            'threshold':policy['threshold'],'auto_supported':True,'low_support':False,'refined':False,
            'derived':True,'notice':'Broad group only; exact vehicle type is not established.'}
