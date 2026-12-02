"""Validation-calibrated broad vehicle fallback when exact type is uncertain.

These are score aggregations, not calibrated probabilities or a new vision model.
"""
import numpy as np


def aggregate(probabilities, method):
    if method=='max':return probabilities.max(-1)
    if method=='noisy_or':return 1-np.prod(1-probabilities,axis=-1)
    if method=='top_two_mean':return np.sort(probabilities,axis=-1)[...,-2:].mean(-1)
    raise ValueError('Unknown vehicle aggregation')


def fit(probabilities, targets, subtype_gates):
    eligible=~(probabilities>=np.asarray(subtype_gates)).any(1)
    truth=targets.any(1)
    options=[]
    for method in ('max','noisy_or','top_two_mean'):
        scores=aggregate(probabilities,method)
        for gate in np.unique(scores[eligible]):
            selected=eligible&(scores>=gate)
            correct=int((selected&truth).sum());count=int(selected.sum())
            precision=correct/max(count,1)
            if correct>=20 and precision>=.8:
                options.append((correct,precision,float(gate),method,count))
    if not options:return None
    correct,precision,gate,method,count=max(options)
    return {'method':method,'threshold':gate,'validation_correct':correct,'validation_predictions':count,
            'validation_precision':precision,'selection':'Maximum validation true positives at precision >= 0.8 and at least 20 correct; only when no exact subtype passes.'}


def evaluate(policy,probabilities,targets,subtype_gates):
    eligible=~(probabilities>=np.asarray(subtype_gates)).any(1)
    selected=eligible&(aggregate(probabilities,policy['method'])>=policy['threshold'])
    truth=targets.any(1);correct=int((selected&truth).sum());count=int(selected.sum())
    return {'predictions':count,'correct':correct,'precision':correct/max(count,1),
            'additional_vehicle_recall':correct/max(int(truth.sum()),1),'images':len(targets)}


def main():
    import argparse,json
    from hashlib import sha256
    import torch
    from .config import ARTIFACTS,DATA
    from .vehicle_refiner import LABELS
    from .vehicle_train import pixel_hashes
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--activate',action='store_true')
    args=parser.parse_args()
    directory=ARTIFACTS/'vehicle_group';directory.mkdir(exist_ok=True)
    digest=sha256((ARTIFACTS/'photo_tags/best.pt').read_bytes()).hexdigest()
    if not args.evaluate and not args.activate:
        if (directory/'candidate.json').exists():raise FileExistsError('Policy is frozen already; use --evaluate or --activate.')
        record=torch.load(ARTIFACTS/'photo_tags/best.pt',map_location='cpu',weights_only=True)
        gates=[record['suggestion_thresholds'][record['labels'].index(key)] for key in LABELS]
        data=np.load(DATA/'vehicle_refiner/val.npz',allow_pickle=False)
        policy=fit(data['probabilities'],data['targets'],gates)
        if policy is None:raise ValueError('Validation does not support a broad-group fallback.')
        policy.update({'base_sha256':digest,'labels':list(LABELS),'subtype_thresholds':gates,'scope':'derived broad group only; exact subtype remains uncertain'})
        (directory/'candidate.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')
        print(json.dumps(policy));return
    policy=json.loads((directory/'candidate.json').read_text())
    assert policy['base_sha256']==digest
    if args.evaluate:
        data=np.load(DATA/'vehicle_refiner/test.npz',allow_pickle=False)
        validation=np.load(DATA/'vehicle_refiner/val.npz',allow_pickle=False)
        excluded=set(pixel_hashes(validation['ids']))
        audit=ARTIFACTS/'vehicle_refiner/last.pt'
        if audit.exists():excluded.update(torch.load(audit,map_location='cpu',weights_only=True)['training_pixel_hashes'])
        keep=np.asarray([value not in excluded for value in pixel_hashes(data['ids'])])
        report=evaluate(policy,data['probabilities'][keep],data['targets'][keep],policy['subtype_thresholds'])
        report.update({'exact_duplicates_excluded':int((~keep).sum()),'split':'independent test','threshold_source':'validation only',
                       'policy_sha256':sha256((directory/'candidate.json').read_bytes()).hexdigest()})
        (directory/'test_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report));return
    report=json.loads((directory/'test_metrics.json').read_text())
    assert report['policy_sha256']==sha256((directory/'candidate.json').read_bytes()).hexdigest()
    if report['precision']<.75 or report['correct']<20:raise ValueError('Independent audit failed; baseline remains active.')
    policy['test']=report
    (directory/'policy.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')
    print('Activated the calibrated broad group; exact type stays uncertain.')


if __name__=='__main__':main()
