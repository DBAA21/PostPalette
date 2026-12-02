"""Install a frozen vehicle head only after validation selection and independent audit.

Test results are an acceptance audit, never a source of thresholds, epochs or
per-class switches. A failed audit leaves the scratch V3 baseline unchanged.
"""
from hashlib import sha256
import json
import numpy as np
import torch
from .config import ARTIFACTS, DATA
from .vehicle_refiner import LABELS, VehicleRefiner, metrics
from .train import save_json


def main():
    directory=ARTIFACTS/'vehicle_refiner'
    val=json.loads((directory/'validation_summary.json').read_text())
    test=json.loads((directory/'test_metrics.json').read_text())
    record=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    base=torch.load(ARTIFACTS/'photo_tags/best.pt',map_location='cpu',weights_only=True)
    digest=sha256((ARTIFACTS/'photo_tags/best.pt').read_bytes()).hexdigest()
    assert record['base_sha256']==val['base_sha256']==test['source_sha256']==digest
    assert test['epoch']==record['epoch']
    enabled=val['enabled_labels']
    assert test['enabled_labels']==enabled
    data=np.load(DATA/'vehicle_refiner/val.npz',allow_pickle=False)
    model=VehicleRefiner(**record['config']).eval();model.load_state_dict(record['model'])
    if record['config'].get('strategy')=='cnn':
        from .vehicle_prepare import pixels_for_ids
        from .vehicle_finetune import predict
        torch.set_num_threads(8)
        candidate=predict(model,pixels_for_ids('val',data['ids']))
    else:
        with torch.inference_mode():candidate=model(torch.from_numpy(data['features'])).sigmoid().numpy()
    hybrid=data['probabilities'].copy();gates=[base['suggestion_thresholds'][base['labels'].index(key)] for key in LABELS]
    for index,key in enumerate(LABELS):
        if key in enabled:hybrid[:,index]=candidate[:,index];gates[index]=record['thresholds'][index]
    validation=metrics(hybrid,data['targets'],gates)
    passed=(bool(enabled) and 'car' in enabled and gates[0]<=1
            and validation['macro_ap']>=val['baseline']['macro_ap']+.015
            and validation['single_type_top1_accuracy']>=val['baseline']['single_type_top1_accuracy']+.03
            and test['hybrid']['macro_ap']>=test['baseline']['macro_ap']
            and test['hybrid']['single_type_top1_accuracy']>=test['baseline']['single_type_top1_accuracy']
            and test['hybrid']['suggestion_precision']>=.75
            and test['hybrid']['suggestion_recall']>=test['baseline']['suggestion_recall'])
    report={'activated':bool(passed),'base_sha256':digest,'epoch':record['epoch'],'enabled_labels':enabled,
            'validation_hybrid':validation,'independent_test':test,
            'policy':'Class switches, epoch and gates frozen on validation. Test is a once-only acceptance audit; no retuning from it.'}
    save_json(directory/'activation_audit.json',report)
    if passed:
        save_json(directory/'activated.json',{'base_sha256':digest,'epoch':record['epoch'],'enabled_labels':enabled})
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
