"""Reconstruct the seeded COCO split; cache original-resolution inputs for CPU training.

No change is made to data/coco or to existing model/data manifests.
Test features are deliberately prepared only with --split test, after selection.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import random
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from .config import ARTIFACTS, DATA
from .experiments.coco_prepare import read_rows
from .photo_tags import LABELS as OBJECTS, PhotoTagCNN, decode_photo
from .vehicle_refiner import LABELS


def pixels_for_ids(split, ids):
    """Cache raw-image inputs with an explicit ID-order sidecar."""
    folder=DATA/'vehicle_refiner'
    path=folder/(split+'-128.npy');sidecar=folder/(split+'-pixel-ids.json')
    ids=[int(key) for key in ids]
    if path.exists() and sidecar.exists() and json.loads(sidecar.read_text())==ids:
        return np.load(path,mmap_mode='r')
    array=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(ids),3,128,128))
    def read(key):return decode_photo((folder/'originals'/(str(key)+'.jpg')).read_bytes(),128)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index,pixels in enumerate(pool.map(read,ids)):array[index]=pixels
    array.flush();del array
    sidecar.write_text(json.dumps(ids),encoding='utf-8')
    return np.load(path,mmap_mode='r')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=('train','val','test'),required=True)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--download-only',action='store_true',help='Cache held-out originals without model inference or evaluation')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    directory=DATA/'vehicle_refiner';directory.mkdir(exist_ok=True)
    output=directory/(args.split+'.npz')
    if output.exists():
        print('Already prepared:',output,flush=True);return
    payload=(ARTIFACTS/'photo_tags/best.pt').read_bytes();base_hash=sha256(payload).hexdigest()
    record=torch.load(ARTIFACTS/'photo_tags/best.pt',map_location='cpu',weights_only=True)
    assert record['initialization']=='random' and record['config']['architecture']=='residual_v3'
    with ZipFile(DATA/'coco/annotations_trainval2017.zip') as archive:
        train,_,_=read_rows(archive,'train2017');held,_,_=read_rows(archive,'val2017')
        rng=random.Random(2026);rng.shuffle(train);rng.shuffle(held)
        rows=train[:20000] if args.split=='train' else held[:2000] if args.split=='val' else held[2000:4000]
        official='train2017' if args.split=='train' else 'val2017'
        annotations=json.loads(archive.read(f'annotations/instances_{official}.json'))
    names={item['id']:item['name'] for item in annotations['categories']}
    flags={row['id']:set() for row in rows}
    for annotation in annotations['annotations']:
        if annotation['image_id'] in flags:flags[annotation['image_id']].add(names[annotation['category_id']])
    del annotations
    if args.split!='train':
        counts={label:sum(label in flags[row['id']] for row in rows) for label in OBJECTS}
        assert counts==record['manifest']['splits'][args.split]['positive_counts'], 'Reconstructed split does not match the source checkpoint'
    else:
        # Include every bus/train/truck positive, cap abundant car-only examples,
        # and add a deterministic sample of negatives (including other vehicles).
        important=[row for row in rows if flags[row['id']] & {'truck','bus','train'}]
        car=[row for row in rows if 'car' in flags[row['id']] and not flags[row['id']] & {'truck','bus','train'}]
        negatives=[row for row in rows if not flags[row['id']] & set(LABELS)]
        rng.shuffle(car);rng.shuffle(negatives)
        rows=important+car[:1400]+negatives[:1600]
        rng.shuffle(rows)
    print('Preparing',args.split,len(rows),'images; positives', {key:sum(key in flags[row['id']] for row in rows) for key in LABELS},flush=True)
    cache=directory/'originals';cache.mkdir(exist_ok=True)
    def fetch(row):
        path=cache/(str(row['id'])+'.jpg')
        if path.exists():return row,decode_photo(path.read_bytes(),128)
        url=f"https://s3.amazonaws.com/images.cocodataset.org/{row['source_split']}/{row['filename']}"
        for attempt in range(3):
            try:
                with urlopen(Request(url,headers={'User-Agent':'PostPalette-training/1.0'}),timeout=20) as response: content=response.read(20*1024*1024)
                pixels=decode_photo(content,128)
                temporary=path.with_suffix('.partial');temporary.write_bytes(content);temporary.replace(path)
                return row,pixels
            except (OSError,ValueError):
                if attempt==2:raise
                time.sleep(.25)
    by_id={};failures=[]
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures={pool.submit(fetch,row):row for row in rows}
        for number,future in enumerate(as_completed(futures),1):
            try:
                row,pixels=future.result();by_id[row['id']]=pixels
            except Exception as error:failures.append({'id':futures[future]['id'],'error':str(error)})
            if number%250==0:print(args.split,'downloads',number,'/',len(rows),'failures',len(failures),flush=True)
    if failures:
        (directory/(args.split+'-failures.json')).write_text(json.dumps(failures),encoding='utf-8')
        raise RuntimeError('Some downloads failed. Rerun to reuse successful cached originals; splits are never silently changed.')
    if args.download_only:
        print('Originals cached; no test features or model predictions computed.',flush=True);return
    model=PhotoTagCNN(**record['config']).cpu().eval();model.load_state_dict(record['model'],strict=True)
    features=[];probabilities=[]
    with torch.inference_mode():
        for offset in range(0,len(rows),48):
            batch=torch.from_numpy(np.stack([by_id[row['id']] for row in rows[offset:offset+48]])).float()/255
            encoded=model.encode(batch)
            features.append(encoded.numpy());probabilities.append(model.head(encoded).sigmoid().numpy())
            if offset%480==0:print(args.split,'CPU features',offset,'/',len(rows),flush=True)
    targets=np.asarray([[key in flags[row['id']] for key in LABELS] for row in rows],dtype=np.float32)
    probabilities=np.concatenate(probabilities)[:,[OBJECTS.index(key) for key in LABELS]]
    np.savez(output,features=np.concatenate(features),probabilities=probabilities,targets=targets,ids=np.asarray([row['id'] for row in rows]),base_sha256=base_hash)
    manifest={'split':args.split,'ids':[row['id'] for row in rows],'base_sha256':base_hash,'source':'COCO 2017 official instances/captions; seed 2026 as original preparation',
              'input_size':128,'labels':list(LABELS),'validation_counts_match_source_checkpoint':args.split!='train',
              'sampling':'all truck/bus/train positives + capped car-only + negative training images' if args.split=='train' else 'full original 2000-image held-out split'}
    (directory/(args.split+'.json')).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Saved',output,flush=True)


if __name__=='__main__':main()
