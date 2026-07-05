#!/usr/bin/env python3
"""Convert pkl from old SparseOCC format to mmengine format."""
import pickle, os

BASE = os.path.dirname(os.path.abspath(__file__))

for split in ['train_occ', 'val_occ']:
    src = os.path.join(BASE, f'data/nuscenes/nuscenes_infos_{split}.pkl')
    with open(src, 'rb') as f:
        old = pickle.load(f)
    new = {
        'data_list': old['infos'],
        'metainfo': old.get('metadata', {}),
    }
    with open(src, 'wb') as f:
        pickle.dump(new, f)
    print(f'{split}: {len(new["data_list"])} samples converted')
print('Done!')
