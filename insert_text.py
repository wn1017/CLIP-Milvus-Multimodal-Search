from towhee import pipe, ops
import numpy as np
import csv

from milvus_utils import collection

LOCAL_CLIP = './models/local_clip_model'

def read_text_csv(csv_path):
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            yield int(row['id']), row['text']

p_insert_text = (
    pipe.input('csv')
    .flat_map('csv', ('id', 'text'), read_text_csv)
    .map('text', 'vec', ops.image_text_embedding.clip(
        model_name=LOCAL_CLIP, modality='text', device=0))
    .map('vec', 'vec', lambda x: x / np.linalg.norm(x))
    .map(('id', 'vec'), (), ops.ann_insert.milvus_client(
        host='127.0.0.1', port='19530', collection_name='multimodal_search'))
    .output()
)

if __name__ == '__main__':
    p_insert_text('csvdata/driving_scene_text.csv')
    print('✅ texts insert done')

    collection.flush()
    collection.load()

    print('✅ load done')
    print('Total number of entities is {}.'.format(collection.num_entities))
