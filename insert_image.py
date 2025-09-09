from towhee import pipe, ops
import csv, numpy as np
import os

from milvus_utils import collection

LOCAL_CLIP = './models/local_clip_model'

def read_csv(csv_path):
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            yield int(row['id']), row['path']

p_insert_image = (
    pipe.input('csv')
      .flat_map('csv', ('id','path'), read_csv)
      .map('path', 'img', ops.image_decode.cv2('rgb'))
      .map('img', 'vec', ops.image_text_embedding.clip(
             model_name=LOCAL_CLIP, modality='image', device=0))
      .map('vec', 'vec', lambda x: x / np.linalg.norm(x))
      .map(('id','vec'), (), ops.ann_insert.milvus_client(
             host='127.0.0.1', port='19530', collection_name='multimodal_search'))
      .output()
)

if __name__ == '__main__':
    p_insert_image('csvdata/nuScenes_v1.0_mini.csv')
    print('✅ insert done')

    collection.flush()
    collection.load()

    print('✅ load done')
    print('Total number of inserted data is {}.'.format(collection.num_entities))