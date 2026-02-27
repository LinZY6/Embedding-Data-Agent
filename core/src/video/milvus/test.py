
from collections import defaultdict
import lance

bucket_data = defaultdict(list)
from .....api_key.api_keys import S3_ENVS
storage_options = {
    'access_key_id': S3_ENVS["AWS_ACCESS_KEY_ID"],
    'secret_access_key': S3_ENVS["AWS_SECRET_ACCESS_KEY"],
    'aws_endpoint': 'https://s3.bj.bcebos.com',
    'region': 'shanghai',
    'timeout': '600s'
}

tar_path = 's3://video-train/lance/t2v_480p_epoch1_20251202_v3_add/instagram_20251020/0e3a9598-5aeb-4bf9-8808-e64d230d1562.lance'
ds = lance.dataset(tar_path, storage_options=storage_options)

existing_cols = {field.name for field in ds.schema}
required_cols = {"key_frame_tag_embedding_vclip", "width", "height", "duration"}
if not required_cols.issubset(existing_cols):
    print(f"Skipping {tar_path}, missing required columns.", flush=True)
    import pdb; pdb.set_trace()
    skipped_count += 1
for batch in ds.to_batches(columns=list(required_cols), with_row_id=True):
    data = batch.to_pydict()
    # import pdb; pdb.set_trace()
    embeddings = data['key_frame_tag_embedding_vclip']
    widths = data['width']
    heights = data['height']
    durations = data['duration']
    row_ids = data['_rowid']
    for i in range(len(embeddings)):
        emb = embeddings[i]
        if isinstance(emb[0], list):
            emb = emb[0]  # 处理嵌套列表情况
        else:
            emb = emb
        bucket_data['lance_path_row_id'].append(f'{tar_path}:{row_ids[i]}')
        bucket_data['embedding'].append(emb)
        bucket_data['width'].append(widths[i])
        bucket_data['height'].append(heights[i])
        bucket_data['duration'].append(durations[i])


try:
    # 批量插入数据到 Milvus
    data = [bucket_data['lance_path_row_id'], bucket_data['embedding'],
        bucket_data['width'], bucket_data['height'], bucket_data['duration']]
    import pdb; pdb.set_trace()
    # self.collection.insert(data)
    print(f"Worker {self.worker_id}: Inserted {len(bucket_data['lance_path_row_id'])} records from {tar_path}", flush=True)
except Exception as e:
    print(f"Error inserting data from {tar_path}: {e}", flush=True)
