
import lance
import megfile
import os
import io
# import cv2
import numpy as np
import tempfile
from typing import List, Optional
import pyarrow as pa
from PIL import Image
import requests
from base64 import b64encode
import time
import logging
from io import BytesIO
def get_tag_return_batch(base64_images: List[str],
                         tag_type: str = 'clip_embedding',
                         max_attempts: int = 5,
                         base_sleep: float = 1.0,
                         max_sleep: float = 15.0) -> Optional[dict]:
    """
    批量请求：一次发送多张 base64 图片。
    返回结构期望包含 key: 'embeddings'，其长度与输入一致。
    失败时返回 None。
    """
    api_key = ''
    request_url = 'http://10.184.64.190:6567/predict'
    headers = {'Authorization': api_key, 'Content-Type': 'application/json'}
    payload = {'images': base64_images}

    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        try:
            resp = requests.post(request_url, json=payload, headers=headers, timeout=(5, 120))
            if 200 <= resp.status_code < 300:
                try:
                    data = resp.json()
                except Exception as je:
                    logger.warning(f'[{tag_type}] JSON parse error on attempt {attempt}: {je}')
                    data = None
                if data and isinstance(data, dict) and 'embeddings' in data:
                    # 可按需校验长度一致
                    if isinstance(data['embeddings'], list) and len(data['embeddings']) == len(base64_images):
                        return data
                    else:
                        logger.warning(f'[{tag_type}] embeddings size mismatch: '
                                       f'{len(data.get("embeddings", []))} vs {len(base64_images)}')
                        return None
                else:
                    logger.warning(f'[{tag_type}] invalid response structure: {data}')
            else:
                logger.warning(f'[{tag_type}] HTTP {resp.status_code}: {resp.text[:200]}')

        except requests.Timeout:
            logger.warning(f'[{tag_type}] timeout on attempt {attempt}')
        except requests.RequestException as re:
            logger.warning(f'[{tag_type}] request error on attempt {attempt}: {re}')

        # 退避
        sleep_s = min(base_sleep * (2 ** (attempt - 1)), max_sleep)
        time.sleep(sleep_s)

    logger.error(f'[{tag_type}] failed after {max_attempts} attempts')
    return None


def get_tag_return(base64_images: list[str], tag_type: str = 'clip_embedding') -> dict:
    """
    Get tag return on sampled frames.
    This function can be used for: Aesthetic, Watermark, etc.

    Args:
        base64_images (list[str]): List of sampled base64 frames.
        tag_ype (str): Tag type.

    Returns:
        float: Tag result dict.
    """
    all_try_count = 0  # All request times
    exception_count = 0  # Exception times
    max_sleep_time = 15  # Max sleep time

    data = {'images': base64_images}
    max_retry_count = 3

    while exception_count < max_retry_count:
        api_key = ''
        # request_url = 'http://10.184.64.192:8209/predict'
        # request_url = 'http://10.184.64.192:1582/predict'
        request_url = 'http://10.184.65.39:6567/predict'
        # Prepare headers
        headers = {
            'Authorization': api_key,
            'Content-Type': 'application/json'
        }
        try:
            all_try_count += 1
            response = requests.post(request_url, json=data, headers=headers, timeout=120)
            try:
                if response.status_code == 200:
                    return response.json()
                else:
                    logger.warning(
                        f'API request failed in {tag_type} with status {response.status_code}: {response.text}.')
            except Exception as e:
                exception_count += 1
                logger.error(f'Error to get {tag_type}: {e}.')
        except Exception as e:
            logger.error(f'Error to get {tag_type}: {e}.')
        time.sleep(min(all_try_count * 3, max_sleep_time))

    logger.error(f'Request failed after {all_try_count} tries for {tag_type}.')
    return {}


def get_jpeg_base64(image: Image.Image) -> str:
    """
    Get the jpeg base64 of the image.

    Args:
        image (Image.Image): The image.

    Returns:
        str: The jpeg base64 of the image.
    """
    buffer = BytesIO()

    # Method 1: Simply discard alpha channel by converting to RGB
    # This is the simplest approach - PIL will handle the conversion
    if image.mode not in ('RGB', 'L'):
        image = image.convert('RGB')  # Convert other modes to RGB

    image.save(buffer, format='JPEG', quality=90)
    return b64encode(buffer.getvalue()).decode('utf-8')


def resize_image(image: Image.Image, max_size: int = 480) -> Image.Image:
    """
    Resize the image to the maximum size.
    If the image is smaller than the maximum size, return the original image.

    Args:
        image (Image.Image): The image.
        max_size (int): The maximum size.

    Returns:
        Image.Image: The resized image.
    """
    width, height = image.size
    if min(width, height) > max_size:
        resize_ratio = max_size / min(width, height)
        return image.resize((int(width * resize_ratio), int(height * resize_ratio)))
    return image
from .....api_key.api_keys import S3_ENVS
storage_options = {
    'access_key_id': S3_ENVS["AWS_ACCESS_KEY_ID"],
    'secret_access_key': S3_ENVS["AWS_SECRET_ACCESS_KEY"],
    'aws_endpoint': 'https://s3.bj.bcebos.com',
    'region': 'shanghai',
    'timeout': '600s'
}


def extract_key_frame_from_video_bytes(video_bytes: bytes, frame_index: int) -> Optional[bytes]:
    """从视频字节中提取关键帧"""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmpf:
        tmpf.write(video_bytes)
        tmp_path = tmpf.name

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        print(f"Warning: failed to open video for row_id={_rowid}")
        cap.release()
        os.remove(tmp_path)
        return None

    # 跳到指定帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ret, frame = cap.read()
    cap.release()
    os.remove(tmp_path)  # 删除临时文件

    if not ret or frame is None:
        print(f"Warning: failed to extract frame {frame_index} for row_id={_rowid}")
        key_frame = None
    else:
        key_frame = frame  # BGR 的 numpy 数组
    return key_frame

def add_columns_skip_existing(ds, tbl: pa.Table):
    existing = set(f.name for f in ds.schema)
    to_add_idx = [i for i, name in enumerate(tbl.column_names) if name not in existing]
    if not to_add_idx:
        print("All columns exist, Skipp")
        return
    # import pdb; pdb.set_trace()
    tbl_filtered = tbl.select(to_add_idx)
    print("Add column：", [tbl_filtered.field(i).name for i in range(len(to_add_idx))])
    ds.add_columns(tbl_filtered)

def check_lance_data(all_data):
    delete_idxs = []
    column_names_set = set(all_data[0].schema.names)
    for idx, table in enumerate(all_data):
        if table.num_rows == 0:
            print(f"Worker {self.worker_id}: Found empty lance data at index {idx}, marking for deletion.", flush=True)
            delete_idxs.append(idx)
        if 'tag_embedding_vclip' not in table.column_names:
            print(f"Worker {self.worker_id}: Missing 'tag_embedding_vclip' in lance data at index {idx}, marking for deletion.", flush=True)
            delete_idxs.append(idx)
        column_names_set &= set(table.schema.names)
    for index in sorted(delete_idxs, reverse=True):
        del all_data[index]
    final_columns = sorted(list(column_names_set))
    # import pdb; pdb.set_trace()
    reference_table = all_data[0]
    reference_fields = []
    for col_name in final_columns:
        # 获取第一个表中该列的完整定义（包括 Type 和 Metadata）
        field = reference_table.schema.field(col_name)
        reference_fields.append(field)
    target_schema = pa.schema(reference_fields)
    # --- 4. 强制对齐：筛选列 + 转换类型 ---
    for idx, table in enumerate(all_data):
        # 步骤 A: 筛选列并重排序 (Select)
        # 即使列名一样，如果顺序不同，这里也会修正顺序
        # 注意：先 select 减少列数，可以减少后续 cast 的开销
        try:
            table = table.select(final_columns)
            if table.schema.names != final_columns:
                print(f"Worker {self.worker_id}: 列顺序不匹配 index {idx}, 重新排序.", flush=True)
            all_data[idx] = table
        except KeyError:
            # 双重保险，理论上前面取了交集不会报错
            continue
        # 步骤 B: 强制类型转换 (Cast)
        # 如果类型已经是 float32/double 的区别，这一步会统一转成 target_schema 里的类型
        if table.schema != target_schema:
            try:
                # safe=False 允许 float64 -> float32 这种可能产生精度损失的转换
                # 如果你想保留 float64，确保 reference_table 是 float64 的那个
                table = table.cast(target_schema, safe=False)
                all_data[idx] = table
            except pa.lib.ArrowInvalid as e:
                print(f"Worker {self.worker_id}: 类型转换失败 index {idx}. Error: {e}")
                # 如果转换极其离谱（比如 string 转 int 失败），可能需要在这里把该数据删掉
                # 目前这里如果不处理，concat 时依然会挂
                pass 
    return all_data

def load_lance(path, storage_options):
    ds = lance.dataset(path, storage_options=storage_options)
    print(ds.count_rows())
    ds.schema
    not_required_cols = {"video_bytes"}
    required_cols = list(set(ds.schema.names) - set(not_required_cols))
    i = 0
    for batch in ds.to_batches(columns=list(required_cols), with_row_id=True):
        print(i)
        import pdb; pdb.set_trace()
        data = batch.to_pydict()
        i += 1
    table = ds.to_table(columns=list(required_cols))
    return table

if __name__ == '__main__':

    tar_path = 's3://video-train/lance/t2v_256p_pack_left/koala_20250824/20251231/188efa5b-b059-46e5-bee9-1deb79cbb8a6_1767159568.lance'
    tar_path = 's3://video-train/lance/t2v_256p_pack_left/movie_20251101/20260101/4df34d82-3e76-4e64-8392-03a6beed095a_1767259727.lance'
    tar_path = 's3://video-train/lance/t2v_256p_pack_left/movie_20251101/20260101/9054ac8b-3343-4f9b-9d0a-f37f022cb84b_1767262261.lance'
    tar_path = 's3://video-train/lance/t2v_256p_pack_left/movie_20250908/20260101/6c2a090e-0626-489e-8842-d6905094fd77_1767246274.lance'
    tar_path = 's3://video-train/lance/t2v_320p_epoch1_tuchong/tuchong_20260106/20260108/00e62b83-d1c2-4183-8ed3-b4321aabcaed_1767886992.lance'
    tar_path = 's3://video-train/lance/t2v_320p_epoch1_tuchong/tuchong_20260106/20260110/94ce9a52-f6ac-41cf-8052-53e41be1f14c_1767975412.lance'
    tar_path = 's3://video-train/lance/t2v_320p_epoch1_supp_1_lance_up/zhongguangtianze_20251211/00099b49-4ce2-43dc-babc-9084443ee4ae.lance'
    tar_path = 's3://video-train/lance/t2v_320p_epoch1_high_quality_v3adddata_add_lance_up/gonggao_20251026/7701f6ae-332e-462f-a49d-7a10782c6131.lance'
    tar_path = 's3://video-train/lance/t2v_320p_epoch1_high_quality_supp_1_2_lance_up/sports_20251224/39b80bbd-64b7-47ee-afaf-3937afbf6d7a.lance'
    tar_path = 's3://video-train/lance/t2v_320p_epoch1_high_quality_v3adddata_add_lance_up/gonggao_20251026/3082f733-f8dc-4c40-8e7a-667167f63dcc.lance'
    table1 = load_lance(tar_path, storage_options)
    # tar_path = 's3://video-train/lance/t2v_480p_epoch1_20251202_v3_add/koala_20250824/15dc3adc-88b7-4c66-914d-32563c1190ce.lance'
    # table2 = load_lance(tar_path, storage_options)

    # all_data = check_lance_data([table1, table2])
    # # import pdb; pdb.set_trace()
    # combined_table = pa.concat_tables(all_data)

    # def remove_other_list_schemas(original_schema, target_name="tag_embedding_vclip"):
    #     """
    #     清洗 Schema：
    #     1. 保留所有非 List 类型的普通列。
    #     2. 对于 List 类型的列，只保留名字为 target_name 的那一列，其余全删。
    #     """
    #     filtered_fields = []
        
    #     for field in original_schema:
    #         # 判断当前列是否为 List 类型（包含不定长 List、大容量 List 和定长 FixedSizeList）
    #         is_list_type = (pa.types.is_list(field.type) or 
    #                         pa.types.is_large_list(field.type) or 
    #                         pa.types.is_fixed_size_list(field.type))
            
    #         if is_list_type:
    #             # 如果是 List 类型，必须名字匹配才保留
    #             if field.name == target_name:
    #                 filtered_fields.append(field)
    #             else:
    #                 # 名字不匹配的 List，直接跳过（即删除）
    #                 pass
    #         else:
    #             # 如果不是 List 类型（比如 int, string），照常保留
    #             filtered_fields.append(field)
                
    #     return pa.schema(filtered_fields)

    # new_schema = remove_other_list_schemas(combined_table.schema, target_name="tag_embedding_vclip")
    # import pdb; pdb.set_trace()
    # # print(new_schema)
    # table = combined_table.select(sorted(list(new_schema.names)))
    # # import pdb; pdb.set_trace()
    # table = table.drop_null()

    # for batch in ds.to_batches(columns=list(required_cols), with_row_id=True):  # , with_row_id=True
    #     row_nums = batch.num_rows
    #     ds.schema
    #     # import pdb; pdb.set_trace()
    #     # import pdb; pdb.set_trace()
    #     for i in range(row_nums):
    #         # if i == 14:
    #         # import pdb; pdb.set_trace()
    #         try:
    #             _rowid = batch['_rowid'][i].as_py()
    #             # video_bytes = batch['video_bytes'][i].as_py()
    #             width = batch['width'][i].as_py()
    #             uuid = batch['uuid'][i].as_py()
    #             height = batch['height'][i].as_py()
    #             duration = batch['duration'][i].as_py()
    #             # existing_embedding = batch['tag_embedding_vclip'][i]
    #             print(uuid, _rowid, width, height, duration)
    #         except Exception as e:
    #             print(f"Error processing row {i}: {e}")
    #             continue
            
            # import pdb; pdb.set_trace()
            # if existing_embedding is not None and len(existing_embedding) > 0:
            #     # print(f"row_id: {_rowid}, existing embedding:")
            #     pass
            # else:
            #     print(f"row_id: {_rowid}, missing embedding")


    # existing_cols = {field.name for field in ds.schema}
    # required_cols = {"key_frame_tag_embedding_vclip"}
    # # if required_cols.issubset(existing_cols):
    # #     print(f"[Skip] {tar_path} already has all required columns, skipping.", flush=True)
    # #     skipped_count += 1
    # BATCH_SIZE = 10
    # _rowids=[]
    # all_embedding = []
    # for batch in ds.to_batches(columns=['video_bytes', 'high_quality_frame_index'], with_row_id=True, batch_size=BATCH_SIZE):
    #     row_nums = batch.num_rows
    #     key_frames = []
    #     for i in range(row_nums):
    #         _rowid = batch['_rowid'][i].as_py()
    #         frame_index = batch['high_quality_frame_index'][i].as_py()
    #         video_bytes = batch['video_bytes'][i].as_py()
    #         key_frame = extract_key_frame_from_video_bytes(video_bytes, frame_index)
    #         if key_frame is None:
    #             continue
    #         _rowids.append(_rowid)
    #         key_frame = cv2.cvtColor(key_frame, cv2.COLOR_BGR2RGB)
    #         pil_image = Image.fromarray(key_frame)
    #         pil_image = resize_image(pil_image, max_size=336)
    #         pil_image_base64 = get_jpeg_base64(pil_image)
    #         key_frames.append(pil_image_base64)
    #     batch_embedding = get_tag_return_batch(key_frames)
    #     all_embedding.extend(batch_embedding['embeddings'])
    # import pdb; pdb.set_trace()
    # emb_dim = len(all_embedding[0])
    # flat = np.asarray(all_embedding, dtype=np.float32).reshape(-1)
    # values = pa.array(flat, type=pa.float32())
    # embedding_col = pa.FixedSizeListArray.from_arrays(values, list_size=emb_dim)

    # tbl = pa.Table.from_arrays(
    #     [embedding_col],
    #     names=["key_frame_tag_embedding_vclip"]
    # )

    # add_columns_skip_existing(ds, tbl)
    
    # from .....api_key.api_keys import S3_ENVS
    # os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
    # os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
    # os.environ['OSS_ENDPOINT'] = S3_ENVS['OSS_ENDPOINT']
    # os.environ['ARROW_S3_ENDPOINT'] = 'https://s3.bj.bcebos.com'
    # os.environ['AWS_ENDPOINT_URL'] = 'https://s3.bj.bcebos.com'

    # from pyarrow import parquet as pq
    # import random
    # from collections import defaultdict
    # def load_cluster_and_sample(path, sample_num):
    #     try:
    #         with megfile.smart_open(path, 'rb') as f:
    #             table = pq.read_table(f)
    #             data = table.to_pylist()
    #             data = random.sample(data, sample_num)
    #             return data
    #     except Exception as e:
    #         print('Error loading cluster data from {}: {}'.format(path, str(e)))
    #         return []

    # resampled_path = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20251225_multi_frame_embedding_retrieval/resample/20251228/0.1B_resample_3000_per_cluster/label_0/resampled_classify.parquet'
    # resampled_data = load_cluster_and_sample(resampled_path, 10)
    # print('resampled_data len:', len(resampled_data))

    # def count_cluster_average_dover(paths_data):
    #     all_dover = 0
    #     processed_cnt = 0
    #     skipped_count = 0
    #     for path_data in paths_data:
    #         try:
    #             # print('Processing lance_path:', path_data['lance_path'], 'rowid:', path_data['rowid'])
    #             lance_path = path_data['lance_path']
    #             rowid = path_data['rowid']
    #             dataset = lance.dataset(lance_path)
    #             for batch in dataset.to_batches(columns=["tag_dover_score", "_rowid"]):
    #                 num_rows = batch.num_rows
    #                 for i in range(num_rows):
    #                     if batch['_rowid'][i].as_py() != rowid:
    #                         continue
    #                     else:
    #                         dover_score = batch['tag_dover_score'][i].as_py()
    #                         all_dover += dover_score
    #                         processed_cnt += 1
    #         except Exception as e:
    #             print(f"Error processing {lance_path} rowid {rowid}: {str(e)}")
    #             skipped_count += 1
    #             continue
    #     average_dover = all_dover / processed_cnt if processed_cnt > 0 else 0
    #     print(f"Processed: {processed_cnt}, Skipped: {skipped_count}, Average Dover: {average_dover}")
    #     return average_dover

    # average_dover = count_cluster_average_dover(resampled_data)
    # print('average_dover:', average_dover)

    # from datetime import datetime
    # end_time_str = '2026-01-04 11:28:08'
    # end_time = datetime.strptime(end_time_str, '%Y-%m-%d %H:%M:%S')
    # path = 's3://video-train/lance/t2v_480p_epoch1_20251202_v3/bilibiliAnime_20251026/a4b7be4d-35d1-4455-b919-7e934219ba10.lance'
    
    # ds = lance.dataset(path, storage_options=storage_options)
    # versions = ds.versions()
    # target_version = None
    # # import pdb; pdb.set_trace()
    # for v in reversed(versions):
    #     v_num = v['version']
    #     total_fragments = int(v['metadata']['total_fragments'])
    #     if total_fragments > 1:
    #         target_version = v_num
    #         break
    # if target_version is None:
    #     target_version = versions[-1]['version']

    # dataset = lance.dataset(path, version=target_version, storage_options=storage_options)
    # # rows_num = dataset.count_rows()
    # # if rows_num == 0:
    # #     print(f"Worker {self.worker_id}: Skipping {path}, dataset is empty.", flush=True)
    # #     return None
    # redis_info = {
    #         'redis_url': 'redis://redis.ojtbcgbersys.scs.bj.baidubce.com/10',
    #         'redis_password': 'hanxin_david',
    #         'max_pool_size': 100
    #     }
    from redis_client import RedisClient
    # redis_client = RedisClient(redis_info)
    
    # required_cols = ['_rowid', 'uuid']
    # table = dataset.to_table(columns=required_cols)
    # import pdb; pdb.set_trace()
    # rowid_uuid_map = {}
    # for i in range(len(table)):
    #     rowid = table['_rowid'][i].as_py()
    #     uuid = table['uuid'][i].as_py()
    #     rowid_uuid_map[rowid] = uuid
    # redis_client._redis_client.hset(path, mapping=rowid_uuid_map)
    # print('Finished setting redis for path:', path)
    # # import pdb; pdb.set_trace()

    
    # rowid_uuid_map = {}
    # for i in range(len(table)):
    #     rowid = table['_rowid'][i].as_py()
    #     uuid = table['uuid'][i].as_py()
    #     rowid_uuid_map[rowid] = uuid
    # redis_client._redis_client.hset(path, mapping=rowid_uuid_map)

    # old_redis_info = {
    #     'redis_url': 'redis://redis.ojtbcgbersys.scs.bj.baidubce.com/4',
    #     'redis_password': 'hanxin_david',
    #     'max_pool_size': 100
    # }
    # redis_client = RedisClient(old_redis_info)
    # # path = 's3://video-train/lance/t2v_480p_epoch1_20251202_v3/openhumanvid_20251113/1c0cb74d-7fdf-46c4-b369-d09c4beb7160.lance'
    # path = 's3://video-train/lance/t2v_480p_epoch1_20251202_v3/koala_multishot_20250824/c6f1e44a-5530-4bc1-9697-2724b34faee0.lance'
    # path = 's3://video-train/lance/t2v_480p_epoch1_20251202_v3_add/gonggao_20251026/ebc64128-2532-422c-9062-f7bb25df49f2.lance'
    # # rowid = redis_client._redis_client.lrange(path, 0, -1)
    # print(rowid)
    # map_redis_info = redis_info = {
    #     'redis_url': 'redis://redis.ojtbcgbersys.scs.bj.baidubce.com/22',
    #     'redis_password': 'hanxin_david',
    #     'max_pool_size': 100
    # }
    # from collections import defaultdict
    # redis_client = RedisClient(map_redis_info)
    # label_source_stats = defaultdict(dict)
    # path = 'label_40090'
    # values = redis_client._redis_client.lrange(path, 0, -1)
    # # import pdb; pdb.set_trace()
    # for v in values:
    #     s3, lance_path, rowid = v.split(':')
    #     source = lance_path.split('/')[4]
    #     label_source_stats[path][source] = label_source_stats[path].get(source, 0) + 1
    # import pdb; pdb.set_trace()
    # uuid = map_redis_client._redis_client.hgetall(path)
    # print(uuid)
    # import pdb; pdb.set_trace()
    # def scanner(redis, scan_count: int = 2000):
    #     results = []
    #     cursor = 0
    #     while True:
    #         cursor, keys = redis.scan(cursor=cursor, match="*", count=scan_count)
    #         if keys:
    #             results.extend(keys)
    #         if cursor == 0:
    #             break
    #     return results
    
    # results = scanner(map_redis_client._redis_client)
    # print('Total keys in redis:', len(results))
    

    # path = 's3://video-train/lance/t2v_480p_epoch1_20251202_v3/bilibiliAnime_20251026/a4b7be4d-35d1-4455-b919-7e934219ba10.lance'
    # old_rowid = redis_client._redis_client.lrange(path, 0, -1)

    # rowid_uuid_map = map_redis_client._redis_client.hgetall(path)
    # uuid_list = []
    # for rowid in old_rowid:
    #     uuid = rowid_uuid_map.get(rowid)
    #     uuid_list.append(uuid)
    # print('len old_rowid:', len(old_rowid))
    # print('len uuid_list:', len(uuid_list))
    # import pdb; pdb.set_trace()

    # ds = lance.dataset(path, storage_options=storage_options)
    # versions = ds.versions()
