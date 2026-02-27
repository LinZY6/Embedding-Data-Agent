import json
import os
import megfile
from megfile import S3Path
import random
from tqdm import tqdm
import numpy as np
import queue
import tarfile
from PIL import Image
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
import multiprocessing
import lance
import copy


from .....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID']     = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT']          = S3_ENVS['OSS_ENDPOINT']
os.environ['ARROW_S3_ENDPOINT'] = 'https://s3.bj.bcebos.com'
os.environ['AWS_ENDPOINT_URL'] = 'https://s3.bj.bcebos.com'

def sampled_redup_list(redup_json_path: str, sample_size: int = 10):
    try:
        with megfile.smart_open(redup_json_path, 'r', encoding='utf-8') as f:
            redup_list = json.load(f)
            # 从字典采样指定数量的key
            # sample_keys = random.sample(redup_list, min(len(redup_list.keys()), sample_size))
            # 得到样本：key-value对
            return random.sample(redup_list, min(len(redup_list), sample_size))
    except Exception as e:
        print(f"Error loading redup list from {redup_json_path}: {str(e)}", flush=True)
        return []

def group_by_lance_path(redup_list):
    lance_group = defaultdict(list)
    for redup_info in redup_list:
        for idx, image_info in redup_info:
            lance_path = image_info['lance_path']
            _rowid = image_info['uuid']
            lance_group[lance_path].append(_rowid)
    return lance_group

def load_image_and_embedding(input_tuple):
    part_lance_group = defaultdict(dict)
    lance_paths, lance_group = input_tuple
    for lance_path in lance_paths:
        name_images = set(lance_group[lance_path])
        videos_row_id = []
        for name in name_images:
            _rowid = name
            videos_row_id.append(_rowid)
        # print('videos_row_id:', videos_row_id, flush=True)
        # print(f"Loading lance from {lance_path} with {len(videos_id)} videos.", flush=True)
        dataset = lance.dataset(lance_path)
        for batch in dataset.to_batches(columns=["video_bytes", "tag_embedding_vclip", "uuid"]):
            df = batch.to_pandas()
            for i in range(len(df)):
                if df.iloc[i]['uuid'] not in videos_row_id:
                    continue
                embedding = df.iloc[i]['tag_embedding_vclip'].copy()
                video_bytes = df.iloc[i]['video_bytes']
                _rowid = df.iloc[i]['uuid']
                part_lance_group[lance_path][_rowid] = {"embedding": embedding, "video_bytes": video_bytes}
    return part_lance_group

def update_image_and_embedding_from_lance(tar_group, processes_num=100):
    tar_paths = list(tar_group.keys())
    new_tar_group = defaultdict(dict)
    batch_tar_paths = np.array_split(tar_paths, processes_num)
    batch_tar_paths = [(list(batch), tar_group) for batch in batch_tar_paths if len(batch) > 0]
    with multiprocessing.Pool(processes=processes_num) as pool:
        results = list(tqdm(
            pool.imap_unordered(load_image_and_embedding, batch_tar_paths),
            total=len(batch_tar_paths),
            desc="Downloading",
            unit="item"
        ))
        for part_lance_group in results:
            for lance_path, name_image in part_lance_group.items():
                for name, data in name_image.items():
                    new_tar_group[lance_path][name] = data
    return new_tar_group

def save_group_data(redup_group, tar_group, save_dir):
    for group_idx, redup_info in enumerate(redup_group):
        redup_paths = []
        embedding_list = []
        paths_list = []
        video_list = []
        group_save_dir = os.path.join(save_dir, f'group_{group_idx}')
        # group_save_dir = save_dir
        os.makedirs(group_save_dir, exist_ok=True)
        if not redup_info or len(redup_info) < 2:
            print(f"Warning: redup_info for group {group_idx} is empty or has less than 2 items, skipping...", flush=True)
            continue
        for video_idx, (idx, video_info) in enumerate(redup_info):
            lance_path = video_info['lance_path']
            video_name = video_info['uuid']
            if lance_path in tar_group and video_name in tar_group[lance_path]:
                video_bytes = tar_group[lance_path][video_name].get('video_bytes', None)
                embedding = tar_group[lance_path][video_name].get('embedding', None)
                if video_bytes is None:
                    print(f"Warning: Missing video for {video_name} in {lance_path}", flush=True)
                    continue
                with megfile.smart_open(os.path.join(group_save_dir, f'{video_idx}_{video_name}.mp4'), 'wb') as f:
                    f.write(video_bytes)
                if embedding is None:
                    print(f"Warning: Missing embedding for {video_name} in {lance_path}", flush=True)
                    continue
                embedding_list.append(embedding)
                video_list.append(video_name)
                paths_list.append(f'{lance_path}/{video_name}')
            else:
                print(f"Warning: Missing data for {video_name} in {lance_path}", flush=True)
        if len(embedding_list) > 1:
            similarity_matrix = cosine_similarity(embedding_list)
            df = pd.DataFrame(similarity_matrix, index=video_list, columns=video_list)
            df.to_csv(os.path.join(group_save_dir, 'video_similarity.csv'), encoding='utf-8-sig')
        if len(paths_list) > 0:
            with megfile.smart_open(os.path.join(group_save_dir, 'video_paths.txt'), 'w', encoding='utf-8') as f:
                for path in paths_list:
                    f.write(f"{path}\n")

def sample_and_save_redup_images(threshold_dir, sample_label_size, sample_group_size, save_dir, processes_num=100):
    all_redup_labels_paths = [(label_idx, f'{threshold_dir}/label_{label_idx}/redup_data.json') for label_idx in range(10_000)]
    print(f"Loaded total {len(all_redup_labels_paths)} reduplicative labels.", flush=True)
    sampled_redup_labels = random.sample(all_redup_labels_paths, min(len(all_redup_labels_paths), sample_label_size))
    for idx, (label_idx, label_redup_paths) in enumerate(sampled_redup_labels):
        print(label_idx, label_redup_paths)
        print(f"Processing {idx}/{sample_label_size}, path {label_redup_paths}.", flush=True)
        save_label_dir = os.path.join(save_dir, f'label_{label_idx}')
        # if os.path.exists(save_label_dir):
        #     print(f"Label directory {save_label_dir} already exists, skipping...", flush=True)
        #     continue

        redup_group = sampled_redup_list(label_redup_paths, sample_size=sample_group_size)
        print(f"Loaded {len(redup_group)} reduplicative groups.", flush=True)

        lance_group = group_by_lance_path(redup_group)
        print(f"Grouped into {len(lance_group)} lance files.", flush=True)

        lance_group = update_image_and_embedding_from_lance(lance_group, processes_num=processes_num)
        # print("Updated images and embeddings from lance files.", flush=True)
        save_group_data(redup_group, lance_group, save_dir=save_label_dir)
        # print("Saved reduplicative images and similarity data.", flush=True)

if __name__ == "__main__":
    print("Starting to load redup list from S3...", flush=True)
    task_name = '20251225_multi_frame_embedding_retrieval'
    # task_name = '20251225_key_frame_embedding_retrieval'
    task_name = '20260113_multi_frame_embedding_retrieval'
    DATE='20260113'
    save_dir = f'/pfs/chenqianli/embedding_retrieval/output/video/{task_name}/video_similarity_dedup_v9'
    root_dir = f's3://multimodal2025-processed/cql_process/embedding_retrieval/{task_name}/redup_threshold/{DATE}_v2'
    threshold_list = ['0.98']
    random.seed(43)
    for threshold in threshold_list:
        print(f"Processing threshold: {threshold}", flush=True)
        threshold_dir = f'{root_dir}/redup_threshold-{threshold}'
        threshold_save_dir = f'{save_dir}/threshold_{threshold}'
        sample_and_save_redup_images(threshold_dir, sample_label_size=5, sample_group_size=5, save_dir=threshold_save_dir, processes_num=50)
    print("All done!", flush=True)