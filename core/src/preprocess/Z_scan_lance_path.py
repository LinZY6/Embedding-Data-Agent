
import os
import json
import megfile
from megfile import S3Path
import multiprocessing
from functools import partial

from .....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT'] = S3_ENVS['OSS_ENDPOINT']


def scan_restore_tar_paths(input_tuple):
    output_dir, source_dir = input_tuple
    print(f'Scanning tar paths in {source_dir}...')
    save_path = f'{output_dir}_lance_list.json'
    if os.path.exists(save_path):
        print(f'{save_path} already exists, skipping...')
        return
    if source_dir.endswith('/'):
        source_dir = source_dir[:-1]
    all_paths = megfile.smart_glob(f"{source_dir}/**/*.lance")  # 递归匹配
    paths = [
        p for p in all_paths
        if "/data/" not in p  # 注意：Windows 本地路径可能需要用 os.sep 判断
    ]

    print('Total lance files found:', len(paths))
    if len(paths) == 0:
        print(f'No lance files found in {source_dir}, skipping saving.')
        return
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with megfile.smart_open(save_path, 'w') as f:
        json.dump(paths, f)
    print(f'Saved lance paths from {source_dir} to {save_path}')

if __name__ == '__main__':
    restore_root_dir = [
        # 's3://video-train/lance/t2v_256p_epoch2_supp_1',
        # 's3://video-train/lance/t2v_480p_epoch1_20251202_v3',
        # 's3://video-train/lance/t2v_480p_epoch1_20251202_v3_add',
        # 's3://video-train/lance/t2v_256p_pack_left',
        # 's3://video-train/lance/t2v_320p_epoch1_tuchong/tuchong_20260106'
        's3://video-train/lance/t2v_320p_epoch1_retrieval_supp_1_2_lance_up',
        # 's3://video-train/lance/t2v_320p_epoch1_retrieval_v3data_add_lance_up',
        # 's3://video-train/lance/t2v_320p_epoch1_retrieval_v3adddata_add_lance_up',
        # 's3://video-train/lance/t2v_320p_epoch1_supp_1_lance_up',
        # 's3://video-train/lance/t2v_320p_epoch1_supp_2_lance_up',
        # 's3://video-train/lance/t2v_320p_epoch1_v3data_add_lance_up',
        # 's3://video-train/lance/t2v_320p_epoch1_v3adddata_add_lance_up',
    ]

    output_dir = '/pfs/chenqianli/embedding_retrieval/output/scan_tar_paths/embedding_retrieval/t2v_480p_rebalance/'

    output_dir_list, source_dir_list = [], []
    for root_dir in restore_root_dir:
        dir_name = root_dir.split('/')[-1]
        sub_dir_list = megfile.s3_listdir(root_dir)
        for sub_dir in sub_dir_list:
            # print(sub_dir)
            source_dir_list.append(f'{root_dir}/{sub_dir}')
            output_dir_list.append(f'{output_dir}/{dir_name}/{sub_dir}')
    print('total dir num:', len(source_dir_list))

    for source_dir in source_dir_list:
        print(source_dir)

    print('start scanning')

    os.makedirs(output_dir, exist_ok=True)
    processor_num = multiprocessing.cpu_count()
    with multiprocessing.Pool(processor_num) as pool:
        list(pool.imap_unordered(scan_restore_tar_paths,
                                 zip(output_dir_list, source_dir_list),
                                 chunksize=1))
    print('Scan complete')