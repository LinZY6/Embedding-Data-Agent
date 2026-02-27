
import os
import json
import megfile
from megfile import S3Path
import multiprocessing
from functools import partial

from ....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT'] = S3_ENVS['OSS_ENDPOINT']


def scan_restore_tar_paths(output_dir, source_dir):
    print(f'Scanning tar paths in {source_dir}...')
    save_path = f'{output_dir}/{source_dir.split("/")[-1]}_tar_list.json'
    if os.path.exists(save_path):
        print(f'{save_path} already exists, skipping...')
        return
    if source_dir.endswith('/'):
        source_dir = source_dir[:-1]
    tar_paths = megfile.smart_glob(f"{source_dir}/**/*.parquet")  # 递归匹配
    print('Total tar files found:', len(tar_paths))
    if len(tar_paths) == 0:
        print(f'No tar files found in {source_dir}, skipping saving.')
        return
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with megfile.smart_open(save_path, 'w') as f:
        json.dump(tar_paths, f)
    print(f'Saved tar paths from {source_dir} to {save_path}')

from core.my_class.auto_woker import Auto_Worker
def main(auto_data_worker: Auto_Worker, dry_run = True):
    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    bos_path    = auto_data_worker.bos_path
    my_logger   = auto_data_worker.logger

    source_dir_list = [f'{s3_path}/{task_name}/video_embedding/{version}']
    print('start scanning')
    output_dir = f'{bos_path}/output/scan_tar_paths/embedding_retrieval_tar_list/{task_name}/video_embedding/{version}'

    if my_logger:
        my_logger.info('提取数据tar_list'+'-'*50)
        my_logger.info(f'embedding 路径')
        for item in source_dir_list:
            my_logger.info(f'- {item}')
        my_logger.info(f'embedding_list 路径')
        my_logger.info(f'- {output_dir}')
    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)
        porocessor_num = multiprocessing.cpu_count()
        with multiprocessing.Pool(porocessor_num) as pool:
            list(pool.imap_unordered(partial(scan_restore_tar_paths, output_dir), source_dir_list))
        print('Scan complete')
    if my_logger:
        for source_dir in source_dir_list:
            save_path = f'{output_dir}/{source_dir.split("/")[-1]}_tar_list.json'
            if os.path.exists(save_path):
                my_logger.info(f'--- [SUCCESS] {save_path}')
            else:
                my_logger.info(f'--- [MISSING] {save_path}')
        my_logger.info('提取数据tar_list结束'+'-'*46+'\n')
    auto_data_worker.embedding_data_list = [output_dir]
    return True, output_dir

if __name__ == '__main__':
    main()