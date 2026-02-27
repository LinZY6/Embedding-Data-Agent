

import json
import tarfile
import os
from collections import defaultdict
import numpy as np
from tqdm import tqdm
import pyarrow.parquet as pq
import multiprocessing
import megfile
from megfile import S3Path

from .....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT'] = S3_ENVS['OSS_ENDPOINT']

def worker(input_tuple):
    src, dst = input_tuple
    megfile.smart_copy(src, dst)
    print(f"Copied {src} to {dst}", flush=True)

def mp_copy_data(source_list, dest_list):
    import multiprocessing

    input_group = [(s, d) for s, d in zip(source_list, dest_list)]
    processes = []
    num_processes = 61  # Number of parallel processes
    with multiprocessing.Pool(processes=num_processes) as pool:
        results = list(tqdm(
            pool.imap_unordered(worker, input_group),
            total=len(input_group),
            desc="Downloading",
            unit="item"
        ))

if __name__ == '__main__':
    source_dir = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20251225_embedding_retrieval'
    dest_dir = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20251225_key_frame_embedding_retrieval'

    source_list = megfile.smart_glob(f"{source_dir}/**/*.parquet")
    dest_list = [path.replace(source_dir, dest_dir) for path in source_list]

    print(f'Total files to copy: {len(source_list)}', flush=True)
    # import pdb; pdb.set_trace()
    mp_copy_data(source_list, dest_list)