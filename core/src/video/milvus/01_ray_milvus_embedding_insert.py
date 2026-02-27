import sys
import os
import tempfile
import megfile
from megfile import S3Path, s3_copy
from collections import defaultdict
import ray
import datetime
from typing import Dict, Any, Tuple, Optional, List
import json
import numpy as np
import logging
from typing import BinaryIO, cast
import shutil
from concurrent.futures import ThreadPoolExecutor
import time
import pyarrow.parquet as pq
import pyarrow as pa
from tqdm import tqdm
from ray.experimental import tqdm_ray
import random
import gc
import lance
from config import (
    MILVUS_HOST, MILVUS_PORT, MILVUS_USER, MILVUS_PASSWORD, DIM,
    COLLECTION_NAMES, PARTITIONS_PER_COLLECTION
)
logger = logging.getLogger(__name__)


@ray.remote
class ProgressReporter:
    """集中式进度报告器"""
    def __init__(self, total_tasks: int):
        self.total_tasks = total_tasks
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.processing_tasks = {}
        self.start_time = time.time()

    def report_start(self, task_id: str, tar_path_batch_size: int):
        """报告任务开始"""
        self.processing_tasks[task_id] = {
            'tar_path_batch_size': tar_path_batch_size,
            'start_time': time.time(),
            'status': 'processing'
        }
        return True
    
    def report_complete(self, task_id: str, success: bool, message: str):
        """报告任务完成"""
        if task_id in self.processing_tasks:
            task_info = self.processing_tasks[task_id]
            task_info['end_time'] = time.time()
            task_info['duration'] = task_info['end_time'] - task_info['start_time']
            task_info['status'] = 'completed' if success else 'failed'
            task_info['message'] = message
            
            if success:
                self.completed_tasks += 1
            else:
                self.failed_tasks += 1
                
            del self.processing_tasks[task_id]
        return True
    
    def get_progress(self):
        """获取当前进度"""
        elapsed_time = time.time() - self.start_time
        completed = self.completed_tasks + self.failed_tasks
        remaining = self.total_tasks - completed
        
        if completed > 0:
            avg_time = elapsed_time / completed
            eta = avg_time * remaining
        else:
            eta = 0
            
        return {
            'total': self.total_tasks,
            'completed': self.completed_tasks,
            'failed': self.failed_tasks,
            'processing': len(self.processing_tasks),
            'remaining': remaining,
            'elapsed_time': elapsed_time,
            'eta': eta,
            'progress_percentage': (completed / self.total_tasks * 100) if self.total_tasks > 0 else 0
        }
    
    def get_processing_tasks(self):
        """获取正在处理的任务列表"""
        return list(self.processing_tasks.values())


@ray.remote(num_cpus=1)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""

    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef):
        # ==== 一定要在这里 import，而不是在模块顶层 ====
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        from .....api_key.api_keys import S3_ENVS
        self.storage_options = {
            'access_key_id': S3_ENVS["AWS_ACCESS_KEY_ID"],
            'secret_access_key': S3_ENVS["AWS_SECRET_ACCESS_KEY"],
            'aws_endpoint': 'https://s3.bj.bcebos.com',
            'region': 'shanghai',
            'timeout': '600s'
        }
    
    def init_clollection(self, task_idx: int):
        from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
        # 1. 连接 Milvus
        print(
            f"[Worker {self.worker_id}] Connecting to Milvus "
            f"{MILVUS_HOST}:{MILVUS_PORT} alias={self.alias}",
            flush=True,
        )
        try:
            connections.connect(
                alias=self.alias,
                user=MILVUS_USER,
                host=MILVUS_HOST,
                password=MILVUS_PASSWORD,
                port=MILVUS_PORT,
            )
        except Exception as e:
            import traceback
            print(f"[Worker {self.worker_id}] connections.connect() FAILED: {e}", flush=True)
            traceback.print_exc()
            raise

        # 2. 立刻检查 alias 是否存在
        conns = connections.list_connections()
        # print(f"[Worker {self.worker_id}] list_connections() -> {conns}", flush=True)
        aliases = [name for name, _ in conns]
        if self.alias not in aliases:
            raise RuntimeError(
                f"[Worker {self.worker_id}] alias {self.alias} not in connections after connect()."
            )

        print(f"[Worker {self.worker_id}] Milvus connected as {self.alias}.", flush=True)

        # 3. 只拿 Collection，不负责创建（假设外部已创建）
        collection_name = COLLECTION_NAMES[task_idx % len(COLLECTION_NAMES)]
        print(f"[Worker {self.worker_id}] Using collection {collection_name}", flush=True)
        self.collection = Collection(
            name=collection_name,
            using=self.alias,
        )

    def close_connection(self):
        from pymilvus import connections
        connections.disconnect(self.alias)
        print(f"[Worker {self.worker_id}] Disconnected from Milvus alias {self.alias}", flush=True)

    def process_tar_file(self, task_id: str, task_idx: int, tar_path_batch: List[str]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id, len(tar_path_batch)))
            self.alias = task_id
            # 初始化 Collection
            start_time = time.time()
            processed_count = 0
            skipped_count = 0
            self.init_clollection(task_idx)
            
            bucket_data = defaultdict(list)
            for tar_path in tar_path_batch:
                try:
                    task_idx, tar_path = tar_path
                    ds = lance.dataset(tar_path, storage_options=self.storage_options)

                    existing_cols = {field.name for field in ds.schema}
                    required_cols = {"key_frame_tag_embedding_vclip", "width", "height", "duration"}
                    if not required_cols.issubset(existing_cols):
                        print(f"Skipping {tar_path}, missing required columns.", flush=True)
                        skipped_count += 1
                        continue
                    for batch in ds.to_batches(columns=list(required_cols), with_row_id=True):
                        data = batch.to_pydict()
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
                    processed_count += 1
                except Exception as e:
                    skipped_count += 1
                    print(f"Error reading {tar_path}: {e}", flush=True)
            try:
                # 批量插入数据到 Milvus
                data = [bucket_data['lance_path_row_id'], bucket_data['embedding'],
                    bucket_data['width'], bucket_data['height'], bucket_data['duration']]
                self.collection.insert(data)
                print(f"Worker {self.worker_id}: Inserted {len(bucket_data['lance_path_row_id'])} records from {tar_path}", flush=True)
            except Exception as e:
                print(f"Error inserting data from {tar_path}: {e}", flush=True)
            self.close_connection()
            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: Successfully processed {processed_count} parquet files, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")
            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message
        except Exception as e:
            logger.error(f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}", exc_info=True)
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message


@ray.remote
class TaskScheduler:
    """任务调度器，负责分配任务给空闲的 Worker"""
    
    def __init__(self, tasks: List[Tuple], num_workers: int):
        self.pending_tasks = list(tasks)
        self.num_workers = num_workers
        self.task_index = 0
        
    def get_next_task(self):
        """获取下一个待处理任务"""
        if self.task_index < len(self.pending_tasks):
            task = self.pending_tasks[self.task_index]
            task_id = f"task_{self.task_index}"
            self.task_index += 1
            return task_id, task
        return None, None


class ParallelStdTarConverter:
    """改进的并行 TAR 转换器，支持进度显示"""
    
    def __init__(self, 
                 tar_paths: List[str],
                 chunk_size: int = 10,
                 num_workers: int = None,
                 show_progress: bool = True):
        """
        初始化并行转换器
        
        Args:
            s3_input_dir_dict: 输入目录字典 {路径: 源标识}
            num_workers: 并行工作器数量
            show_progress: 是否显示进度条
        """
        self.num_workers = num_workers
        self.show_progress = show_progress
        self.tar_paths = tar_paths
        self.chunk_size = chunk_size
        logger.info(f"Initialized: {self.num_workers} workers, show_progress={self.show_progress}")
        logger.info(f"Total TAR path files: {len(self.tar_paths)}")

    def convert_with_progress(self):
        """使用改进的并行转换，带进度显示"""
        # 初始化 Ray
        if not ray.is_initialized():
            ray.init(
                dashboard_host='0.0.0.0',  # 允许外部访问 Dashboard
                include_dashboard=True,     # 确保启用 Dashboard
                _metrics_export_port=8090,  # Metrics 端口
                # local_mode=True
                log_to_driver=True,
                runtime_env={"env_vars": {"PYTHONUNBUFFERED": "1"}}
            )

        tar_paths_data = self.tar_paths
        all_tar_paths = []
        for tar_path in tar_paths_data:
            with megfile.smart_open(tar_path, 'r', encoding='utf-8') as f:
                tar_path_data = json.load(f)
                tar_path_data = [ (i, path) for i, path in enumerate(tar_path_data) ]
                all_tar_paths.extend(tar_path_data)
        # cut_index = int(len(all_tar_paths) * 0.5)
        # all_tar_paths = all_tar_paths[:cut_index]
        logger.info(f"Total {len(all_tar_paths)} parquet files to process.")
        # import pdb; pdb.set_trace()
        # 准备任务列表
        tasks = all_tar_paths
        random.seed(42)
        random.shuffle(tasks)
        tasks = [(tasks[i:i + self.chunk_size]) for i in range(0, len(tasks), self.chunk_size)]
        tasks = [ (idx, batch) for idx, batch in enumerate(tasks) ]
        tasks = tasks[:150000]
        total_tasks = len(tasks)
        logger.info(f'Total tasks (batches of {self.chunk_size}): {total_tasks}')

        # 创建进度报告器
        progress_reporter = ProgressReporter.remote(total_tasks)
        
        # 创建任务调度器
        task_scheduler = TaskScheduler.remote(tasks, self.num_workers)
        
        # 创建处理器 Actors
        processors = [TarProcessor.remote(i, progress_reporter) for i in range(self.num_workers)]
        
        # 使用动态任务分配
        futures = []
        active_tasks = {}

        # 初始分配任务
        for processor in processors:
            task_id, task = ray.get(task_scheduler.get_next_task.remote())
            if task:
                future = processor.process_tar_file.remote(task_id, *task)
                futures.append(future)
                active_tasks[future] = (processor, task_id)

        # 进度条设置
        if self.show_progress:
            pbar = tqdm(total=total_tasks, desc="Processing TAR files")
        
        completed_count = 0
        results = []
        
        # 处理任务完成和分配新任务
        while futures:
            # 等待任何一个任务完成
            ready_futures, futures = ray.wait(futures, num_returns=1)
            
            for future in ready_futures:
                # 获取结果
                success, message = ray.get(future)
                results.append((success, message))
                
                # 更新进度条
                if self.show_progress:
                    pbar.update(1)
                    progress = ray.get(progress_reporter.get_progress.remote())
                    pbar.set_postfix({
                        'Success': progress['completed'],
                        'Failed': progress['failed'],
                        'Processing': progress['processing'],
                        'ETA': f"{progress['eta']:.1f}s"
                    })
                
                completed_count += 1
                
                # 记录结果
                if success:
                    logger.info(message)
                else:
                    logger.error(message)
                
                # 为该 Worker 分配新任
                processor, _ = active_tasks[future]
                del active_tasks[future]
                
                task_id, task = ray.get(task_scheduler.get_next_task.remote())
                if task:
                    new_future = processor.process_tar_file.remote(task_id, *task)
                    futures.append(new_future)
                    active_tasks[new_future] = (processor, task_id)
        
        if self.show_progress:
            pbar.close()
        
        # 最终统计
        final_progress = ray.get(progress_reporter.get_progress.remote())
        logger.info(f"Conversion completed: {final_progress['completed']} succeeded, "
                   f"{final_progress['failed']} failed, "
                   f"Total time: {final_progress['elapsed_time']:.2f}s")
        
        # 清理
        ray.shutdown()
        
        return results
    
    def convert(self, method='progress'):
        """
        执行转换
        
        Args:
            method: 'progress' 使用自定义进度跟踪, 'ray_tqdm' 使用 Ray 内置 tqdm
        """
        start_time = time.time()
        
        if method == 'progress':
            logger.info("Using custom progress tracking")
            results = self.convert_with_progress()
        else:
            # 回退到原始方法
            logger.info("Using original method")
            self.convert_with_actors()
            return
        
        elapsed_time = time.time() - start_time
        logger.info(f"Total conversion time: {elapsed_time:.2f} seconds")
        
        return results


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.ERROR,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
        force=True,
    )

    root_dir = '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths'
    dir_1 = '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths/t2v_480p_epoch1_20251202_v3'
    dir_2 = '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths/t2v_480p_epoch1_20251202_v3_add'

    tar_paths = [
        '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths/animation_20251206_tar_list.json',
        '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths/opensource_20251129_tar_list.json',
        '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths/xinpianchang_20251205_tar_list.json',
        '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths/zhengshuzhineng_20251211_tar_list.json',
        '/pfs/chenqianli/video_similarity_dedup/output/scan_tar_paths/zhongguangtianze_20251211_tar_list.json',
    ] + [
        f'{dir_1}/{name}' for name in os.listdir(dir_1)
    ] + [
        f'{dir_2}/{name}' for name in os.listdir(dir_2)
    ]

    print('total dir num:', len(tar_paths))
    for source_dir in tar_paths:
        print(source_dir)

    converter = ParallelStdTarConverter(
        tar_paths=tar_paths,
        num_workers=60,
        chunk_size=10,
        show_progress=True,  # 开启进度显示
    )
    # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    converter.convert(method='progress')