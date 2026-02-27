import sys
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
import time
import pyarrow.parquet as pq
import pyarrow as pa
from tqdm import tqdm
from PIL import Image
import joblib
import lance
import tempfile
import os
import megfile
from pathlib import Path
import concurrent
import traceback
import torch
import io
import random
import gc
from redis_client import RedisClient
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

    def report_start(self, task_id: str):
        """报告任务开始"""
        self.processing_tasks[task_id] = {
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


@ray.remote(num_cpus=1, num_gpus=0)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""
    
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, output_dir: str, redis_info: dict):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.output_dir = output_dir
        self.redis_client = RedisClient(redis_info)

    def process_tar_file(self, task_id: str, task_info: Dict | List, source: str) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id))
            task_idx, paths = task_info
            start_time = time.time()
            processed_count, skipped_count = 0, 0
            data_num = 0
            label_source_stats = defaultdict(dict)
            for path in paths:
                try:
                    # values = self.redis_client._redis_client.smembers(path)
                    values = self.redis_client._redis_client.lrange(path, 0, -1)
                    # print(f"Processing path: {path}, num of values: {len(values)}")
                    for v in values:
                        s3, lance_path, rowid = v.split(':')
                        source = lance_path.split('/')[4]
                        label_source_stats[path][source] = label_source_stats[path].get(source, 0) + 1
                    num = len(values)
                    data_num += num
                    if num:
                        processed_count += 1
                    else:
                        skipped_count += 1
                except Exception as e:
                    skipped_count += 1

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: task_id {task_id} Successfully save {data_num} images embedding, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message, processed_count, data_num, label_source_stats

        except Exception as e:
            logging.exception("发生异常")
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, processed_count, data_num, label_source_stats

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
                 redis_info: dict,
                 output_dir: str,
                 json_paths: str,
                 batch_size: int,
                 num_workers: int = None,
                 show_progress: bool = True):
        """
        初始化并行转换器
        
        Args:
            s3_input_dir_dict: 输入目录字典 {路径: 源标识}
            num_workers: 并行工作器数量
            show_progress: 是否显示进度条
        """
        self.num_workers = num_workers or min(os.cpu_count(), 32)
        self.show_progress = show_progress
        self.json_paths = json_paths
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.redis_info = redis_info
        logger.info(f"num_workers : {self.num_workers}")
        logger.info(f"json_paths : {self.json_paths}")
        logger.info(f"show_progress : {self.show_progress}")
        logger.info(f"output_dir : {self.output_dir}")
        logger.info(f"batch_size : {self.batch_size}")

    def convert_with_progress(self):
        """使用改进的并行转换，带进度显示"""
        # 初始化 Ray
        if not ray.is_initialized():
            from .....api_key.api_keys import S3_ENVS
            ray.init(
                dashboard_host='0.0.0.0',  # 允许外部访问 Dashboard
                include_dashboard=True,     # 确保启用 Dashboard
                _metrics_export_port=8090,  # Metrics 端口
                # local_mode=True,
                log_to_driver=True,
                runtime_env={"env_vars": {
                    "PYTHONUNBUFFERED"      : "1",
                    "AWS_ACCESS_KEY_ID"     : S3_ENVS["AWS_ACCESS_KEY_ID"],
                    "AWS_SECRET_ACCESS_KEY" : S3_ENVS["AWS_SECRET_ACCESS_KEY"],
                    "OSS_ENDPOINT"          : 'https://s3.bj.bcebos.com',
                    "ARROW_S3_ENDPOINT"     : 'https://s3.bj.bcebos.com',
                    "AWS_ENDPOINT_URL"      : 'https://s3.bj.bcebos.com',
                }}
            )

        # tar_paths_data = self.json_paths
        # all_tar_paths = []
        # for tar_path in tar_paths_data:
        #     with megfile.smart_open(tar_path, 'r', encoding='utf-8') as f:
        #         tar_path_data = json.load(f)
        #         all_tar_paths.extend(tar_path_data)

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

        # redis_client = RedisClient(self.redis_info)
        # all_tar_paths = scanner(redis_client._redis_client)
        
        all_tar_paths = [f"label_{i}" for i in range(100000)]  # 示例数据，替换为实际 TAR 文件路径列表

        logger.info(f"Total {len(all_tar_paths)} parquet files to process.")
        # import pdb; pdb.set_trace()
        # 准备任务列表
        tasks = all_tar_paths
        random.seed(42)
        random.shuffle(tasks)
        tasks = [(tasks[i:i + self.batch_size]) for i in range(0, len(tasks), self.batch_size)]
        tasks = [(idx, batch) for idx, batch in enumerate(tasks) ]
        total_tasks = len(tasks)
        logger.info(f'Total tasks (batches of {self.batch_size}): {total_tasks}')
        results = self.task_management(tasks, save_dir=self.output_dir, source='lance')
        ray.shutdown()
        return results

    def task_management(self, tasks_info, save_dir, source='lance'):
        total_tasks = len(tasks_info)
        progress_reporter = ProgressReporter.remote(total_tasks)

        # 任务序列：tasks_info 已经是 [(...task...), ...]
        tasks = list(tasks_info)

        # 任务下标
        next_task_idx = 0

        # 当前正在运行的 {future: (actor, task_id)}
        running = {}

        # 进度条
        if self.show_progress:
            pbar = tqdm(total=total_tasks, desc="Processing TAR files")

        results = []

        # 主循环：直到所有任务都启动且全部完成
        while next_task_idx < total_tasks or running:
            # 尽量启动新任务，直到并发数达到 self.num_workers
            while next_task_idx < total_tasks and len(running) < self.num_workers:
                task = tasks[next_task_idx]
                task_id = f"task_{next_task_idx}"
                next_task_idx += 1

                # 为这个任务创建一个新的 actor（高内存安全：任务结束后 actor 生命周期结束）
                processor = TarProcessor.remote(next_task_idx, progress_reporter, save_dir, self.redis_info)
                future = processor.process_tar_file.remote(task_id, task, source)
                running[future] = (processor, task_id)

            if not running:
                # 没有在跑的任务且没有剩余任务，跳出
                break

            # 等待任意一个任务完成
            ready_futures, _ = ray.wait(list(running.keys()), num_returns=1)
            if not ready_futures:
                continue

            for future in ready_futures:
                processor, task_id = running.pop(future)

                # 获取结果
                success, message, processed_count, data_num, label_source_stats = ray.get(future)
                results.append((success, message, processed_count, data_num, label_source_stats))

                # 更新进度
                if self.show_progress:
                    pbar.update(1)
                    progress = ray.get(progress_reporter.get_progress.remote())
                    pbar.set_postfix({
                        'Success': progress['completed'],
                        'Failed': progress['failed'],
                        'Processing': progress['processing'],
                        'ETA': f"{progress['eta']:.1f}s"
                    })

                if success:
                    logger.info(message)
                else:
                    logger.error(message)

                # 不再复用 processor，这里让引用消失，Ray 后台会清理 actor
                del processor

        if self.show_progress:
            pbar.close()

        # 最终统计
        final_progress = ray.get(progress_reporter.get_progress.remote())
        logger.info(
            f"Conversion completed: {final_progress['completed']} succeeded, "
            f"{final_progress['failed']} failed, "
            f"Total time: {final_progress['elapsed_time']:.2f}s"
        )
        return results

    def convert(self, method='progress'):
        """
        执行转换
        
        Args:
            method: 'progress' 使用自定义进度跟踪, 'ray_tqdm' 使用 Ray 内置 tqdm
        """
        start_time = time.time()
        
        logger.info("Using custom progress tracking")
        results = self.convert_with_progress()
        all_processed_count = [res[2] for res in results if res[0]]
        all_data_num = [res[3] for res in results if res[0]]
        total_processed_count = sum(all_processed_count)
        total_data_num = sum(all_data_num)
        logger.info(f"Total successfully processed tasks: {total_processed_count}, Total data items processed: {total_data_num}")
        
        all_label_source_stats = defaultdict(lambda: defaultdict(int))
        for res in results:
            if res[0]:
                label_source_stats = res[4]
                for label, source_dict in label_source_stats.items():
                    for source, count in source_dict.items():
                        all_label_source_stats[label][source] += count

        output_dir = '/pfs/chenqianli/embedding_retrieval/output/big_rowid_resampled_status'
        with megfile.smart_open(f"{output_dir}/label_source_stats.json", 'w', encoding='utf-8') as f:
            json.dump(all_label_source_stats, f, indent=2)

        elapsed_time = time.time() - start_time
        logger.info(f"Total conversion time: {elapsed_time:.2f} seconds")

        return results


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )

    redis_info = {
        'redis_url': 'redis://redis.ojtbcgbersys.scs.bj.baidubce.com/22',
        'redis_password': 'hanxin_david',
        'max_pool_size': 100
    }
    # 创建并行转换器
    batch_size = 1000 # 10000
    task_name = '20251225_key_frame_embedding_retrieval'
    DATE='20260106'
    OUTPUT_DIR = f's3://multimodal2025-processed/cql_process/embedding_retrieval/{task_name}/video_embedding/{DATE}'
    converter = ParallelStdTarConverter(
        redis_info=redis_info,
        output_dir=OUTPUT_DIR,
        json_paths={},
        batch_size=batch_size,
        num_workers=18 * 61, # 18 * 61
        show_progress=True,  # 开启进度显示
    )
    # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    converter.convert(method='progress')