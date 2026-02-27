import sys
import os
import tempfile
import megfile
from megfile import S3Path, s3_copy, s3_listdir, s3_isdir, s3_move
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
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
import random
import gc
from utils import get_batch_task_data, list_s3_files
# import sys
# sys.path.append('/pfs/chenqianli/embedding_retrieval/src/video/common/')
import csv
from redis_client import RedisClient

logger = logging.getLogger(__name__)

from .....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT'] = S3_ENVS['OSS_ENDPOINT']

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

def select_best_image(group):
    max_index = -1
    best_resolution = 0
    for i, item in enumerate(group):
        path, rowid, width, height, duration = item['lance_path'], item['rowid'], item['width'], item['height'], item.get('duration', 0)
        resolution = int(width) * int(height)
        if resolution > best_resolution:
            best_resolution = resolution
            max_index = i
    return max_index

@ray.remote(num_cpus=1)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""
    
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, dedup_file_path : str):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.dedup_file_path = dedup_file_path
        redis_info = {
            'redis_url': 'redis://redis.socbxhayspfy.scs.bj.baidubce.com/52',
            'redis_password': 'hanxin_david',
            'max_pool_size': 100
        }
        self.redis_client = RedisClient(redis_info)

    def process_tar_file(self, task_id: str, tasks_info: List[int]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始
            ray.get(self.progress_reporter.report_start.remote(task_id))
            start_time = time.time()
            processed_count, skipped_count = 0, 0
            all_data = []
            all_data_count = 0
            group_count = 0
            target_source = 't2v_256p_epoch2_supp_2_new'
            stats_big_rowid_labels = defaultdict(list)
            for task in tasks_info:
                label_id = task[0]
                try:
                    path = f'{self.dedup_file_path}/label_{label_id}/resampled_classify.parquet'
                    if S3Path(path).exists() is False:
                        logging.warning(f"Worker {self.worker_id}: File {path} does not exist. Skipping label_id {label_id}.")
                        skipped_count += 1
                        continue
                    with megfile.smart_open(path, 'rb') as f:
                        table = pq.read_table(f)
                        data = table.to_pylist()
                        data = [item for item in data if target_source in item['lance_path']]
                        for item in data:
                            if item['rowid'] >= 400000:
                                stats_big_rowid_labels[item["lance_path"]].append(item["rowid"])
                        all_data.extend(data)
                        all_data_count += len(data)
                    processed_count += 1
                except Exception as e:
                    logging.exception(f"Worker {self.worker_id}: Error processing label_id {label_id}: {str(e)}")
                    skipped_count += 1
                    continue
            path_data = defaultdict(list)
            for item in all_data:
                path, rowid = item['lance_path'], item['rowid']
                if rowid < 400000:
                    continue
                path_data[path].append(rowid)
            for path, rowids in stats_big_rowid_labels.items():
                # self.redis_client._lpop(path)
                self.redis_client._rpush(path, rowids)

            deleted_count = sum([len(rowids) for rowids in stats_big_rowid_labels.values()])
            del all_data
            del stats_big_rowid_labels
            gc.collect()

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: Successfully upload, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message, deleted_count, all_data_count, group_count

        except Exception as e:
            # logging.exception(f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}")
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, 0, 0, 0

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
                 dedup_file_path: str,
                 n_clusters: int,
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
        self.dedup_file_path = dedup_file_path
        self.n_clusters = n_clusters
        logger.info(f"Initialized: {self.num_workers} workers, show_progress={self.show_progress}")
        logger.info(f"dedup_file_path : {self.dedup_file_path}")
        logger.info(f"n_clusters : {self.n_clusters}")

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

        # deduped_and_resample_stats_path = '/pfs/chenqianli/embedding_retrieval/output/stats/deduped_and_resample_stats.csv'
        # with megfile.smart_open(deduped_and_resample_stats_path, 'r') as f:
        #     reader = csv.DictReader(f)
        #     deduped_data = {}
        #     for row in reader:
        #         deduped_data[row['label']] = row

        tasks = [(i,) for i in range(self.n_clusters)]
        # tasks = []
        # for i in range(self.n_clusters):
        #     if str(i) not in deduped_data:
        #         logger.warning(f"Label {i} not found in deduped data. Skipping.")
        #         continue
        #     cluster_cnt = int(deduped_data[str(i)]['cluster_cnt'])
        #     if cluster_cnt >= 3000:
        #         logger.warning(f"Label {i} has >= 3000 cluster count. Skipping.")
        #         continue
        #     tasks.append((i,))

        chunk_size = 10
        tasks = [tasks[i:i + chunk_size] for i in range(0, len(tasks), chunk_size)]

        # 准备任务列表
        tasks = tasks
        total_tasks = len(tasks)
        logger.info(f'Total tasks : {total_tasks}')

        # 创建进度报告器
        progress_reporter = ProgressReporter.remote(total_tasks)
        
        # 创建任务调度器
        task_scheduler = TaskScheduler.remote(tasks, self.num_workers)

        # 创建处理器 Actors
        processors = [TarProcessor.remote(i, progress_reporter, self.dedup_file_path) for i in range(self.num_workers)]
        
        # 使用动态任务分配
        futures = []
        active_tasks = {}

        # 初始分配任务
        for processor in processors:
            task_id, task = ray.get(task_scheduler.get_next_task.remote())
            if task:
                future = processor.process_tar_file.remote(task_id, task)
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
                success, message, deleted_count, all_data_count, group_count = ray.get(future)
                results.append((success, message, deleted_count, all_data_count, group_count))
                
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
                    new_future = processor.process_tar_file.remote(task_id, task)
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
        
        logger.info("Using custom progress tracking")
        results = self.convert_with_progress()
        all_deleted_count = sum(deleted_count for _, _, deleted_count, _, _ in results)
        all_data_count = sum(data_count for _, _, _, data_count, _ in results)
        all_group_count = sum(group_count for _, _, _, _, group_count in results)
        logger.info(f"Total deleted count: {all_deleted_count}, out of {all_data_count} total items, in {all_group_count} groups")
        print(f"Total deleted count: {all_deleted_count}, out of {all_data_count} total items, in {all_group_count} groups", flush=True)
        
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

    dedup_type = 'pHash' # 'pHash' 或 'md5'
    assert dedup_type in ['pHash', 'md5'], "dedup_type must be 'pHash' or 'md5'"
    # 创建并行转换器
    n_clusters = 100_000
    task_name = '20251225_multi_frame_embedding_retrieval'
    OUTPUT_DIR = f's3://multimodal2025-processed/cql_process/embedding_retrieval/{task_name}'
    converter = ParallelStdTarConverter(
        dedup_file_path=f'{OUTPUT_DIR}/resample/20251228/0.1B_resample_3000_per_cluster',
        n_clusters=n_clusters,
        num_workers=18 * 61,
        show_progress=True,  # 开启进度显示
    )
    # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    converter.convert(method='progress')  # 或使用 'ray_tqdm'