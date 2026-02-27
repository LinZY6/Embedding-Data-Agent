import sys
import os
import tempfile
import megfile
from megfile import S3Path, s3_copy, s3_isdir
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
from pyarrow.parquet import ParquetFile
import pyarrow as pa
from tqdm import tqdm
from ray.experimental import tqdm_ray
from PIL import Image
import tarfile
from io import BytesIO
from base64 import b64encode
import joblib
import random
import lance
import concurrent.futures
import io
import torch
import gc
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

def _read_single_parquet(path):
    metadata_collector = []
    parquet_path = path
    try:
        pf = ParquetFile(parquet_path)  # 触发元数据生成
        metadata_collector.append(pf.metadata)
        schema = pf.schema_arrow
    except Exception as e:
        print(f"Worker Error processing parquet file {parquet_path} : {str(e)}", flush=True)
        return None, None
    return schema, metadata_collector

def mt_load_data(paths: List[str], max_workers: int = 10) -> List[Dict]:
    """高效并发加载多个 Parquet 文件的数据"""
    schema = None
    metadata_collector = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {executor.submit(_read_single_parquet, path): path for path in paths}
        for i, future in enumerate(as_completed(future_to_path)):
            if i % 100 == 0:
                print(f"Main Thread: Completed {i} / {len(paths)} parquet files", flush=True)
            data = future.result()
            if data and data[0] is not None:
                if schema is None:
                    schema = data[0]
                metadata_collector.extend(data[1])
    return schema, metadata_collector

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

    def __init__(self, worker_id: int, 
                 progress_reporter: ray.ObjectRef, output_dir: str, split_classify_dir: str, old_merged_classify_dir: str, merged_classify_dir: str):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.output_dir = output_dir
        self.split_classify_dir = split_classify_dir
        self.merged_classify_dir = merged_classify_dir
        self.old_merged_classify_dir = old_merged_classify_dir
        self.script_path = '/pfs/chenqianli/Image_Dedup/src/processor/01_create_bucket_metadata.py'

    def process_tar_file(self, task_id: str, tasks_info: List[str]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始
            ray.get(self.progress_reporter.report_start.remote(task_id))
            def process_single_label(label_dir):
                try:
                    # 放弃 glob，改用 listdir
                    files = [os.path.join(label_dir, f) for f in megfile.smart_listdir(label_dir) 
                            if f.endswith('.parquet')]
                    
                    if not files:
                        return {"video_count": 0}
                    
                    # 读取元数据
                    total = 0
                    for f_path in files:
                        with megfile.smart_open(f_path, 'rb') as f:
                            total += pq.ParquetFile(f).metadata.num_rows
                    return {"video_count": total}
                except Exception:
                    return {"video_count": 0}

            start_time = time.time()
            image_count = 0
            processed_count, skipped_count = 0, 0
            label_count = defaultdict()
            for task_info in tasks_info:
                # save_path = f'{self.output_dir}/bucket_{task_info}/redup_data.json'
                # if S3Path(save_path).exists():
                #     print(f"Worker {self.worker_id}: Skip existing merged classify file at {save_path}", flush=True)
                #     continue

                input_dir = f'{self.merged_classify_dir}/label_{task_info}'
                try:
                    if s3_isdir(input_dir) is False:
                        print(f"Worker {self.worker_id}: Input directory {input_dir} does not exist, skipping.", flush=True)
                        continue
                    # import pdb;pdb.set_trace()
                    label_count[f"label_{task_info}"] = process_single_label(input_dir)["video_count"]
                    # merged_data_save_path = f'{self.merged_classify_dir}/label_{task_info}/merged_classify.parquet'
                    # if S3Path(merged_data_save_path).exists():
                    #     continue
                    # metadata_path = f'{input_dir}/_metadata'
                    # if not S3Path(metadata_path).exists():
                    #     parquet_paths = megfile.smart_glob(f"{input_dir}/**/*.parquet")  # 递归匹配
                    #     if len(parquet_paths) == 0:
                    #         print(f"Worker {self.worker_id}: No parquet files found in {input_dir}, skipping metadata writing.", flush=True)
                    #         continue
                    #     schema, metadata_collector = mt_load_data(parquet_paths, max_workers=10)
                    #     pq.write_metadata(schema, metadata_path, metadata_collector=metadata_collector)

                    # if not S3Path(merged_data_save_path).exists():
                    #     table = pq.read_table(input_dir)
                    #     with megfile.smart_open(merged_data_save_path, 'wb') as f:
                    #         pq.write_table(table, f)
                except Exception as e:
                    print(f"Worker {self.worker_id}: Error writing parquet metadata for {input_dir} : {str(e)}", flush=True)

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: Successfully save {image_count} images embedding to {self.output_dir}/bucket_{task_info}, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message,label_count

        except Exception as e:
            logger.error(f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}")
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, {}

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
                 output_dir: str,
                 split_classify_dir: str,
                 merged_classify_dir: str,
                 old_merged_classify_dir: str,
                 cluster_center_num: int,
                 cpu_per_actor = 1,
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
        self.output_dir = output_dir
        self.split_classify_dir = split_classify_dir
        self.cluster_center_num = cluster_center_num
        self.merged_classify_dir = merged_classify_dir
        self.cpu_per_actor = cpu_per_actor
        self.old_merged_classify_dir = old_merged_classify_dir
        logger.info(f"Initialized: {self.num_workers} workers, show_progress={self.show_progress}")
        logger.info(f"output_dir : {self.output_dir}")
        logger.info(f"split_classify_dir : {self.split_classify_dir}")
        logger.info(f"cluster_center_num : {self.cluster_center_num}")
        logger.info(f"old_merged_classify_dir : {self.old_merged_classify_dir}")
        logger.info(f"merged_classify_dir : {self.merged_classify_dir}")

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

        # 准备所有任务信息
        all_tasks_info = [i for i in range(self.cluster_center_num)]
        total_records = len(all_tasks_info)
        # random.seed(42)
        random.shuffle(all_tasks_info)
        print(f"Total lance datasets loaded: {total_records}", flush=True)
        chunk_size = 10
        all_tasks_info = [all_tasks_info[i:i + chunk_size] for i in range(0, total_records, chunk_size)]
        # 准备任务列表
        tasks = all_tasks_info
        total_tasks = len(tasks)
        logger.info(f'Total tasks: {total_tasks}')

        # 创建进度报告器
        progress_reporter = ProgressReporter.remote(total_tasks)
        
        # 创建任务调度器
        task_scheduler = TaskScheduler.remote(tasks, self.num_workers)
        
        # 创建处理器 Actors
        processors = [TarProcessor.options(num_cpus = self.cpu_per_actor).remote(i, progress_reporter, self.output_dir, self.split_classify_dir, self.old_merged_classify_dir, self.merged_classify_dir) for i in range(self.num_workers)]
        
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
        
        all_label_counts = {} # 用于收集所有 Worker 返回的计数结果
        # 处理任务完成和分配新任务
        while futures:
            # 等待任何一个任务完成
            ready_futures, futures = ray.wait(futures, num_returns=1)
            
            for future in ready_futures:
                # 获取结果
                success, message, batch_label_count = ray.get(future)
                results.append((success, message))
                # 将该批次的计数汇总到全局字典中
                if success and batch_label_count:
                    all_label_counts.update(batch_label_count)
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
        return results, all_label_counts
    
    def convert(self, method='progress'):
        """
        执行转换
        
        Args:
            method: 'progress' 使用自定义进度跟踪, 'ray_tqdm' 使用 Ray 内置 tqdm
        """
        start_time = time.time()
        
        if method == 'progress':
            logger.info("Using custom progress tracking")
            results, final_counts = self.convert_with_progress()
        else:
            # 回退到原始方法
            logger.info("Using original method")
            self.convert_with_actors()
            return
        
        elapsed_time = time.time() - start_time
        logger.info(f"Total conversion time: {elapsed_time:.2f} seconds")
        
        return results,final_counts

def calculate_resample_threshold(counts: list, exp_num: int):
    """
    计算满足期望总量的重采样阈值
    """
    counts = sorted(counts)
    total_available = sum(counts)
    
    if total_available <= exp_num:
        print(f"⚠️ 警告：全量数据 ({total_available}) 仍未达到期望量 ({exp_num})。")
        return max(counts) if counts else 0

    # 使用二分法在 [0, max(counts)] 范围内寻找 threshold
    low = 0
    high = max(counts)
    best_threshold = high
    
    while low <= high:
        mid = (low + high) // 2
        # 计算当前阈值下的总提取量
        current_total = sum(min(c, mid) for c in counts)
        
        if current_total >= exp_num:
            best_threshold = mid
            high = mid - 1 # 尝试更小的阈值
        else:
            low = mid + 1
            
    return best_threshold


from core.my_class.auto_woker import Auto_Worker
def main(auto_data_worker: Auto_Worker, cpu_per_actor = 1, dry_run = True):
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )

    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    num_workers = auto_data_worker.smart_num_workers(cpu_per_actor)
    logger      = auto_data_worker.logger
    n_clusters  = auto_data_worker.n_clusters
    exp_num     = auto_data_worker.exp_num
    neighbors_k = auto_data_worker.neighbors_k
    threshold   = auto_data_worker.threshold
    # 设置参数
    # 创建并行转换器
    # OUTPUT_DIR = f'{s3_path}/{task_name}'
    # # split_classify_dir=f'{OUTPUT_DIR}/cluster_classify/{version}/split_classify'
    split_classify_dir=None
    # merged_classify_dir=f'{OUTPUT_DIR}/cluster_classify/{version}/deduped_classify_k{neighbors_k}_t{threshold}'
    merged_classify_dir = auto_data_worker.delivery_data_dir

    if logger:
        logger.info(f'[开始进行 聚类簇数量统计]')
        logger.info('统计聚类簇位置')
        logger.info(f'- {merged_classify_dir}')
    if not dry_run:
        converter = ParallelStdTarConverter(
            output_dir              =   None,
            split_classify_dir      =   split_classify_dir,
            merged_classify_dir     =   merged_classify_dir,
            old_merged_classify_dir =   None,
            cluster_center_num      =   n_clusters,
            num_workers             =   num_workers,
            show_progress           =   True,  # 开启进度显示
            cpu_per_actor           =   cpu_per_actor
        )
        # 执行并行转换（使用自定义进度跟踪）
        print("Starting parallel conversion with progress tracking...")
        print(f"Ray Dashboard URL: http://localhost:8265")
        res, final_label_counts = converter.convert(method='progress')
        counts_list = list(final_label_counts.values())
        best_threshold = calculate_resample_threshold(counts_list, exp_num)
        print(f'最佳结果：{best_threshold}')
        auto_data_worker.resample_threshold = best_threshold
        if logger:
            logger.info(f'--- 总视频数量：{sum(counts_list)}')
            logger.info(f'--- 目标视频数量：{exp_num}')
            logger.info(f'--- 最佳采样阈值：{auto_data_worker.resample_threshold}')
    # import pdb;pdb.set_trace()
    if logger:
        logger.info(f'统计已完成')

if __name__ == "__main__":
    pass
    task_name       = "20260211_chunjie_70M"
    version         = "chunjie_v2"
    s3_path         = "s3://multimodal2025-processed/cql_process/embedding_retrieval"
    bos_path        = "/pfs/lijundao/Auto_Data_Worker"
    num_workers     = 4800
    n_clusters      = 100_000
    cluster_key     = "tag_embedding_vclip"
    OUTPUT_DIR = f'{s3_path}/{task_name}'
    split_classify_dir=None
    merged_classify_dir=f'{OUTPUT_DIR}/cluster_classify/{version}/deduped_classify_k100_t0.98'
    exp_num         = 70_000_000

    converter = ParallelStdTarConverter(
            output_dir              =   None,
            split_classify_dir      =   split_classify_dir,
            merged_classify_dir     =   merged_classify_dir,
            old_merged_classify_dir =   None,
            cluster_center_num      =   n_clusters,
            num_workers             =   num_workers,
            show_progress           =   True,  # 开启进度显示
            cpu_per_actor           =   1
        )
     # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    res, final_label_counts = converter.convert(method='progress')
    # import pdb;pdb.set_trace()
    counts_list = list(final_label_counts.values())
    best_threshold = calculate_resample_threshold(counts_list, exp_num)
    print(f'最佳结果：{best_threshold}')
    import pdb;pdb.set_trace()