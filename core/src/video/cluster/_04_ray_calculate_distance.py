import sys
import os
import tempfile
import megfile
from megfile import S3Path, s3_copy, s3_listdir, s3_isdir
from collections import defaultdict, deque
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
import concurrent
import concurrent.futures
import torch
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from .utils import list_s3_files, build_index_and_search, build_index_and_search_cpu
from typing import Dict, Any, Tuple, Optional, List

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


# @ray.remote(num_cpus=4)
@ray.remote(num_cpus=4, num_gpus=0)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, output_dir: str, cluster_key: str, k: int = 100):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.output_dir = output_dir
        self.k = k
        self.cluster_key = cluster_key

    def process_tar_file(self, task_id: str, tasks: List[Tuple[int, str]]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id, 0))

            start_time = time.time()
            processed_count = 0
            skipped_count = 0

            for task in tasks:
                label_id, merged_classify_path, old_merged_classify_path = task
                # print(f"Worker {self.worker_id}: Listing files in bucket {merged_classify_path}", flush=True)
                # task_paths = list_s3_files(label_dir)
                # if len(task_paths) == 0:
                #     message = f"Worker {self.worker_id}: No files found in label dirs {label_dir}. Skipping."
                #     ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
                #     return True, message

                def _read_single_parquet(path):
                    if not path:
                        return []
                    try:
                        if path.endswith('.json'):
                            with megfile.smart_open(path, 'r') as jf:
                                data = json.load(jf)
                        else:
                            table = pq.read_table(path)
                            data = table.to_pylist()
                        return data
                    except Exception as e:
                        print(f"Error reading {path}: {str(e)}", flush=True)
                        return []

                def load_data(paths: List[str], max_workers: int = 8) -> List[Dict]:
                    """高效并发加载多个 Parquet 文件的数据"""
                    labels_data = []
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        future_to_path = {executor.submit(_read_single_parquet, path): path for path in paths}
                        for future in as_completed(future_to_path):
                            data = future.result()
                            if data:
                                labels_data.extend(data)
                    return labels_data

                # task_paths = task_paths[:10] # 测试时只处理前10个文件
                images_count = 0
                # if not S3Path(path).exists():
                #     print(f"Worker {self.worker_id}: Merged classify path {path} does not exist. Skipping.", flush=True)
                #     skipped_count += 1
                #     message = f"Worker {self.worker_id}: Merged classify path {path} does not exist. Skipping."
                #     ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
                #     return True, message
                save_path_distance = f'{self.output_dir}/label_{label_id}/distance.npy'
                save_path_neighbors = f'{self.output_dir}/label_{label_id}/neighbors.npy'
                if S3Path(save_path_distance).exists() and S3Path(save_path_neighbors).exists():
                    print(f"Worker {self.worker_id}: Distance and neighbors already exist for label {label_id}. Skipping.", flush=True)
                    skipped_count += 1
                    continue

                new_data = load_data([merged_classify_path])
                print(f"Worker {self.worker_id}: Total records loaded: {len(new_data)}", flush=True)
                old_data = load_data([old_merged_classify_path])
                print(f"Worker {self.worker_id}: Total records loaded: {len(old_data)}", flush=True)
                all_labels_data = new_data + old_data

                images_count += len(all_labels_data)
                if len(all_labels_data) == 0:
                    print(f"Worker {self.worker_id}: No data found in {label_id}. Skipping.", flush=True)
                    skipped_count += 1
                    continue

                all_embeddings = np.asarray([item[self.cluster_key] for item in all_labels_data]).astype('float32')
                all_embeddings = np.ascontiguousarray(all_embeddings)
                print(f"Worker {self.worker_id}: embeddings shape {all_embeddings.shape}", flush=True)
                try:
                    t1 = time.time()
                    k = self.k  # 返回最近的 200 个（第一个是自己）
                    # distances, neighbors = build_index_and_search(all_embeddings, None, k)
                    distances, neighbors = build_index_and_search_cpu(all_embeddings, None, k)
                    t2 = time.time()
                    print(f'Worker {self.worker_id}: FAISS index and search done in {t2 - t1:.2f} seconds. distance shape {distances.shape}', flush=True)
                except Exception as e:
                    logging.exception("发生异常")
                    skipped_count += 1
                    raise RuntimeError(f"Worker {self.worker_id}: FAISS processing failed for label_id {label_id}: {str(e)}")
                processed_count += 1
                with megfile.smart_open(save_path_distance, 'wb') as f:
                    np.save(f, distances)
                with megfile.smart_open(save_path_neighbors, 'wb') as f:
                    np.save(f, neighbors)
                print(f"Worker {self.worker_id}: Written distance and neighbors to {save_path_distance}", flush=True)
                del all_labels_data
                import gc
                gc.collect()
                del neighbors
                del distances
                import gc
                gc.collect()

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: Successfully calculated {images_count} images distances and neighbors for task {task_id}. "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message

        except Exception as e:
            logging.exception("发生异常")
            error_message = f"Worker {self.worker_id}: {task_id} Error processing tar path batch: {str(e)}"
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
                 output_dir: str,
                 label_dir: str,
                 old_label_dir: str,
                 cluster_num: int,
                 k: int,
                 cpu_per_actor = 4,
                 cluster_key: str = 'tag_embedding_vclip',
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
        self.label_dir = label_dir
        self.old_label_dir = old_label_dir
        self.cluster_num = cluster_num
        self.output_dir = output_dir
        self.cpu_per_actor = cpu_per_actor
        self.k = k
        self.cluster_key = cluster_key
        logger.info(f"Initialized ParallelStdTarConverter: {self.num_workers} workers, show_progress={self.show_progress}")
        logger.info(f"cluster_num : {self.cluster_num}")
        logger.info(f"output_dir : {self.output_dir}")
        logger.info(f"label_dir : {self.label_dir}")
        logger.info(f"old_label_dir : {self.old_label_dir}")
        logger.info(f"k : {self.k}")

    def convert_with_progress(self):
        """使用每任务新建 Actor 的并行转换，带进度显示"""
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

        # 准备任务列表
        tasks = [(i, f'{self.label_dir}/label_{i}/merged_classify.parquet', f'{self.old_label_dir}/label_{i}/deduped_classify.parquet' if self.old_label_dir else None)
                for i in range(self.cluster_num)]
        # 若只跑部分:
        # tasks = [(i, f'{self.label_dir}/label_{i}/merged_classify.json') for i in [33540]]
        random.shuffle(tasks)
        # tasks = tasks[19000+22000:]  # 从19000开始跑
        chunk_size = 10  # 每个任务包含的 TAR 文件数量
        tasks = [tasks[i:i + chunk_size] for i in range(0, len(tasks), chunk_size)]
        total_tasks = len(tasks)
        logger.info(f'Total tasks : {total_tasks}')

        # 创建进度报告器
        progress_reporter = ProgressReporter.remote(total_tasks)

        # 将任务放入简单队列（列表反向方便 pop）
        task_queue = list(enumerate(tasks))  # [(task_id, (cluster_idx, path)), ...]
        task_queue.reverse()                 # 让 pop() 从原始顺序取

        # 当前正在运行的 {future: (processor, task_id)}
        running = {}

        # 进度条设置
        if self.show_progress:
            pbar = tqdm(total=total_tasks, desc="Processing TAR files")

        results = []
        completed_count = 0

        # 主循环：直到所有任务都已启动且全部完成
        while task_queue or running:
            # 尽量启动新任务，直到并发数达到 self.num_workers
            while task_queue and len(running) < self.num_workers:
                task_id, tasks_info = task_queue.pop()

                # 为这个任务创建一个新的 TarProcessor actor
                processor = TarProcessor.options(num_cpus = self.cpu_per_actor).remote(
                    task_id,           # 你之前传的 worker_id，这里用 label_idx 或 task_id 都行
                    progress_reporter,
                    self.output_dir,
                    self.cluster_key,
                    self.k,
                )
                future = processor.process_tar_file.remote(task_id, tasks_info)
                running[future] = (processor, task_id)

            if not running:
                break

            # 等待任意一个任务完成
            ready_futures, _ = ray.wait(list(running.keys()), num_returns=1)
            for fut in ready_futures:
                processor, task_id = running.pop(fut)

                # 获取结果
                success, message = ray.get(fut)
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

                # 不再复用该 processor，让引用消失交给 Ray 清理
                del processor
                del fut

        if self.show_progress:
            pbar.close()

        # 最终统计
        final_progress = ray.get(progress_reporter.get_progress.remote())
        logger.info(
            f"Conversion completed: {final_progress['completed']} succeeded, "
            f"{final_progress['failed']} failed, "
            f"Total time: {final_progress['elapsed_time']:.2f}s"
        )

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

from core.my_class.auto_woker import Auto_Worker
def main(auto_data_worker: Auto_Worker, cpu_per_actor = 1, dry_run = True):
# def main(task_name, date, n_clusters, num_workers, cluster_key, s3_path, neighbors_k = 100, logger = None):
    # 配置日志
    logging.basicConfig(
        level=logging.ERROR,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout
    )
    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    num_workers = auto_data_worker.smart_num_workers(cpu_per_actor)
    logger      = auto_data_worker.logger
    n_clusters  = auto_data_worker.n_clusters
    cluster_key = auto_data_worker.cluster_key
    neighbors_k = auto_data_worker.neighbors_k
    # 创建并行转换器
    # OUTPUT_DIR = f'{s3_path}/{task_name}'
    # output_dir = f'{OUTPUT_DIR}/distance_neighbors/{version}/distance_neighbors_k{neighbors_k}'
    # label_dir  = f'{OUTPUT_DIR}/cluster_classify/{version}/merged_classify'

    # label_dir  = auto_data_worker.native_merge_dir
    label_dir  = auto_data_worker.delivery_data_dir
    output_dir = os.path.join(s3_path, task_name, 'distance_neighbors', version, f'distance_neighbors_k{neighbors_k}')

    if logger:
        logger.info('[正在进行距离计算操作]')
        logger.info(f'距离计算 {cluster_key}')
        logger.info('参与距离计算的数据')
        logger.info(f'- {label_dir}')

    if not dry_run:
        converter = ParallelStdTarConverter(
            output_dir      =   output_dir,
            label_dir       =   label_dir,
            old_label_dir   =   None,
            cluster_num     =   n_clusters,
            num_workers     =   num_workers, # 1540, 8235
            k               =   neighbors_k,
            show_progress   =   True,  # 开启进度显示
            cluster_key     =   cluster_key,
            cpu_per_actor   =   cpu_per_actor
        )
        # 执行并行转换（使用自定义进度跟踪）
        print("Starting parallel conversion with progress tracking...")
        print(f"Ray Dashboard URL: http://localhost:8265")
        converter.convert(method='progress')  # 或使用 'ray_tqdm' /pfs/chenqianli/env/miniforge/etc/profile.d/conda.sh
    auto_data_worker.cluster_distance_dir = output_dir
    if logger:
        logger.info(f'距离计算完毕：')
        logger.info(f'- {auto_data_worker.cluster_distance_dir}')

if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.ERROR,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout
    )
    task_name = '20260211_chunjie_70M'
    version   = 'chunjie_v3'
    s3_path   = 's3://multimodal2025-processed/cql_process/embedding_retrieval'
    cpu_per_actor = 6
    num_workers = 4800 // cpu_per_actor
    n_clusters  = 100_000
    cluster_key = 'tag_embedding_vclip'
    neighbors_k = 100

    # 创建并行转换器
    OUTPUT_DIR = f'{s3_path}/{task_name}'
    output_dir = f'{OUTPUT_DIR}/distance_neighbors/{version}/distance_neighbors_k{neighbors_k}'
    label_dir  = f'{OUTPUT_DIR}/cluster_classify/{version}/merged_classify'

    if logger:
        logger.info('正在进行距离计算操作')
        logger.info(f'距离计算 {cluster_key}')
        logger.info('参与距离计算的数据')
        logger.info(f'- {label_dir}')

    
    converter = ParallelStdTarConverter(
        output_dir      =   output_dir,
        label_dir       =   label_dir,
        old_label_dir   =   None,
        cluster_num     =   n_clusters,
        num_workers     =   num_workers, # 1540, 8235
        k               =   neighbors_k,
        show_progress   =   True,  # 开启进度显示
        cluster_key     =   cluster_key,
        cpu_per_actor   =   cpu_per_actor
    )
    # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    converter.convert(method='progress')  # 或使用 'ray_tqdm' /pfs/chenqianli/env/miniforge/etc/profile.d/conda.sh
