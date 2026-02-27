import sys
import argparse
from megfile import S3Path, s3_copy
from collections import defaultdict
import ray
import datetime
from typing import Dict, Any, Tuple, Optional, List
import json
import numpy as np
import logging
import shutil
import time
import pyarrow.parquet as pq
import pyarrow as pa
from tqdm import tqdm
import joblib
import lance
import os
import megfile
from pathlib import Path
import concurrent.futures
import traceback
import torch
import io
import random
import gc
from loguru import logger as new_logger
from tenacity import retry, wait_fixed, before_sleep_log, RetryError, retry_if_exception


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
    
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, output_dir: str, filter_func):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.output_dir = output_dir
        self.filter_func = filter_func
        from .....api_key.api_keys import S3_ENVS
        self.storage_options =  {
            'access_key_id': S3_ENVS["AWS_ACCESS_KEY_ID"],
            'secret_access_key': S3_ENVS["AWS_SECRET_ACCESS_KEY"],
            'aws_endpoint': 'https://s3.bj.bcebos.com',
            'region': 'shanghai',
            'timeout': '600s'
        }

    def load_embeddings_from_lance(self, paths, required_cols) -> List[np.ndarray]:
        processed_count, skipped_count = 0, 0
        t1 = time.time()
        def load_embedding_from_lance(path, required_cols):
            try:
                def is_network_exception(e: Exception) -> bool:
                    # Retry only for network-related exceptions
                    msg = str(e).lower()
                    return any(keyword in msg for keyword in ['network', 'connection', 'timeout', 's3 error'])

                @retry(wait=wait_fixed(60), retry=retry_if_exception(is_network_exception), before_sleep=before_sleep_log(new_logger, 'ERROR'), reraise=True)
                def retry_lance_read_dataset(**kwargs) -> lance.LanceDataset:
                    ds = lance.dataset(**kwargs)
                    new_logger.success(f"Successfully read lance dataset.")
                    return ds

                
                # dataset = lance.dataset(path, storage_options=self.storage_options)
                dataset = retry_lance_read_dataset(uri=path, storage_options=self.storage_options)
                rows_num = dataset.count_rows()
                if rows_num == 0:
                    print(f"Worker {self.worker_id}: Skipping {path}, dataset is empty.", flush=True)
                    return None, None
                
                # 动态设置，防止报错
                existing_fields = set(dataset.schema.names)
                load_cols = [col for col in required_cols if col in existing_fields]
                missing_cols = [col for col in required_cols if col not in existing_fields]
                all_data = defaultdict(list)
                filter_stats = defaultdict(int)
                for batch in dataset.to_batches(columns=load_cols, with_row_id=True):
                    data = batch.to_pylist()
                    for item in data:
                        for m_col in missing_cols:
                            item[m_col] = None
                            if m_col == "motion_score_raftv2_avg":
                                item[m_col] = 0.1
                            if m_col == "tag_stable_vqa_score":
                                item[m_col] = 0
                        is_keep, reason = self.filter_func(item)
                        # import pdb;pdb.set_trace()
                        if not is_keep:
                            filter_stats[reason] += 1
                            continue

                        for key in required_cols:
                            all_data[key].append(item[key])
                        all_data['lance_path'].append(path)
                return all_data, filter_stats
            except Exception as e:
                print(f"Worker {self.worker_id}: Error processing {path}: {str(e)}", flush=True)
                return None, None

        max_workers = 10
        all_embeddings = defaultdict(list)
        filter_stats = defaultdict(int)
        num = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_lance = [executor.submit(load_embedding_from_lance, path, required_cols)  for path in paths]
            for future in concurrent.futures.as_completed(future_to_lance):
                result = future.result()
                if result[0] is not None:
                    processed_count += 1
                    for key in result[0]:
                        all_embeddings[key].extend(result[0][key])
                    for key in result[1]:
                        filter_stats[key] += result[1][key]
                else:
                    skipped_count += 1

        t2 = time.time()
        if all_embeddings:
            num = len(all_embeddings[next(iter(required_cols))])
        print(f"Worker {self.worker_id}: Total records {num} Data loading time: {t2 - t1:.2f}s", flush=True)
        return all_embeddings, processed_count, skipped_count, num, filter_stats

    def process_tar_file(self, task_id: str, task_info: Dict | List, source: str, required_cols: List[str]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id))
            task_idx, paths = task_info
            save_path = f'{self.output_dir}/embedding_info_{task_idx}.parquet'

            start_time = time.time()
            processed_count = 0
            skipped_count = 0
            image_count = 0
            # required_cols = ["tag_embedding_vclip", "key_frame_tag_embedding_vclip", "width", "height", "duration", "uuid", "tag_dover_score", "tag_pixel_bytes", "tag_stable_vqa_score", "tag_qalign_score_full", "tag_vae_psnr", "motion_score_raft", "motion_score_raftv2_avg", "include_human", "fps"]  # 需要的列
            # required_cols = ["tag_embedding_vclip", "width", "height", "duration", "uuid", "tag_dover_score", "motion_score_raftv2_avg", "fps"]
            all_data, processed_count, skipped_count, num, filter_stats = self.load_embeddings_from_lance(paths, required_cols)

            if not all_data or num == 0:
                # raise ValueError(f"Worker {self.worker_id}: task_id {task_id} No embeddings were processed.")
                message = (f"Worker {self.worker_id}: task_id {task_id} processed, "
                            f"but 0 records remained after filtering. "
                            f"(Processed: {processed_count}, Skipped: {skipped_count})")
                ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
                return True, message, 0, filter_stats
            try:
                print(f'Worker {self.worker_id}: task_id {task_id} processed, saving in {save_path}')
                with megfile.smart_open(save_path, 'wb') as f:
                    table = pa.Table.from_pydict(all_data)
                    pq.write_table(table, f)
            except:
                print(f"Worker {self.worker_id}: task_id {task_id} processed, can't save in {save_path}")
                print('无法保存')

            del all_data
            gc.collect()

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: task_id {task_id} Successfully save {num} images embedding to {save_path}, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message, num, filter_stats

        except Exception as e:
            logging.exception("发生异常")
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, 0, None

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
                 json_paths: str,
                 batch_size: int,
                 cpu_per_actor = 1,
                 filter_func = None,
                 required_cols: List[str] = None,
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
        self.filter_func = filter_func
        self.cpu_per_actor = cpu_per_actor
        self.required_cols = required_cols or [
            "tag_embedding_vclip", "width", "height", "duration", "uuid"
        ]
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

        tar_paths_data = self.json_paths
        all_tar_paths = []
        for tar_path in tar_paths_data:
            with megfile.smart_open(tar_path, 'r', encoding='utf-8') as f:
                tar_path_data = json.load(f)
                all_tar_paths.extend(tar_path_data)

        logger.info(f"Total {len(all_tar_paths)} parquet files to process.")
        # import pdb; pdb.set_trace()
        # 准备任务列表
        tasks = all_tar_paths
        random.seed(42)
        random.shuffle(tasks)
        # tasks = tasks[2000000:]  # 测试用，限制数量
        tasks = [(tasks[i:i + self.batch_size]) for i in range(0, len(tasks), self.batch_size)]
        tasks = [(idx, batch) for idx, batch in enumerate(tasks)]
        # tasks = tasks[:1]  # 测试用，限制任务数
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
                processor = TarProcessor.options(num_cpus=self.cpu_per_actor).remote(next_task_idx, progress_reporter, save_dir, self.filter_func)
                future = processor.process_tar_file.remote(task_id, task, source, self.required_cols)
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
                success, message, num, filter_stats = ray.get(future)
                results.append((success, message, num, filter_stats))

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


        all_image = sum([num for success, message, num, filter_stats in results if success])
        all_filter_stats = defaultdict(int)
        for success, message, num, filter_stats in results:
            if not success or filter_stats is None:
                continue
            for key, value in filter_stats.items():
                all_filter_stats[key] += value
        print("Filter stats:")
        for key, value in all_filter_stats.items():
            print(f"  {key}: {value}")
        logger.info(f"Total images processed successfully: {all_image}")
        return results
def collect_json_paths(input_list):
    """
    解析输入列表：
    1. 如果是 .json 文件，直接加入结果。
    2. 如果是文件夹，搜索其下（包括子文件夹）所有的 .json 文件。
    """
    json_files = []
    
    for item in input_list:
        # 移除可能的首尾空格
        item = item.strip()
        
        if not os.path.exists(item):
            print(f"⚠️ 路径不存在，已跳过: {item}")
            continue
            
        if os.path.isfile(item):
            # 情况 1: 直接是 json 文件
            if item.lower().endswith('.json'):
                json_files.append(os.path.abspath(item))
            else:
                print(f"ℹ️ 跳过非 JSON 文件: {item}")
                
        elif os.path.isdir(item):
            # 情况 2: 是文件夹，使用 os.walk 递归搜索
            print(f"📂 正在扫描文件夹: {item}")
            for root, dirs, files in os.walk(item):
                for file in files:
                    if file.lower().endswith('.json'):
                        full_path = os.path.join(root, file)
                        json_files.append(os.path.abspath(full_path))
                        
    # 去重（防止输入列表中有重复路径或包含关系）
    return list(set(json_files))


from core.my_class.auto_woker import Auto_Worker
def main(auto_data_worker: Auto_Worker, cpu_per_actor = 1, batch_size = 1_000, dry_run = True):
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )
    

    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    lance_list  = auto_data_worker.lance_list
    num_workers = auto_data_worker.smart_num_workers(cpu_per_actor)
    filter_func = auto_data_worker.filter_func
    required_cols = auto_data_worker.required_cols
    my_logger   = auto_data_worker.logger

    
    output_dir = f'{s3_path}/{task_name}/video_embedding/{version}'
    json_paths = collect_json_paths(lance_list)
    print(f'Total json paths: {len(json_paths)}')

    if my_logger:
        my_logger.info('[提取数据embedding]')
        my_logger.info(f'提取任务lance路径: ')
        for json_file in json_paths:
            my_logger.info(f'- {json_file}')
        my_logger.info(f'embedding 输出位置:')
        my_logger.info(f'- {output_dir}')

    if not dry_run:
        # 创建并行转换器
        converter = ParallelStdTarConverter(
            output_dir=output_dir,
            json_paths=json_paths,
            batch_size=batch_size,
            num_workers=num_workers,
            show_progress=True,  # 开启进度显示
            required_cols = required_cols,
            filter_func = filter_func,
            cpu_per_actor = cpu_per_actor
        )
        # 执行并行转换（使用自定义进度跟踪）
        print("Starting parallel conversion with progress tracking...")
        print(f"Ray Dashboard URL: http://localhost:8265")
        res = converter.convert(method='progress')
        if my_logger and res:
            all_image = sum([num for success, message, num, filter_stats in res if success])
            all_filter_stats = defaultdict(int)
            for success, message, num, filter_stats in res:
                if not success or filter_stats is None:
                    continue
                for key, value in filter_stats.items():
                    all_filter_stats[key] += value
            my_logger.info("过滤结果：")
            for key, value in all_filter_stats.items():
                my_logger.info(f"--- {key}: {value}")
            my_logger.info(f"提取数据量： {all_image}")
    auto_data_worker.video_embedding_dir = output_dir
    if my_logger:
        my_logger.info('提取数据embedding完成')

    # 结果返回
    
    return True

if __name__ == "__main__":
    main()