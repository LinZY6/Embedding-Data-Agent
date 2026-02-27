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

def group_by_lance_path(redup_list):
    lance_group = defaultdict(list)
    for image_info in redup_list:
        lance_path = image_info['lance_path']
        _rowid = str(image_info['uuid'])
        lance_group[lance_path].append(_rowid)
    return lance_group

def replace_rowid_to_uuid(group_data, redis_client):
    for lance_path, lance_rowids in group_data.items():
        rowid_uuid_map = redis_client._redis_client.hgetall(lance_path)
        if not rowid_uuid_map:
            print(f'No UUID mapping found for lance_path: {lance_path}')
            continue
        uuid_list = [rowid_uuid_map[rowid] for rowid in lance_rowids]
        group_data[lance_path] = uuid_list

def load_image_and_embedding(group_data):
    part_lance_group = defaultdict(dict)
    for lance_path in group_data:
        uuid_list = set(group_data[lance_path])
        dataset = lance.dataset(lance_path)
        table = dataset.to_table(columns=["video_bytes", "tag_embedding_vclip", "uuid"])
        for i in range(len(table)):
            uuid = table['uuid'][i].as_py()
            if uuid not in uuid_list:
                continue
            embedding = table['tag_embedding_vclip'][i].as_py()
            video_bytes = table['video_bytes'][i].as_py()
            part_lance_group[lance_path][uuid] = {"embedding": embedding, "video_bytes": video_bytes}
    return part_lance_group

def reconstruct_redup_data(group_data):
    new_group_data = []
    for path, uuid_list in group_data.items():
        for uuid in uuid_list:
            new_group_data.append({
                'lance_path': path,
                'uuid': uuid
            })
    return new_group_data

def save_group_data(redup_data, tar_group, save_dir):
    redup_paths = []
    embedding_list = []
    paths_list = []
    video_list = []
    group_save_dir = save_dir
    os.makedirs(group_save_dir, exist_ok=True)
    if not redup_data or len(redup_data) < 2:
        print(f"Warning: redup_data for group {group_idx} is empty or has less than 2 items, skipping...", flush=True)
        return
    for video_idx, video_info in enumerate(redup_data):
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
    # if len(embedding_list) > 1:
    #     similarity_matrix = cosine_similarity(embedding_list)
    #     df = pd.DataFrame(similarity_matrix, index=video_list, columns=video_list)
    #     df.to_csv(os.path.join(group_save_dir, 'video_similarity.csv'), encoding='utf-8-sig')
    if len(paths_list) > 0:
        with megfile.smart_open(os.path.join(group_save_dir, 'video_paths.txt'), 'w', encoding='utf-8') as f:
            for path in paths_list:
                f.write(f"{path}\n")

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


@ray.remote(num_cpus=1)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""
    
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, output_dir : str):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.output_dir = output_dir
        # self.lance_filters = get_lance_filters()
        # map_redis_info = {
        #     'redis_url': 'redis://redis.ojtbcgbersys.scs.bj.baidubce.com/10',
        #     'redis_password': 'hanxin_david',
        #     'max_pool_size': 100
        # }
        # self.map_redis_client = RedisClient(map_redis_info)

    def process_tar_file(self, task_id: str, tasks: Tuple[int, List[float], str]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            import sys
            # 报告开始
            ray.get(self.progress_reporter.report_start.remote(task_id))
            processed_count = 0
            skipped_count = 0
            start_time = time.time()
            for task in tasks:
                task_idx = task['task_idx']
                # cn_caption = task['cn_caption']
                sample_dir = f'{self.output_dir}/sample_{task_idx}'
                sample_path = f'{sample_dir}/similar.json'
                with megfile.smart_open(sample_path, 'rb') as f:
                    data = json.load(f)
                    total_num = len(data)
                    sample_num = 100
                    redup_data = data[:sample_num]
                    # cn_caption = None
                    # caption = None
                #     for item in data:
                #         cn_caption = item.get('cn_caption', None)
                #         caption = item.get('caption', None)
                #         del item['cn_caption']
                #         del item['caption']
                #     new_data = {}
                #     new_data['cn_caption'] = cn_caption
                #     new_data['caption'] = caption
                #     new_data['total_num'] = total_num
                #     new_data['data'] = data
                # with megfile.smart_open(f'{sample_dir}/similar.json', 'w', encoding='utf-8') as f:
                #     json.dump(new_data, f, ensure_ascii=False)
                group_data = group_by_lance_path(redup_data)
                # replace_rowid_to_uuid(group_data, self.map_redis_client)
                lance_data = load_image_and_embedding(group_data)
                # new_redup_data = reconstruct_redup_data(group_data)
                save_group_data(redup_data, lance_data, save_dir=f'{sample_dir}/similar_videos')
                processed_count += 1

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: task_id {task_id} Successfully, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message

        except Exception as e:
            logging.exception("发生异常")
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
                 batch_size: int,
                 output_dir: str,
                 data_paths: str,
                 num_workers: int = None,
                 show_progress: bool = True):
        """
        初始化并行转换器
        
        Args:
            s3_input_dir_dict: 输入目录字典 {路径: 源标识}
            num_workers: 并行工作器数量
            show_progress: 是否显示进度条
        """
        self.output_dir = output_dir
        self.data_paths = data_paths
        self.num_workers = num_workers if num_workers else os.cpu_count()
        self.show_progress = show_progress
        self.batch_size = batch_size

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
        
        sampled_dirs = os.listdir(self.output_dir)
        sampled_idxs = set([int(dir_name.split('_')[-1]) for dir_name in sampled_dirs if dir_name.startswith('sample_')])
        
        all_path_data = []
        for data_path in self.data_paths:
            with megfile.smart_open(data_path, 'rb') as f:
                table = pq.read_table(f)
                data = table.to_pylist()
                for i, row in enumerate(data):
                    if row['embedding'] is None:
                        continue
                    heat_map = {'high': 1024, 'middle': 512, 'low': 256}
                    if i not in sampled_idxs:
                        continue
                    all_path_data.append({
                        'task_idx': i,
                        'caption': row.get('caption', {}),
                        'cn_caption': row.get('二级', {}),
                        'video_path': row.get('video_path', ''),
                        'embedding': row['embedding'],
                        'label': row.get('labels', '')[:1],
                        'heat': heat_map[row.get('heat', 'high')],
                    })

        total_records = len(all_path_data)
        logger.info(f"Total lance datasets loaded: {total_records}")

        batch_size = self.batch_size  # 每个 TAR 文件包含约 100 万条记录

        random.seed(42)
        random.shuffle(all_path_data)
        grouped_tasks_info = [all_path_data[i:i + batch_size] for i in range(0, total_records, batch_size)]
        print("Total task batches created:", len(grouped_tasks_info), flush=True)

        save_dir = self.output_dir
        results = self.task_management(grouped_tasks_info, save_dir=save_dir, source='lance')
        # 清理
        ray.shutdown()
        return results

    def task_management(self, tasks_info, save_dir, source='lance'):
        total_tasks = len(tasks_info)
        progress_reporter = ProgressReporter.remote(total_tasks)
        # 创建任务调度器
        task_scheduler = TaskScheduler.remote(tasks_info, self.num_workers)
        # 创建处理器 Actors
        processors = [TarProcessor.remote(i, progress_reporter, save_dir) for i in range(self.num_workers)]
        # 使用动态任务分配
        futures = []
        active_tasks = {}
        # 初始分配任务
        for processor in processors:
            task_id, task = ray.get(task_scheduler.get_next_task.remote())
            if task:
                # import pdb; pdb.set_trace()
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
    )
    
    data_paths = [
        '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/sft_query_list_2000_embedding_with_labels.parquet',
    ]
    # 创建并行转换器
    OUTPUT_DIR = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/SFT_key_frame_retrieval_v2'
    converter = ParallelStdTarConverter(
        output_dir=f'{OUTPUT_DIR}',
        data_paths=data_paths,
        num_workers=18*61,  # 假设每个节点16核，30个节点, 30 * 16
        batch_size=1,
        show_progress=True,  # 开启进度显示
    )
    # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    converter.convert(method='progress')