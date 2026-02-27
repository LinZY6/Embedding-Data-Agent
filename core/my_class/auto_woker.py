from collections import defaultdict
import ray
from typing import Dict, Any, Tuple, Optional, List
class Auto_Worker():
    def __init__(self,
                 task_name: str = None,
                 version: str = None,
                 s3_path: str = None,
                 bos_path: str = None,
                 num_ray_cpus: int = None,
                 n_clusters: int = None,
                 neighbors_k: int = None,
                 threshold: str = None,
                 cluster_key: str = None,
                 required_cols: List[str] = None,
                 exp_num: int = None,
                 filter_func: Any = None,
                 lance_list:List[str] = None,
                 embedding_data_list: List[str] = None,
                 ):
        self.task_name      = task_name
        self.version        = version
        self.s3_path        = s3_path
        self.bos_path       = bos_path
        self.num_ray_cpus   = num_ray_cpus
        self.n_clusters     = n_clusters
        self.cluster_key    = cluster_key
        self.required_cols  = required_cols
        self.filter_func    = filter_func
        self.lance_list     = lance_list
        self.embedding_data_list = embedding_data_list
        self.resample_threshold  = None
        self.neighbors_k    = neighbors_k
        self.threshold      = threshold
        self.exp_num        = exp_num
        self.resample_threshold  = None

        self.input_dict     = defaultdict()
        self.output_dict    = defaultdict()
        self.logger         = my_logger(self)
        self.cpu_list       = self.get_cpu_list()

        self.delivery_data_dir          = None
        self.video_embedding_dir        = None
        self.cluster_center_dir         = None
        self.native_split_dir           = None
        self.native_merge_dir           = None
        self.cluster_distance_dir       = None
        self.redup_data_dir             = None
        self.remove_dup_data_dir        = None
        self.rebalance_data_dir         = None

    def get_cpu_list(self):
        cpu_list = []
        if not ray.is_initialized():
            ray.init()
        gcs_address = ray.get_runtime_context().gcs_address
        head_node_ip = gcs_address.split(":")[0]
        nodes = ray.nodes()
        for node in nodes:
            if node["Alive"]:
                node_ip = node["NodeManagerAddress"]
                resources = node.get("Resources", {})
                cpus = resources.get("CPU", 0)
                # 匹配 IP
                if not (node_ip == head_node_ip):
                    cpu_list.append(cpus)
        ray.shutdown()
        return cpu_list
    def smart_num_workers(self, cpu_per_actor):
        num_workers = 0
        for item in self.cpu_list:
            num_workers += int(item // cpu_per_actor)
        return min(num_workers, self.num_ray_cpus // cpu_per_actor)
    
    def __str__(self):
        return (
            f"task_name:{self.task_name}\n"
            f"version:{self.version}\n"
            f"num_ray_cpus:{self.num_ray_cpus}\n"
            f"cluster_key:{self.cluster_key}\n"
            f"threshold:{self.threshold}\n"
            f"required_cols:{self.required_cols}\n"
        )

import os
from datetime import datetime
import logging
import sys
class my_logger():
    def __init__(self, auto_worker: Auto_Worker):
        self.logger = self.setup_main_logger(auto_worker.task_name, 
                                             auto_worker.version,
                                             auto_worker.bos_path)
        self.update_task_config(auto_worker)

    def setup_main_logger(self, task_name, date, bos_path):
        log_dir = f"{bos_path}/pipeline_logs"
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"{task_name}-{date}_{datetime.now().strftime('%m%d_%H%M')}.log")
        logger = logging.getLogger("MyPipeline")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        # 格式：时间 - 来源 - 级别 - 内容
        formatter = logging.Formatter('%(asctime)s [%(name)s] %(levelname)s: %(message)s')
        # 文件输出
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        # 屏幕输出
        # sh = logging.StreamHandler(sys.stdout)
        # sh.setFormatter(formatter)
        # logger.addHandler(sh)
        return logger
    def info(self, input: str):
        self.logger.info(input)
    def update_task_config(self, auto_worker: Auto_Worker):
        self.logger.info(f'{auto_worker.task_name}   -   {auto_worker.version}')
        self.logger.info('Worker 配置')
        self.logger.info(f'bos_path      = {auto_worker.bos_path}')
        self.logger.info(f's3_path       = {auto_worker.s3_path}')
        self.logger.info(f'num_ray_cpus  = {auto_worker.num_ray_cpus}')
        self.logger.info(f'task_name     = {auto_worker.task_name}')
        self.logger.info(f'version       = {auto_worker.version}')
        self.logger.info(f'n_clusters    = {auto_worker.n_clusters}')
        self.logger.info(f'cluster_key   = {auto_worker.cluster_key}')
        self.logger.info(f'neighbors_k   = {auto_worker.neighbors_k}')
        self.logger.info(f'threshold     = {auto_worker.threshold}')
        self.logger.info(f'exp_num       = {auto_worker.exp_num}')
        self.logger.info(f'lance_list')
        for item in auto_worker.lance_list:
            self.logger.info(f'- {item}')
        self.logger.info(f'required_cols')
        for item in auto_worker.required_cols:
            self.logger.info(f'- {item}')
        import inspect
        source = inspect.getsource(auto_worker.filter_func)
        self.logger.info(f"Current filter_func definition:\n{source}")


# class Remove_Dup_Task():# 去重任务
#     def __init__(self, 
#                  worker
#                  ):

