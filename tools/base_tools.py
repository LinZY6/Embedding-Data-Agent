import uuid
from mcp.server.fastmcp import FastMCP
from core.my_class.auto_woker import Auto_Worker

def register_base_tools(mcp: FastMCP, active_workers: dict):
    
    @mcp.tool()
    def build_worker(
        task_name: str,
        version: str = "v1",
        s3_path: str = "s3://multimodal2025-processed/default",
        bos_path: str = "/pfs/lijundao/Auto_Data_Worker",
        num_ray_cpus: int = 610,
        n_clusters: int = 100000,
        threshold: str = "0.98",
        exp_num: int = None
    ) -> str:
        """根据参数构建并初始化一个 Auto_Worker 实例。"""
        try:
            # 1. 这里的 filter_func 暂时使用你定义的固定逻辑
            from configs.filter_rules import default_filter_func 
            
            # 2. 实例化 Worker
            worker = Auto_Worker(
                task_name=task_name,
                version=version,
                s3_path=s3_path,
                bos_path=bos_path,
                num_ray_cpus=num_ray_cpus,
                n_clusters=n_clusters,
                threshold=threshold,
                exp_num=exp_num,
                filter_func=default_filter_func,
                # 其他参数可设为默认或由 Agent 进一步提供
                required_cols=["tag_embedding_vclip", "width", "height", "uuid", "fps"],
                lance_list=[] 
            )
            
            # 3. 存储实例以便后续步骤（如 extract_embedding）调用
            worker_id = f"worker_{uuid.uuid4().hex[:8]}"
            active_workers[worker_id] = (worker, "等待任务")
            print(worker)
            # return f"✅ Worker 构建成功！\nID: {worker_id}\n任务名: {task_name}\n阈值: {threshold}\nRay CPUs: {num_ray_cpus}"
            return f"✅ Worker 构建成功！\n"+f"worker_id: {worker_id}\n"+str(worker)
    
        except Exception as e:
            return f"❌ Worker 构建失败: {str(e)}"

    @mcp.tool()
    def get_worker_status(worker_id: str) -> str:
        """查询状态"""
        # ... 逻辑同上 ...