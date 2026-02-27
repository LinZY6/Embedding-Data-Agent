import os
from typing import Dict, Any, Tuple, Optional, List
import logging
from datetime import datetime
import sys
def default_filter_func(item: Dict[str, Any], required_cols:List[str]) -> Tuple[bool, Optional[str]]:
    """返回: (是否保留, 过滤原因/统计标签)"""
    # requieed_cols 遗忘检查，避免使用get，会不报错的
    # None 值检查
    for col in required_cols:
        if item.get(col) is None:
            return False, f"None_{col}"
    # 阈值检查
    if len(item['tag_embedding_vclip']) != 768:
        return False, 'tag_embedding_vclip'
    return True, None