import os
import sys
import torch
import base64
import numpy as np

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, __dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, "..")))

from quality.dover_datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition


# Normalized parameters
mean, std = (
    torch.FloatTensor([123.675, 116.28, 103.53]),
    torch.FloatTensor([58.395, 57.12, 57.375]),
)

def get_samplers(step):
    # Define the sampler
    sample_types = {
        'technical': {
            'fragments_h': 7,
            'fragments_w': 7,
            'fsize_h': 32,
            'fsize_w': 32,
            'aligned': 8,
            'clip_len': 16,
            'frame_interval': step,
            'num_clips': 2,
        }
    }

    temporal_samplers = {}
    for stype, sopt in sample_types.items():
        temporal_samplers[stype] = UnifiedFrameSampler(
            sopt['clip_len'], sopt['num_clips'], sopt['frame_interval']
        )
    return sample_types, temporal_samplers


def process_single_video(video_path, start_index=0, frame_num_set=129, fps=24, fps_target=24):
    step = max(1, int(fps // fps_target))
    max_frames = step * frame_num_set
    sample_types, temporal_samplers = get_samplers(step)
    views, _ = spatial_temporal_view_decomposition(video_path, sample_types, temporal_samplers, start_idx=start_index, max_frames=max_frames)

    clips_list = []
    for k, v in views.items():
        num_clips = sample_types[k].get('num_clips', 1)
        v = ((v.permute(1, 2, 3, 0) - mean) / std) \
            .permute(3, 0, 1, 2) \
            .reshape(v.shape[0], num_clips, -1, * v.shape[2:]) \
            .transpose(0, 1)
        for clip_idx in range(v.shape[0]):
            clips_list.append(v[clip_idx].cpu().numpy())
    
    # Convert float16 → bytes → base64
    v_np = np.array(clips_list, dtype=np.float32)
    v_bytes = v_np.tobytes()
    v_b64 = base64.b64encode(v_bytes).decode('utf-8')

    return {
        'name': video_path.split('/')[-1], 
        'views': v_b64, 
        'shape': v_np.shape  # Record the original shape, used for decoding on the server side
    }

def process_video_with_params(args):
    return process_single_video(*args)