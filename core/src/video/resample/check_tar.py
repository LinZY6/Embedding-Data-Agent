


tar_path = '/pfs2/data/video-train/pack_final/t2v_320p_epoch1_v3adddata_add/runway_20250827/5279bd5c-b226-4209-af08-cf8dffe0f485.tar'
tar_path = '/pfs2/data/video-train/pack_final/t2v_320p_epoch1_v3data_add/youtube_20251028/991855b3-75e2-4fc0-b401-3c58f2d7b21e.tar'
tar_path = ''
import json

if __name__ == '__main__':
    import tarfile
    import os

    row_ids = [8, 15, 11, 7, 0]

    with tarfile.open(tar_path, 'r') as tar:
        members = tar.getmembers()
        # print(f'Total members in tar: {len(members)}')
        # print([member.name for member in members])
        for member in members:
            if member.isfile():
                if not member.name.endswith('.json'):
                    continue
                with tar.extractfile(member) as file:
                    data = json.load(file)
                    # import pdb; pdb.set_trace()
                    # print(data.get('_rowid'))
                    if data.get('_rowid') in row_ids:
                        print(f'Found matching _rowid {data.get("_rowid")} in file: {member.name}')