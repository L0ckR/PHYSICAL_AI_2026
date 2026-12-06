"""Batch reader for the contiguous LeRobot v3 videos in this assignment."""
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch


class FrameBatches:
    def __init__(self, directory, batch_size, shuffle, storage):
        root = Path(directory)
        info = json.loads((root / "meta/info.json").read_text())
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.size = info["total_frames"]
        rows = pq.read_table(root / "data", columns=["index", "action"]).sort_by("index")
        if not np.array_equal(rows["index"].to_numpy(), np.arange(self.size)):
            raise ValueError("Non-contiguous action indices")
        actions = np.asarray(rows["action"].to_pylist(), dtype=np.float32)
        self.actions = torch.from_numpy(actions).to(storage)
        camera = "observation.images.front"
        prefix = f"videos/{camera}"
        columns = ["dataset_from_index", "dataset_to_index", "length",
                   f"{prefix}/chunk_index", f"{prefix}/file_index", f"{prefix}/from_timestamp"]
        episodes = pq.read_table(root / "meta/episodes", columns=columns).sort_by("dataset_from_index")
        self.frames = torch.empty((self.size, 84, 84, 3), dtype=torch.uint8, device=storage)
        chunks = {}
        position = 0
        for episode in episodes.to_pylist():
            path = info["video_path"].format(video_key=camera, chunk_index=episode[f"{prefix}/chunk_index"],
                                               file_index=episode[f"{prefix}/file_index"])
            start = episode["dataset_from_index"]
            stop = episode["dataset_to_index"]
            file_start, count = chunks.get(path, (start, 0))
            if (start != position or stop - start != episode["length"] or
                start != file_start + count or round(episode[f"{prefix}/from_timestamp"] * info["fps"]) != count):
                raise ValueError("Video timeline does not align with action indices")
            position = stop
            chunks[path] = (file_start, count + episode["length"])
        if position != self.size:
            raise ValueError("Missing episodes")
        for path, (start, count) in chunks.items():
            with av.open(str(root / path)) as video:
                cursor, buffer = start, []
                for frame in video.decode(video=0):
                    buffer.append(frame.to_ndarray(format="rgb24"))
                    if len(buffer) == 128:
                        self.frames[cursor:cursor + len(buffer)].copy_(torch.from_numpy(np.stack(buffer)))
                        cursor += len(buffer)
                        buffer.clear()
                if buffer:
                    self.frames[cursor:cursor + len(buffer)].copy_(torch.from_numpy(np.stack(buffer)))
                    cursor += len(buffer)
                if cursor != start + count:
                    raise ValueError(f"{path} contains {cursor-start} frames, expected {count}")
        print(f"Cached {info['total_episodes']} episodes ({self.size} frames) from {root}", flush=True)

    def __iter__(self):
        storage = self.actions.device
        order = torch.randperm(self.size, device=storage) if self.shuffle else torch.arange(self.size, device=storage)
        for indices in order.split(self.batch_size):
            if self.shuffle and indices.numel() < self.batch_size:
                break
            image = self.frames[indices].permute(0, 3, 1, 2).float().div_(255)
            yield image, self.actions[indices]
