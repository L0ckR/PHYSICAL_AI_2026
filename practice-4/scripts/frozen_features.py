"""Cache fixed ResNet-18 features and fit BC heads on complete LeRobot episodes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import imageio_ffmpeg
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import BCPolicy


def image_encoder(weights, device):
    policy = BCPolicy(pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {key: value for key, value in state.items() if not key.startswith("fc.")}
    policy.encoder.load_state_dict(state)
    return policy.encoder.to(device, memory_format=torch.channels_last).eval()


def video_frames(dataset):
    info = json.loads((dataset / "meta/info.json").read_text())
    episodes = []
    for path in sorted((dataset / "meta/episodes").glob("*/*.parquet")):
        table = pq.ParquetFile(path)
        columns = ["episode_index", "dataset_from_index", "dataset_to_index",
                   "videos/observation.images.front/chunk_index",
                   "videos/observation.images.front/file_index",
                   "videos/observation.images.front/from_timestamp",
                   "videos/observation.images.front/to_timestamp"]
        episodes.extend(table.read(columns=columns).to_pylist())
    episodes.sort(key=lambda ep: ep["episode_index"])
    previous = None
    files = []
    for episode in episodes:
        prefix = "videos/observation.images.front/"
        video = (episode[prefix + "chunk_index"], episode[prefix + "file_index"])
        if video != previous:
            files.append([video, 0])
            previous = video
        offset = round(episode[prefix + "from_timestamp"] * info["fps"])
        end = round(episode[prefix + "to_timestamp"] * info["fps"])
        length = episode["dataset_to_index"] - episode["dataset_from_index"]
        if files[-1][1] != offset or end - offset != length:
            raise ValueError(f"Incorrect alignment in episode {episode['episode_index']}")
        files[-1][1] = end
    for (chunk, file_index), expected in files:
        relative = info["video_path"].format(video_key="observation.images.front",
                                             chunk_index=chunk, file_index=file_index)
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "1",
                   "-i", str(dataset / relative), "-filter_threads", "1", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "pipe:1"]
        frame_bytes = 84 * 84 * 3
        decoded = 0
        with subprocess.Popen(command, stdout=subprocess.PIPE) as video:
            while decoded < expected:
                num_frames = min(128, expected - decoded)
                raw = video.stdout.read(frame_bytes * num_frames)
                if len(raw) != frame_bytes * num_frames:
                    raise ValueError(f"Truncated video in {relative} at frame {decoded}")
                yield np.frombuffer(raw, dtype=np.uint8).reshape(num_frames, 84, 84, 3)
                decoded += num_frames
            if video.stdout.read(1) or video.wait() != 0:
                raise ValueError(f"Unexpected frame count or decoder failure in {relative}")


def cache(args):
    device = torch.device(args.device)
    root = args.dataset
    info = json.loads((root / "meta/info.json").read_text())
    args.cache.mkdir(parents=True, exist_ok=False)
    columns = ["index", "action", "observation.proprio"]
    tables = [pq.read_table(path, columns=columns) for path in sorted((root / "data").glob("*/*.parquet"))]
    for key, out in (("index", "index"), ("action", "actions"), ("observation.proprio", "proprio")):
        rows = np.concatenate([np.asarray(table[key].to_pylist()) for table in tables])
        if key == "index":
            np.testing.assert_array_equal(rows, np.arange(info["total_frames"]))
        else:
            np.save(args.cache / (out + ".npy"), rows.astype(np.float32))
    encoder = image_encoder(args.weights, device)
    output = np.lib.format.open_memmap(args.cache / "features.npy", mode="w+", dtype="float32",
                                       shape=(info["total_frames"], encoder.num_features))
    written = 0
    for batch in video_frames(root):
        with torch.no_grad():
            images = torch.from_numpy(batch.copy()).permute(0, 3, 1, 2).to(device)
            features = encoder(images.float() / 255).cpu().numpy()
        output[written:written + len(batch)] = features
        written += len(batch)
    if written != info["total_frames"]:
        raise ValueError(f"Expected {info['total_frames']} frames, found {written}")
    output.flush()
    (args.cache / "manifest.json").write_text(json.dumps({
        "episodes": info["total_episodes"], "frames": written,
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
    }, indent=2))
    print(f"Cached {written} frames from {info['total_episodes']} episodes.", flush=True)


def load_arrays(directory, mode, device):
    keys = ["actions"]
    if mode != "proprio":
        keys.append("features")
    if mode != "image":
        keys.append("proprio")
    return {k: torch.from_numpy(np.load(directory / (k + ".npy"))).to(device) for k in keys}


def predict(model, data, indices):
    parts = []
    if model.use_image:
        parts.append(data["features"][indices])
    if model.use_proprio:
        normalized = (data["proprio"][indices] - model.proprio_mean) / (model.proprio_std + 1e-6)
        parts.append(model.proprio_encoder(normalized))
    return model.decoder(torch.cat(parts, dim=1))


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    train_data = load_arrays(args.train_cache, args.mode, device)
    eval_data = load_arrays(args.eval_cache, args.mode, device)
    proprio = train_data.get("proprio")
    model = BCPolicy(
        use_image=args.mode != "proprio", use_proprio=proprio is not None, pretrained=False,
        proprio_encoder_type=args.encoder,
        proprio_mean=None if proprio is None else proprio.mean(0).cpu(),
        proprio_std=None if proprio is None else proprio.std(0, unbiased=False).cpu(),
    )
    if model.use_image:
        model.encoder = image_encoder(args.weights, "cpu")
        model.encoder.requires_grad_(False)
    model.to(device)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr, fused=device.type == "cuda",
                                 capturable=args.cuda_graph)
    args.out.mkdir(parents=True, exist_ok=False)
    writer = SummaryWriter(str(args.out))
    train_manifest = json.loads((args.train_cache / "manifest.json").read_text())
    eval_manifest = json.loads((args.eval_cache / "manifest.json").read_text())
    sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if any(manifest["weights_sha256"] != sha for manifest in (train_manifest, eval_manifest)):
        raise ValueError("Frozen weights differ between cached splits and the rollout model")
    config = {"train": train_manifest, "eval": eval_manifest, "obs_mode": args.mode,
              "proprio_encoder_type": args.encoder, "frozen_encoder": True, "epochs": args.epochs,
              "batch_size": args.batch, "lr": args.lr, "seed": args.seed}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    best = float("inf")
    graph = None
    static_ids = None
    train_sum = torch.zeros((), device=device)
    def update(ids):
        optimizer.zero_grad(set_to_none=False)
        loss = F.mse_loss(predict(model, train_data, ids), train_data["actions"][ids])
        loss.backward()
        optimizer.step()
        train_sum.add_(loss.detach() * len(ids))

    with (args.out / "epochs.csv").open("w", newline="") as stream:
        csv_log = csv.writer(stream)
        csv_log.writerow(["epoch", "train_loss", "eval_loss", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            order = torch.randperm(len(train_data["actions"]), device="cpu",
                                   generator=torch.Generator().manual_seed(args.seed + epoch)).to(device)
            train_sum.zero_()
            for batch_index, ids in enumerate(order.split(args.batch)):
                if not args.cuda_graph or len(ids) != args.batch or (epoch == 1 and batch_index < 3):
                    update(ids)
                    continue
                if graph is None:
                    static_ids = ids.clone()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        update(static_ids)
                static_ids.copy_(ids)
                graph.replay()
            with torch.no_grad():
                val_sum = torch.zeros((), device=device)
                for start_index in range(0, len(eval_data["actions"]), args.batch):
                    ids = slice(start_index, start_index + args.batch)
                    pred = predict(model, eval_data, ids)
                    val_sum += F.mse_loss(pred, eval_data["actions"][ids]) * len(pred)
            train_loss = (train_sum / len(order)).item()
            val_loss = (val_sum / len(eval_data["actions"])).item()
            seconds = time.monotonic() - start
            csv_log.writerow([epoch, train_loss, val_loss, seconds])
            stream.flush()
            writer.add_scalar("train/loss", train_loss, epoch)
            writer.add_scalar("eval/loss", val_loss, epoch)
            if val_loss < best or epoch == args.epochs:
                checkpoint = {**config, "epoch": epoch, "train_loss": train_loss, "eval_loss": val_loss,
                              "model_state_dict": model.state_dict()}
                if val_loss < best:
                    best = val_loss
                    torch.save(checkpoint, args.out / "best.pt")
                if epoch == args.epochs:
                    torch.save(checkpoint, args.out / "last.pt")
            print(f"{epoch}/{args.epochs} train={train_loss:.6g} eval={val_loss:.6g} seconds={seconds:.1f}", flush=True)
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    create = subs.add_parser("cache")
    create.add_argument("--dataset", type=Path, required=True)
    create.add_argument("--cache", type=Path, required=True)
    fit = subs.add_parser("train")
    fit.add_argument("--train-cache", type=Path, required=True)
    fit.add_argument("--eval-cache", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--mode", choices=["image", "proprio", "both"], required=True)
    fit.add_argument("--encoder", choices=["mlp", "identity"], default="mlp")
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--batch", type=int, default=64)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--cuda-graph", action="store_true", help="Replay the identical fixed-size CUDA update")
    for command in (create, fit):
        command.add_argument("--weights", type=Path, required=True)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    (cache if args.command == "cache" else train)(args)


if __name__ == "__main__":
    main()
