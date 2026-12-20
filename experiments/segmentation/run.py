"""Train or evaluate paired classifiers for the paper's downstream protocols."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from d4gig import D4GIG
from .air_models import DANet, SegFormer
from .data import air_samples, urban_samples
from .metrics import confusion, flood, land
from .network import initialize


class Chips(Dataset):
    def __init__(self, paths, mean, sd, urban, augment):
        self.paths, self.urban, self.augment = paths, urban, augment
        self.mean, self.sd = mean[:, None, None], sd[:, None, None]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with np.load(self.paths[i], allow_pickle=False) as data:
            x = (data["x"] - self.mean) / self.sd
            y = data["y"].astype(np.int64)
            if self.urban:
                x = x[2:]  # remove pre-event intensities after joint normalization
            else:
                x = np.where(data["mask"], x, 0.)
                if x.shape[0] == 16:
                    x = np.concatenate([x, np.ones_like(x[:1])])
        if self.augment:
            for axis in (1, 2):
                if torch.rand(()) < .5:
                    x, y = np.flip(x, axis), np.flip(y, axis - 1)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def prepare(samples, cache, urban):
    paths = {}
    n, total, squares = 0, 0., 0.
    for idx, (role, values, labels, mask) in enumerate(tqdm(samples, desc="Prepare downstream inputs")):
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite features.")
        if role == "train":
            valid = values[:, labels != 255].astype(np.float64)
            n += valid.shape[1]
            total += valid.sum(1)
            squares += np.square(valid).sum(1)
        file = cache / f"{idx}.npz"
        np.savez(file, x=values.astype(np.float32), y=labels.astype(np.uint8),
                 mask=True if mask is None else mask)
        paths.setdefault(role, []).append(file)
    if not n:
        raise ValueError("No valid training pixels.")
    mean, second = total / n, squares / n
    if urban:
        for arr in (mean, second):
            arr[:4] = np.tile((arr[:2] + arr[2:4]) * .5, 2)
    sd = np.maximum(second - mean**2, 1e-8 if urban else 1e-12)**.5
    return {k: Chips(v, mean.astype(np.float32), sd.astype(np.float32), urban, k == "train")
            for k, v in paths.items()}


def loss(logits, y, urban):
    if not urban:
        return F.cross_entropy(logits, y, ignore_index=255)
    target = (y > 0).float()
    z = logits[:, 0]
    p = z.sigmoid()
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(z, target) + .4 * dice


@torch.no_grad()
def evaluate(model, loaders, urban, device):
    model.eval()
    counts = np.zeros((3, 2) if urban else (6, 6), dtype=np.int64)
    for loader in loaders:
        for x, y in loader:
            out = model(x.to(device))
            if not torch.isfinite(out).all():
                raise FloatingPointError("Nonfinite segmentation logits.")
            pred = (out[:, 0] > 0) if urban else out.argmax(1)
            counts += confusion(y.numpy(), pred.cpu().numpy(), *counts.shape)
    return counts, (flood if urban else land)(counts)


def run(args, cache):
    urban = args.dataset == "urban"
    limit = 4 if args.smoke else None
    engine = D4GIG("urbansar" if urban else "air", device=args.device) if args.gig else None
    samples = (urban_samples(args.data, args.labels, engine, limit) if urban else
               air_samples(args.data, engine, limit))
    groups = prepare(samples, cache, urban)
    del engine
    if args.model == "attention":
        model = initialize(urban, args.gig)
    else:
        torch.manual_seed(42)
        model = {"danet": DANet, "segformer": SegFormer}[args.model](17 if args.gig else 4)
    model.to(args.device)
    batch = 1 if args.smoke else 4
    scoring = [DataLoader(dataset, batch_size=1 if not urban and not args.gig and name == "test" else batch)
               for name, dataset in groups.items() if name != "train"]
    if args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model", state), strict=True)
        counts, scores = evaluate(model, scoring, urban, args.device)
        print(json.dumps(dict(smoke=args.smoke, scores=scores, confusion=counts.tolist())))
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
    rng = torch.Generator().manual_seed(42)
    best, best_epoch = -1., 0
    for epoch in range(1, 2 if args.smoke else 101):
        model.train()
        if not urban:
            torch.manual_seed(42 + epoch)
            rng.manual_seed(42 + epoch)
        training = DataLoader(groups["train"], batch_size=batch, shuffle=True,
                              generator=rng, num_workers=args.workers)
        for x, y in training:
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(x.to(args.device)), y.to(args.device), urban)
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite training loss.")
            objective.backward()
            optimizer.step()
        schedule.step()
        counts, scores = evaluate(model, scoring, urban, args.device)
        metric = scores["flood_IoU" if urban else "mIoU"]
        if metric > best:
            best, best_epoch = metric, epoch
            torch.save(model.state_dict(), args.output / "best.pth")
        print(json.dumps(dict(smoke=args.smoke, epoch=epoch, best_epoch=best_epoch,
                              scores=scores, confusion=counts.tolist())), flush=True)
        if not urban and epoch - best_epoch >= 20:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("urban", "air"))
    p.add_argument("--model", choices=("attention", "danet", "segformer"), default="attention")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--labels", type=Path, help="Optional aligned subclass PNGs when band 9 is binary")
    p.add_argument("--gig", action="store_true", help="Add predictive KL or AIR posterior features")
    p.add_argument("--weights", type=Path, help="Evaluate a trusted classifier instead of fitting it")
    p.add_argument("--output", type=Path, required=True, help="New run directory, also used for temporary chips")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int)
    p.add_argument("--smoke", action="store_true", help="Use four tiles per split, one epoch, for testing only")
    args = p.parse_args()
    if args.dataset == "urban" and args.model != "attention":
        p.error("DANet and SegFormer apply to AIR only.")
    if args.dataset == "air" and args.labels is not None:
        p.error("--labels applies only to UrbanSARFloods.")
    if args.workers is None:
        args.workers = 0 if args.smoke or (args.dataset == "air" and args.gig) else 4
    if not args.data.is_dir() or (args.labels is not None and not args.labels.is_dir()):
        p.error("Input directory missing.")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as cache:
        run(args, Path(cache))


if __name__ == "__main__":
    main()
