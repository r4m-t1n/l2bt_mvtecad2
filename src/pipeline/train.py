import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import backbones, batch_size, classes, data_path, epochs, lr, runs_path, seed, get_folder
from .data import CropDataset, get_files
from .model import make_model, set_seed, get_students


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=sorted(backbones), required=True)
    parser.add_argument("--category", choices=classes, required=True)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--data-root", default=str(data_path))
    parser.add_argument("--runs", default=str(runs_path))
    args = parser.parse_args()

    save_dir = get_folder(args.backbone, args.category, args.runs)
    save_dir.mkdir(parents=True, exist_ok=True)
    if (save_dir / "students.pt").exists():
        print(f"[train] {save_dir}/students.pt exists")
        return
    crop = backbones[args.backbone]["crop"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    files = list(get_files(Path(args.data_root), args.category, "train").image_path)
    l2bt = make_model(args.backbone, args.lr).to(dev)
    model = l2bt.model
    opt = l2bt.configure_optimizers()
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    info = {"backbone": args.backbone, "category": args.category, "crop": crop, "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr, "train_images": len(files), "seed": seed,
            "workers": args.workers}

    start_epoch = 0
    hist = []
    last_file = save_dir / "last.pt"
    if last_file.exists():
        ckpt = torch.load(last_file, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["students"], strict=False)
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        hist = ckpt["history"]
        print(f"[train] resuming after epoch {start_epoch}")
    print(f"[train] {args.backbone}/{args.category}: {len(files)} images, crop {crop}, {args.epochs} epochs")

    model.train()
    start_time = time.time()
    for epoch in range(start_epoch, args.epochs):
        epoch_time = time.time()
        g = torch.Generator().manual_seed(seed * 1000 + epoch)
        loader = DataLoader(CropDataset(files, crop), batch_size=args.batch_size, shuffle=True, generator=g,
                            num_workers=args.workers, pin_memory=(dev.type == "cuda"))
        loss_sum = 0.0
        count = 0
        for x in loader:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                loss = model(x.to(dev, non_blocking=True))["loss"]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum = loss_sum + loss.item() * len(x)
            count = count + len(x)
        hist.append({"epoch": epoch + 1, "loss": loss_sum / count, "seconds": round(time.time() - epoch_time, 1)})
        left = (time.time() - start_time) / (epoch + 1 - start_epoch) * (args.epochs - epoch - 1) / 60
        print(f"[train] {args.backbone}/{args.category} epoch {epoch + 1}/{args.epochs} "
              f"loss {loss_sum / count:.5f}  eta {left:.0f} min", flush=True)
        torch.save({"students": get_students(model), "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "history": hist}, save_dir / "last.tmp")
        (save_dir / "last.tmp").replace(last_file)

    torch.save({"students": get_students(model), "config": info, "history": hist}, save_dir / "students.pt")
    (save_dir / "train_history.json").write_text(json.dumps({"config": info, "history": hist}, indent=2))
    last_file.unlink(missing_ok=True)
    print(f"[train] done: {save_dir}/students.pt")


if __name__ == "__main__":
    main()
