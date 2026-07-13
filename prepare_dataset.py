"""
Dataset Preparation  v4
========================
Organises your Kaggle dataset into the required structure:
    data/open/    ← open eye images
    data/closed/  ← closed eye images

If your Kaggle folder already has open/ and closed/ subfolders
inside data/, you don't need to run this at all.

Usage (only needed if your folders have different names):
    python prepare_dataset.py --src_open   "data/Open_Eye"   --src_closed "data/Closed_Eye"
    python prepare_dataset.py --demo       # generate 500 synthetic images per class
"""
import os, sys, shutil, argparse
import numpy as np
import cv2
from tqdm import tqdm

IMG_SIZE  = (64, 64)
OUT_OPEN   = "data/open"
OUT_CLOSED = "data/closed"


def copy_images(src_folder, dst_folder, label):
    os.makedirs(dst_folder, exist_ok=True)
    exts  = (".jpg",".jpeg",".png",".bmp",".tiff",".webp")
    files = [f for f in os.listdir(src_folder) if f.lower().endswith(exts)]
    print(f"  Copying {len(files)} {label} images …")
    for i, fname in enumerate(tqdm(files, desc=label)):
        src = os.path.join(src_folder, fname)
        dst = os.path.join(dst_folder, f"{label}_{i:06d}{os.path.splitext(fname)[1]}")
        shutil.copy2(src, dst)
    print(f"  [{label}]  {len(files)} images → {dst_folder}")


def generate_demo(n=500):
    for label, state in [("open", True), ("closed", False)]:
        out = OUT_OPEN if state else OUT_CLOSED
        os.makedirs(out, exist_ok=True)
        for i in tqdm(range(n), desc=label):
            img = np.full(IMG_SIZE, 30, dtype=np.uint8)
            cx, cy = IMG_SIZE[0]//2, IMG_SIZE[1]//2
            cv2.ellipse(img, (cx,cy), (16,13), 0, 0, 360, 180, -1)
            cv2.circle(img, (cx,cy), 7, 20, -1)
            if state:
                cv2.ellipse(img, (cx,cy), (22,14), 0, 180, 360, 220, 2)
                cv2.ellipse(img, (cx,cy), (22,14), 0,   0, 180, 220, 2)
            else:
                cv2.ellipse(img, (cx,cy), (22,5),  0, 0, 360, 220, -1)
            noise = np.random.randint(-15, 15, IMG_SIZE, dtype=np.int16)
            img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out, f"demo_{i:05d}.png"), img)
    print(f"[✓] Demo data: {n} images/class in data/open and data/closed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src_open",   default=None)
    p.add_argument("--src_closed", default=None)
    p.add_argument("--demo",       action="store_true")
    p.add_argument("--n_demo",     type=int, default=500)
    args = p.parse_args()

    if args.demo:
        generate_demo(args.n_demo)
    if args.src_open:
        copy_images(args.src_open,   OUT_OPEN,   "open")
    if args.src_closed:
        copy_images(args.src_closed, OUT_CLOSED, "closed")
    if not any([args.demo, args.src_open, args.src_closed]):
        print("Usage:")
        print("  python prepare_dataset.py --demo")
        print("  python prepare_dataset.py --src_open data/Open_Eye --src_closed data/Closed_Eye")
