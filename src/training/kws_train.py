"""O2 training: leave-one-speaker-out dev, then a final fit on all non-test speakers, ONNX export.
Never reads the test split. NOT RUN in the authoring environment (no torch)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.training import kws_augment as aug
from src.training import kws_data as kd
from src.training.kws_features import SR, fit_window, log_mel
from src.training.kws_model import INPUT_SHAPE, build_dscnn
from tools.mix_noise import mix as mix_noise


def load_noise(noise_dir):
    if not noise_dir:
        return []
    return [kd.read_wav(p) for p in sorted(Path(noise_dir).glob("*.wav"))]


def make_example(wave, noise_pool, rng, augment):
    if augment:
        wave = aug.speed_perturb(wave, float(rng.choice([0.9, 1.0, 1.1])))
        wave = aug.random_shift(wave, SR // 10, rng)
        if noise_pool and rng.random() < 0.7:
            wave = mix_noise(fit_window(wave, rng), noise_pool[int(rng.integers(len(noise_pool)))],
                             float(rng.uniform(0, 20)), rng).astype(np.float32)
    feat = log_mel(fit_window(wave, rng if augment else None))
    return aug.spec_augment(feat, rng) if augment else feat


def fit(train_waves, train_y, n_classes, epochs, noise_pool, seed, device="cpu"):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_dscnn(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    y_all = np.asarray(train_y)
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(y_all)), max(1, len(y_all) // 32)):
            x = np.stack([make_example(train_waves[i], noise_pool, rng, True) for i in idx])
            xb = torch.from_numpy(x)[:, None].to(device)
            yb = torch.from_numpy(y_all[idx]).long().to(device)
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model


def predict(model, waves, device="cpu"):
    import torch
    model.eval()
    x = np.stack([log_mel(fit_window(w)) for w in waves])
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(x)[:, None].to(device)), dim=1).numpy()


def export_onnx(model, path):
    import torch
    model.eval()
    torch.onnx.export(model, torch.zeros(*INPUT_SHAPE), str(path), input_names=["features"],
                      output_names=["logits"], opset_version=17, dynamo=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--noise-dir")
    ap.add_argument("--neg-sheet", help="seed_negatives_splits.csv; uses train split ONLY for _BACKGROUND_")
    ap.add_argument("--neg-root", help="root folder for --neg-sheet audio files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", help="comma separated; default from kws_core rows")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    rows = kd.read_sheet(a.sheet)
    labels = a.labels.split(",") if a.labels else kd.labels_from_rows(rows)
    if labels[0] != kd.BACKGROUND:
        labels = [kd.BACKGROUND] + labels
    root = Path(a.audio_root)
    cache = {r.file: kd.read_wav(root / r.file) for r in kd.trainable(rows)}
    noise = load_noise(a.noise_dir)
    neg_waves = []
    if a.neg_sheet:
        neg_root = Path(a.neg_root or a.audio_root)
        neg_train = kd.select_negatives(kd.read_negative_splits(a.neg_sheet), "train")
        neg_waves = [kd.read_wav(neg_root / r["file"]) for r in neg_train]
    y = lambda rs: [labels.index(kd.label_of(r, labels)) for r in rs]

    folds = {}
    for spk, tr, dev in kd.loso_folds(rows):
        tr_waves = [cache[r.file] for r in tr] + neg_waves
        tr_y = y(tr) + [0] * len(neg_waves)
        m = fit(tr_waves, tr_y, len(labels), a.epochs, noise, a.seed)
        pred = predict(m, [cache[r.file] for r in dev]).argmax(1)
        folds[spk] = float(np.mean(pred == np.asarray(y(dev))))
    pool = kd.trainable(rows)
    final_waves = [cache[r.file] for r in pool] + neg_waves
    final_y = y(pool) + [0] * len(neg_waves)
    final = fit(final_waves, final_y, len(labels), a.epochs, noise, a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    export_onnx(final, out / "model.onnx")
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False))
    digest = hashlib.sha256((out / "model.onnx").read_bytes()).hexdigest()
    (out / "train_config.json").write_text(json.dumps({
        "sheet": a.sheet, "epochs": a.epochs, "seed": a.seed, "labels": labels,
        "loso_dev_accuracy_by_held_out_speaker": folds, "artifact_sha256": digest,
        "status": "planned", "test_split_used": False}, indent=2))
    print("exported", out / "model.onnx", digest)


if __name__ == "__main__":
    main()
