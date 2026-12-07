"""Сравнение ResNet-50 и ViT-B/16 на чистых и зашумлённых изображениях."""
import argparse
import csv
import json
import random
import re
import sqlite3
from contextlib import closing
from collections import defaultdict, deque
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def find_images(folder, clean=False):
    if not folder.is_dir():
        raise ValueError(f"Папка не найдена: {folder}")
    images = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            name = path.stem
            if clean:
                name = re.sub(r"^(ILSVRC2012_val_\d{8})_n\d{8}$", r"\1", name)
            if name in images:
                raise ValueError(f"Повтор имени в {folder}: {name}")
            images[name] = path
    if not images:
        raise ValueError(f"В папке нет изображений: {folder}")
    return images


def match_images(args):
    clean = find_images(args.clean, clean=True)
    noisy = [find_images(args.noise / str(level)) for level in args.levels]
    classes = sorted({path.parent.name for path in noisy[0].values()})
    if args.classes:
        classes = args.classes.read_text().split()
    if len(classes) != 1000 or len(set(classes)) != 1000:
        raise ValueError("Нужны все 1000 папок классов в ImageNet-C или --classes с полным порядком WNID.")
    class_numbers = {name: index for index, name in enumerate(classes)}
    groups = defaultdict(list)
    for name in sorted(noisy[0].keys() & clean.keys()):
        variants = [paths.get(name) for paths in noisy]
        if any(path is None for path in variants):
            raise ValueError(f"Для {name} отсутствует один из уровней шума")
        class_code = variants[0].parent.name
        if any(path.parent.name != class_code for path in variants):
            raise ValueError(f"Несовпадение класса для {name}")
        class_suffix = clean[name].stem.removeprefix(name + "_")
        if re.fullmatch(r"n\d{8}", class_suffix) and class_suffix != class_code:
            raise ValueError(f"Несовпадение класса в имени файла {clean[name].name}")
        if clean[name].parent.name in class_numbers and clean[name].parent.name != class_code:
            raise ValueError(f"Несовпадение класса чистого изображения {name}")
        groups[class_code].append((name, class_numbers[class_code], clean[name], variants))
    if sum(map(len, groups.values())) < args.limit:
        raise ValueError(f"Найдено пар меньше запрошенных {args.limit}")
    randomizer = random.Random(args.seed)
    queues = []
    for group in groups.values():
        randomizer.shuffle(group)
        queues.append(deque(group))
    randomizer.shuffle(queues)
    queue = deque(queues)
    rows = []
    while len(rows) < args.limit:
        group = queue.popleft()
        rows.append(group.popleft())
        if group:
            queue.append(group)
    return rows


def read_image(path, clean=False):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if clean:
        # Как в ImageNet-C: короткая сторона 256, затем обрезка по центру до 224.
        if image.size != (224, 224):
            width, height = image.size
            short_side = min(width, height)
            image = image.resize((width * 256 // short_side, height * 256 // short_side), Image.Resampling.BILINEAR)
            left, top = (round((side - 224) / 2) for side in image.size)
            image = image.crop((left, top, left + 224, top + 224))
    if image.size != (224, 224):
        raise ValueError(f"Ожидалось изображение 224×224: {path}")
    return np.array(image)


def image_versions(row, levels):
    _, _, clean_path, noisy_paths = row
    clean = read_image(clean_path, clean=True)
    yield "clean", 0, clean, clean
    yield "filtered", 0, clean, cv2.bilateralFilter(clean, 9, 75, 75)
    for level, path in zip(levels, noisy_paths):
        noisy = read_image(path)
        yield "noisy", level, clean, noisy
        yield "filtered", level, clean, cv2.bilateralFilter(noisy, 9, 75, 75)


def load_models(device_name):
    import torch
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16

    device = torch.device(device_name)
    color_mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    color_std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    model_choices = {
        "ResNet-50": (resnet50, ResNet50_Weights.IMAGENET1K_V1),
        "ViT-B/16": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_V1),
    }
    models = {name: build_model(weights=weights).eval().to(device)
              for name, (build_model, weights) in model_choices.items()}

    def predict(images):
        batch = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2)
        batch = (batch.float().div(255) - color_mean) / color_std
        with torch.inference_mode():
            return {name: model(batch).argmax(1).cpu().tolist() for name, model in models.items()}
    return predict


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_answers(correct_before, correct_after):
    correct_before = np.asarray(correct_before, dtype=bool)
    correct_after = np.asarray(correct_after, dtype=bool)
    n = len(correct_before)
    fixed_count = int(np.sum(~correct_before & correct_after))
    new_error_count = int(np.sum(correct_before & ~correct_after))
    # Считаем интервал по двум долям: исправленным и новым ошибкам.
    fixed_interval = binomtest(fixed_count, n).proportion_ci(confidence_level=.975, method="exact")
    error_interval = binomtest(new_error_count, n).proportion_ci(confidence_level=.975, method="exact")
    return dict(n=n, gained=fixed_count, lost=new_error_count, delta_pp=100 * (fixed_count-new_error_count)/n,
                ci95_low_pp=100 * (fixed_interval.low-error_interval.high),
                ci95_high_pp=100 * (fixed_interval.high-error_interval.low),
                mcnemar_p=binomtest(fixed_count, fixed_count+new_error_count).pvalue if fixed_count+new_error_count else 1.0)


def run(args, pairs, predict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = {
        "protocol_version": 2, "levels": args.levels, "seed": args.seed,
        "sample_size": len(pairs), "classes": len({row[1] for row in pairs}),
        "device": args.device, "batch_size": args.batch_size,
        "filter": {"diameter": 9, "sigma_color": 75, "sigma_space": 75},
        "weights": "torchvision IMAGENET1K_V1 for both models",
    }
    run_signature = json.dumps([settings, [(n, y, str(c.resolve()),
                          [str(x.resolve()) for x in paths]) for n,y,c,paths in pairs]],
                          ensure_ascii=False)
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.output / "checkpoint.sqlite3")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS batches (start INTEGER PRIMARY KEY, payload TEXT)")
            db.execute("INSERT OR IGNORE INTO manifest VALUES (1, ?)", (run_signature,))
        if db.execute("SELECT value FROM manifest WHERE id=1").fetchone()[0] != run_signature:
            raise ValueError("Параметры или пары файлов изменились. Укажите новую папку результатов.")
        answers = defaultdict(lambda: [[], []])
        image_scores = defaultdict(lambda: [[], []])
        remaining_pairs = iter(pairs)
        for index, batch in enumerate(iter(lambda: list(islice(remaining_pairs, args.batch_size)), [])):
            start = index * args.batch_size
            saved_batch = db.execute("SELECT payload FROM batches WHERE start=?", (start,)).fetchone()
            if saved_batch:
                batch_results = json.loads(saved_batch[0])
            else:
                batch_results = []
                for group in zip(*(image_versions(row, args.levels) for row in batch)):
                    condition, level = group[0][:2]
                    images = [item[3] for item in group]
                    predictions = predict(images)
                    psnr, ssim = [], []
                    if condition != "clean":
                        for _, _, clean, image in group:
                            score = None if np.array_equal(clean, image) else float(
                                peak_signal_noise_ratio(clean, image, data_range=255))
                            psnr.append(score)
                            ssim.append(float(structural_similarity(clean, image, data_range=255, channel_axis=-1)))
                    batch_results.append([condition, level, predictions, psnr, ssim])
                with db:
                    db.execute("INSERT OR IGNORE INTO batches VALUES (?, ?)",
                               (start, json.dumps(batch_results, allow_nan=False)))
                print(f"Сохранено {start + len(batch)}/{len(pairs)} фотографий", flush=True)
            for condition, level, predictions, psnr, ssim in batch_results:
                for name, predicted_labels in predictions.items():
                    correct_labels, model_labels = answers[name, condition, level]
                    correct_labels.extend(row[1] for row in batch)
                    model_labels.extend(predicted_labels)
                if condition != "clean":
                    all_psnr, all_ssim = image_scores[condition, level]
                    all_psnr.extend(psnr)
                    all_ssim.extend(ssim)
    accuracy = {key: accuracy_score(*values) for key, values in answers.items()}
    correct = {key: np.equal(*values) for key, values in answers.items()}
    results = []
    comparisons = []
    for (model, condition, level), (correct_labels, model_labels) in answers.items():
        precision, recall, f1, _ = precision_recall_fscore_support(
            correct_labels, model_labels, labels=sorted(set(correct_labels)), average="macro", zero_division=0
        )
        key = model, condition, level
        score = accuracy[key]
        interval = binomtest(int(correct[key].sum()), len(correct_labels)).proportion_ci(method="wilson")
        change = 100 * (score - accuracy[model, "clean", 0])
        gain = 100 * (score - accuracy[model, "noisy", level]) if condition == "filtered" and level else ""
        results.append(dict(model=model, condition=condition, level=level, n=len(correct_labels),
                            accuracy=score, accuracy_ci95_low=interval.low, accuracy_ci95_high=interval.high,
                            precision_macro=precision, recall_macro=recall, f1_macro=f1,
                            delta_vs_clean_pp=change, filter_gain_pp=gain))
        if condition != "clean":
            baseline = (model, "noisy", level) if condition == "filtered" and level else (model, "clean", 0)
            comparisons.append(dict(comparison="within_model", model=model, condition=condition,
                level=level, reference_model=model, reference_condition=baseline[1], reference_level=baseline[2],
                **compare_answers(correct[baseline], correct[key])))
        if model == "ViT-B/16":
            baseline = "ResNet-50", condition, level
            comparisons.append(dict(comparison="between_models", model=model, condition=condition,
                level=level, reference_model=baseline[0], reference_condition=condition, reference_level=level,
                **compare_answers(correct[baseline], correct[key])))
    adjusted_p = 0.0
    for position, row in enumerate(sorted(comparisons, key=lambda row: row["mcnemar_p"])):
        adjusted_p = max(adjusted_p, min(1.0, row["mcnemar_p"] * (len(comparisons) - position)))
        row["mcnemar_p_holm"] = adjusted_p
    save_csv(args.output / "classification.csv", results)
    save_csv(args.output / "paired_comparisons.csv", comparisons)
    image_quality = []
    for (condition, level), (psnr, ssim) in image_scores.items():
        finite_psnr = [value for value in psnr if value is not None]
        image_quality.append(dict(condition=condition, level=level, n=len(psnr),
            psnr_finite_mean_db=float(np.mean(finite_psnr)) if finite_psnr else "",
            psnr_finite_n=len(finite_psnr), psnr_infinite_n=len(psnr)-len(finite_psnr), ssim=float(np.mean(ssim))))
    save_csv(args.output / "image_quality.csv", image_quality)
    save_csv(args.output / "sample.csv", [dict(image=name, label=label) for name, label, *_ in pairs])
    (args.output / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    levels = [0, *args.levels]
    figure, plot = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for model, color in zip(dict.fromkeys(row["model"] for row in results), ["#146c60", "#733f86"]):
        for filtered in (False, True):
            conditions_to_plot = ["filtered"] * len(levels) if filtered else ["clean", *["noisy"] * len(args.levels)]
            plot.plot(levels, [100 * accuracy[model, c, n] for c, n in zip(conditions_to_plot, levels)],
                      marker="o", linestyle="--" if filtered else "-", color=color,
                      label=f"{model}, " + ("с фильтром" if filtered else "без фильтра"))
    plot.set(xlabel="Уровень шума ImageNet-C", ylabel="Доля верных ответов, %", xticks=levels, ylim=(0, 100))
    plot.grid(alpha=.22)
    plot.legend()
    figure.savefig(args.output / "accuracy.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=Path, help="1000 WNID в порядке индексов модели, для сокращённого архива")
    parser.add_argument("--levels", type=int, nargs=3, choices=range(1, 6), default=[1, 3, 5])
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    args.levels.sort()
    if len(set(args.levels)) != 3 or min(args.limit, args.batch_size) < 1:
        parser.error("Нужны три разных уровня, положительный размер выборки и пакета.")
    if args.output.exists() and not (args.output / "checkpoint.sqlite3").is_file():
        parser.error("Укажите новую папку или папку с checkpoint.sqlite3.")
    try:
        pairs = match_images(args)
        run(args, pairs, load_models(args.device))
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
