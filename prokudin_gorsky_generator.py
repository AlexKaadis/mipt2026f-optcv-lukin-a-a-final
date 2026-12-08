import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import cv2
    import json
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pathlib import Path

    return Path, cv2, json, np


@app.cell
def _(Path):
    input_dir = Path("rgb_images")
    output_dir = Path("generated_dataset")

    models = ["Сдвиг", "Сдвиг + масштаб + поворот", "Проективное"]
    model_filenames = {
        "Сдвиг": "translation",
        "Сдвиг + масштаб + поворот": "similarity",
        "Проективное": "projective",
    }

    samples_per_model = 1
    seed = 42
    reference_index = 1  # Средняя экспозиция (G) остаётся без случайного преобразования
    frame_value = 0  # 0 — чёрная рамка, 255 — белая рамка
    noise_sigma = 0.0  # Стандартное отклонение шума, 0 — без шума

    # Отступы содержимого каждого кадра: в % от ширины скана / высоты части скана.
    margins_percent = {
        "left": 3.0,
        "right": 3.0,
        "top": 3.0,
        "bottom": 3.0,
    }

    # Диапазоны небольших случайных геометрических искажений.
    geometry_config = {
        "max_shift_percent": 1.0,
        "max_scale_change_percent": 1.0,
        "max_angle_degrees": 1.0,
        "max_projective_fraction": 0.008,
    }
    return (
        frame_value,
        geometry_config,
        input_dir,
        margins_percent,
        model_filenames,
        models,
        noise_sigma,
        output_dir,
        reference_index,
        samples_per_model,
        seed,
    )


@app.cell
def _(np):
    def transform_points(params, points, model):
        x = points[:, 0]
        y = points[:, 1]
        if model == "Сдвиг":
            tx, ty = params
            return np.column_stack((x + tx, y + ty))
        if model == "Сдвиг + масштаб + поворот":
            tx, ty, scale, theta = params
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            x_new = scale * (cos_theta * x - sin_theta * y) + tx
            y_new = scale * (sin_theta * x + cos_theta * y) + ty
            return np.column_stack((x_new, y_new))
        if model == "Проективное":
            tx, ty, scale, theta, g, h = params
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            denominator = g * x + h * y + 1.0
            x_new = (scale * (cos_theta * x - sin_theta * y) + tx) / denominator
            y_new = (scale * (sin_theta * x + cos_theta * y) + ty) / denominator
            return np.column_stack((x_new, y_new))
        raise ValueError(f"Неизвестная модель: {model}")

    return (transform_points,)


@app.cell
def _(cv2, np, transform_points):
    def get_rectangle(x_min, y_min, x_max, y_max):
        return np.array(
            [
                [x_min, y_min],
                [x_max, y_min],
                [x_max, y_max],
                [x_min, y_max],
            ],
            dtype=np.float64,
        )

    def get_parameters(model, width, height, rng, geometry_config, fixed=False):
        shift = geometry_config["max_shift_percent"] / 100.0
        scale_change = geometry_config["max_scale_change_percent"] / 100.0
        max_angle = np.deg2rad(geometry_config["max_angle_degrees"])
        projective_fraction = geometry_config["max_projective_fraction"]

        tx = 0.0 if fixed else rng.uniform(-shift * width, shift * width)
        ty = 0.0 if fixed else rng.uniform(-shift * height, shift * height)
        if model == "Сдвиг":
            return np.array([tx, ty], dtype=np.float64)

        scale = 1.0 if fixed else rng.uniform(1.0 - scale_change, 1.0 + scale_change)
        theta = 0.0 if fixed else rng.uniform(-max_angle, max_angle)
        if model == "Сдвиг + масштаб + поворот":
            return np.array([tx, ty, scale, theta], dtype=np.float64)

        if model == "Проективное":
            g = 0.0 if fixed else rng.uniform(-projective_fraction, projective_fraction) / width
            h = 0.0 if fixed else rng.uniform(-projective_fraction, projective_fraction) / height
            return np.array([tx, ty, scale, theta, g, h], dtype=np.float64)
        raise ValueError(f"Неизвестная модель: {model}")

    def get_original_quad(width, height, content_width, content_height, params, model):
        # Масштаб 1 соответствует одному пикселю скана на один пиксель оригинала.
        # Размер области меньше оригинала благодаря отступам рамки.
        x_half = (content_width - 1) / 2.0
        y_half = (content_height - 1) / 2.0
        centered_points = get_rectangle(-x_half, -y_half, x_half, y_half)

        # Переносим геометрическую модель в центр RGB, чтобы маленькие tx, ty и theta
        # не уводили углы исходного кадра за границы изображения.
        original_points = transform_points(params, centered_points, model)
        original_points += np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        return centered_points, original_points

    def is_valid_quad(centered_points, original_quad, params, model, width, height):
        if not np.isfinite(original_quad).all():
            return False
        if model == "Проективное":
            g, h = params[-2:]
            denominator = 1.0 + g * centered_points[:, 0] + h * centered_points[:, 1]
            if np.min(denominator) <= 0.0:
                return False
        if not cv2.isContourConvex(original_quad.astype(np.float32)):
            return False
        x = original_quad[:, 0]
        y = original_quad[:, 1]
        return bool(
            np.all((x >= 0.0) & (x <= width - 1))
            and np.all((y >= 0.0) & (y <= height - 1))
        )

    def sample_original_quad(
        width, height, content_width, content_height, model, rng, geometry_config, fixed=False
    ):
        for _ in range(500):
            params = get_parameters(model, width, height, rng, geometry_config, fixed)
            centered_points, original_quad = get_original_quad(
                width, height, content_width, content_height, params, model
            )
            if is_valid_quad(centered_points, original_quad, params, model, width, height):
                return original_quad
            if fixed:
                break
        raise ValueError(
            "Не удалось разместить четырёхугольник внутри оригинала. "
            "Уменьшите диапазоны преобразований или увеличьте отступы рамки."
        )

    return get_rectangle, sample_original_quad


@app.cell
def _(cv2, get_rectangle, np, sample_original_quad):
    def generate_scan(
        image,
        model,
        rng,
        margins_percent,
        geometry_config,
        reference_index=1,
        frame_value=0,
        noise_sigma=0.0,
    ):
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("На вход требуется цветное изображение RGB с тремя каналами.")
        if image.dtype != np.uint8:
            raise ValueError("Ожидается 8-битное изображение (uint8).")
        if frame_value not in (0, 255):
            raise ValueError("Цвет рамки должен быть 0 или 255.")
        if noise_sigma < 0:
            raise ValueError("noise_sigma должен быть неотрицательным.")
        if reference_index not in (0, 1, 2):
            raise ValueError("reference_index должен быть равен 0, 1 или 2.")

        height, width = image.shape[:2]
        if min(width, height) < 32:
            raise ValueError("Для генерации требуется изображение минимум 32x32 пикселя.")
        for name, percent in margins_percent.items():
            if not 0 <= percent < 40:
                raise ValueError(f"Некорректный отступ {name}: {percent}%")

        # Три кадра одинаковой высоты. Две линии разреза имеют y = H и y = 2H.
        scan = np.full((3 * height, width), frame_value, dtype=np.uint8)
        left = round(width * margins_percent["left"] / 100.0)
        right = round(width * margins_percent["right"] / 100.0)
        top = round(height * margins_percent["top"] / 100.0)
        bottom = round(height * margins_percent["bottom"] / 100.0)
        content_width = width - left - right
        content_height = height - top - bottom
        if min(content_width, content_height) < 3:
            raise ValueError("После отступов осталось слишком мало пикселей для кадра.")

        channels = ["B", "G", "R"]
        transforms = []
        for panel_index, channel in enumerate(channels):
            y_start = panel_index * height
            scan_quad = get_rectangle(
                left,
                y_start + top,
                width - right - 1,
                y_start + height - bottom - 1,
            )
            original_quad = sample_original_quad(
                width,
                height,
                content_width,
                content_height,
                model,
                rng,
                geometry_config,
                fixed=panel_index == reference_index,
            )

            # Локальный прямоугольник кадра на скане -> четырёхугольник в RGB.
            # Матрица нужна только OpenCV для интерполяции; в GT сохраняем лишь пары углов.
            local_quad = get_rectangle(0, 0, content_width - 1, content_height - 1)
            matrix = cv2.getPerspectiveTransform(
                local_quad.astype(np.float32), original_quad.astype(np.float32)
            )
            channel_index = {"B": 2, "G": 1, "R": 0}[channel]
            channel_image = image[:, :, channel_index]
            warped = cv2.warpPerspective(
                channel_image,
                matrix,
                (content_width, content_height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=frame_value,
            )
            if noise_sigma > 0:
                noise = rng.normal(0, noise_sigma, warped.shape)
                warped = np.clip(warped.astype(np.float64) + noise, 0, 255).astype(np.uint8)

            scan[
                y_start + top:y_start + height - bottom,
                left:width - right,
            ] = warped
            transforms.append(
                {
                    "channel": channel,
                    "scan_quad": scan_quad.astype(int).tolist(),
                    "original_quad": original_quad.round(6).tolist(),
                }
            )

        gt = {
            "model": model,
            "corner_order": ["top_left", "top_right", "bottom_right", "bottom_left"],
            "original_size": {"width": width, "height": height},
            "scan_size": {"width": width, "height": 3 * height},
            "transforms": transforms,
        }
        config = {
            "scan_size": {"width": width, "height": 3 * height},
            "channel_order": channels,
            "crop_margins_percent": margins_percent.copy(),
            "cut_lines_y": [height, 2 * height],
        }
        return scan, gt, config

    return (generate_scan,)


@app.cell
def _(
    cv2,
    frame_value,
    generate_scan,
    geometry_config,
    input_dir,
    json,
    manifest,
    margins_percent,
    model_filenames,
    models,
    noise_sigma,
    np,
    output_dir,
    reference_index,
    samples_per_model,
    seed,
):
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    image_paths = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )
    rng = np.random.default_rng(seed)
    rows = []

    for image_path in image_paths:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            print(f"Не удалось открыть изображение: {image_path}")
            continue
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_name = f"{image_path.stem}_{image_path.suffix.lower().lstrip('.')}"

        for model in models:
            for sample_index in range(samples_per_model):
                scan, gt, config = generate_scan(
                    image,
                    model,
                    rng,
                    margins_percent,
                    geometry_config,
                    reference_index=reference_index,
                    frame_value=frame_value,
                    noise_sigma=noise_sigma,
                )
                name = f"{image_name}_{model_filenames[model]}_{sample_index:03d}"
                scan_path = output_dir / f"{name}_scan.png"
                gt_path = output_dir / f"{name}_gt.json"
                config_path = output_dir / f"{name}_config.json"

                if not cv2.imwrite(str(scan_path), scan):
                    raise OSError(f"Не удалось сохранить {scan_path}")
                gt["original_image"] = str(image_path)
                with gt_path.open("w", encoding="utf-8") as file:
                    json.dump(gt, file, ensure_ascii=False, indent=2)
                with config_path.open("w", encoding="utf-8") as file:
                    json.dump(config, file, ensure_ascii=False, indent=2)
                rows.append(
                    {
                        "Изображение": str(image_path),
                        "Метод": model,
                        "Скан": str(scan_path),
                        "GT": str(gt_path),
                        "Конфиг": str(config_path),
                    }
                )

    print(f"Исходных RGB-изображений: {len(image_paths)}")
    print(f"Создано сканов: {len(manifest)}")
    print(f"Результаты сохранены в папку: {output_dir.resolve()}")
    if not image_paths:
        print(f"Добавьте RGB-изображения в папку: {input_dir.resolve()}")
    return


if __name__ == "__main__":
    app.run()
