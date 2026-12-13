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

    return Path, cv2, json, np, pd, plt


@app.cell
def _(Path):
    project_root = Path(__file__).resolve().parent.parent
    synthetic_dir = project_root / "generated_dataset"
    real_dir = project_root / "alignment_results"
    real_scans_dir = project_root / "scans"
    output_dir = project_root / "reconstruction_results_custom"

    source_mode = "both"  # "synthetic", "real", "both"
    max_samples = None

    pixel_step = 3

    max_registration_pixels = 50_000
    max_iterations = 180
    max_function_evaluations = 800
    max_shift_percent = 8.0
    max_scale_change_percent = 5.0
    max_angle_degrees = 3.0
    mi_bins = 24
    overlap_threshold = 0.65
    real_trim_percent = 6.0
    return (
        max_angle_degrees,
        max_function_evaluations,
        max_iterations,
        max_registration_pixels,
        max_samples,
        max_scale_change_percent,
        max_shift_percent,
        mi_bins,
        output_dir,
        overlap_threshold,
        pixel_step,
        real_dir,
        real_scans_dir,
        real_trim_percent,
        source_mode,
        synthetic_dir,
    )


@app.cell
def _(Path, json):
    def read_json(path):
        with Path(path).open("r", encoding="utf-8") as file:
            return json.load(file)

    def find_scan(image_path, config_path, real_scans_dir):
        path = Path(image_path.replace("\\", "/"))
        candidates = [
            real_scans_dir / path.name, real_scans_dir.parent / path,
            config_path.parent / path, path,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def collect_samples(source_mode, synthetic_dir, real_dir, real_scans_dir, max_samples):
        samples = []
        warnings = []
        if source_mode not in ("synthetic", "real", "both"):
            raise ValueError("source_mode должен быть synthetic, real или both")
        if source_mode in ("synthetic", "both"):
            for scan_path in sorted(synthetic_dir.glob("*_scan.png")):
                name = scan_path.name.removesuffix("_scan.png")
                gt_path = synthetic_dir / f"{name}_gt.json"
                config_path = synthetic_dir / f"{name}_config.json"
                if not gt_path.is_file() or not config_path.is_file():
                    warnings.append(f"Нет GT/конфига: {scan_path}")
                    continue
                gt = read_json(gt_path)
                if gt.get("model") != "Сдвиг + масштаб + поворот":
                    continue
                samples.append({
                    "kind": "synthetic", "name": name, "scan_path": scan_path,
                    "gt_path": gt_path, "config_path": config_path,
                    "gt": gt, "config": read_json(config_path),
                })
        if source_mode in ("real", "both"):
            for config_path in sorted(real_dir.glob("*_config.json")):
                name = config_path.name.removesuffix("_config.json")
                gt_path = real_dir / f"{name}_gt.json"
                if not gt_path.is_file():
                    warnings.append(f"Нет GT: {config_path}")
                    continue
                gt = read_json(gt_path)
                if "similarity" not in gt.get("models", {}):
                    continue
                config = read_json(config_path)
                scan_path = find_scan(config.get("image_path", ""), config_path, real_scans_dir)
                if scan_path is None:
                    warnings.append(f"Не найден исходный скан: {name}")
                    continue
                samples.append({
                    "kind": "real", "name": name, "scan_path": scan_path,
                    "gt_path": gt_path, "config_path": config_path,
                    "gt": gt, "config": config,
                })
        if max_samples is not None:
            samples = samples[:int(max_samples)]
        return samples, warnings

    return (collect_samples,)


@app.cell
def _(cv2, np):
    def similarity_matrix(params):
        tx, ty, scale, theta = params
        c, s = np.cos(theta), np.sin(theta)
        return np.array([
            [scale * c, -scale * s, tx],
            [scale * s, scale * c, ty],
        ], dtype=np.float64)

    def similarity_points(params, points):
        matrix = similarity_matrix(params)
        return points @ matrix[:, :2].T + matrix[:, 2]

    def make_mask(shape, margins):
        height, width = shape
        left = round(width * margins["left"] / 100)
        right = round(width * margins["right"] / 100)
        top = round(height * margins["top"] / 100)
        bottom = round(height * margins["bottom"] / 100)
        if width - left - right < 10 or height - top - bottom < 10:
            raise ValueError("Слишком большие отступы")
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[top:height - bottom, left:width - right] = 255
        return mask

    def load_panels(sample, real_trim_percent):
        scan = cv2.imread(str(sample["scan_path"]), cv2.IMREAD_GRAYSCALE)
        if scan is None:
            raise OSError(f"Не удалось прочитать {sample['scan_path']}")
        height, width = scan.shape
        config = sample["config"]
        if sample["kind"] == "synthetic":
            bounds = list(config["cut_lines_y"])
            margins = config["crop_margins_percent"]
        else:
            bounds = list(config["bounds"])
            margins = dict.fromkeys(["left", "right", "top", "bottom"], real_trim_percent)
        if len(bounds) != 2 or not 0 < bounds[0] < bounds[1] < height:
            raise ValueError(f"Некорректные линии разрезки: {bounds}")
        expected = config.get("scan_size")
        if expected and (expected["width"] != width or expected["height"] != height):
            raise ValueError("Размер скана отличается от размера в конфиге")
        ranges = list(zip([0] + bounds, bounds + [height]))
        panels = [scan[start:end].copy() for start, end in ranges]
        masks = [make_mask(panel.shape, margins) for panel in panels]
        return scan, panels, masks, bounds

    def warp_panel(panel, params, shape, interpolation=cv2.INTER_LINEAR):
        height, width = shape
        return cv2.warpAffine(
            panel, similarity_matrix(params), (width, height),
            flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

    return load_panels, similarity_points, warp_panel


@app.cell
def _(cv2, np):
    def standardize_brightness(image, mask):
        pixels = image[mask > 0].astype(np.float32)
        mean, std = float(pixels.mean()), max(float(pixels.std()), 10.0)
        return (image.astype(np.float32) - mean) / std

    def make_registration_data(reference, moving, ref_mask, mov_mask,
                               pixel_step, max_registration_pixels):
        if pixel_step < 1 or max_registration_pixels < 1:
            raise ValueError("pixel_step и max_registration_pixels должны быть >= 1")

        useful_pixels = np.count_nonzero(ref_mask)
        step_by_limit = int(np.ceil(np.sqrt(useful_pixels / max_registration_pixels)))
        effective_step = max(int(pixel_step), step_by_limit)

        grid_y, grid_x = np.mgrid[
            0:reference.shape[0]:effective_step,
            0:reference.shape[1]:effective_step,
        ]
        valid_ref = ref_mask[::effective_step, ::effective_step] > 0
        if not np.any(valid_ref):
            raise ValueError("После выборки не осталось пикселей эталонного кадра")

        ys, xs = np.where(valid_ref)
        row_slice = slice(int(ys.min()), int(ys.max()) + 1)
        col_slice = slice(int(xs.min()), int(xs.max()) + 1)
        selected = np.s_[row_slice, col_slice]
        valid_ref = valid_ref[selected]
        xx = grid_x[selected].astype(np.float32)
        yy = grid_y[selected].astype(np.float32)
        if max(*xx.shape, *moving.shape) >= 32767:
            raise ValueError("Размер стороны кадра превышает лимит cv2.remap (32767)")

        return {
            "xx": xx, "yy": yy, "valid_reference": valid_ref,
            "reference": reference[::effective_step, ::effective_step][
                selected].astype(np.float32),
            "reference_normalized": standardize_brightness(reference, ref_mask)[
                ::effective_step, ::effective_step][selected],
            "moving": moving.astype(np.float32),
            "moving_normalized": standardize_brightness(moving, mov_mask),
            "moving_mask": mov_mask,
            "pixel_step": effective_step,
            "sample_count": int(np.count_nonzero(valid_ref)),
        }

    def to_params(z):
        return np.array([z[0], z[1], 1 + z[2] / 100, np.deg2rad(z[3])])

    def sample_moving(data, z, criterion):
        tx, ty, scale, theta = to_params(z)
        c, s = np.cos(theta), np.sin(theta)
        x, y = data["xx"] - tx, data["yy"] - ty
        map_x = ((c * x + s * y) / scale).astype(np.float32)
        map_y = ((-s * x + c * y) / scale).astype(np.float32)
        image = data["moving_normalized"] if criterion == "l1" else data["moving"]
        values = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.remap(data["moving_mask"], map_x, map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT) > 0
        # При оценке используем только исходно выбранные пиксели эталона.
        valid = mask & data["valid_reference"]
        return values[valid], valid

    def soft_mutual_information(a, b, bins):
        a = np.clip(a * (bins - 1) / 255, 0, bins - 1)
        b = np.clip(b * (bins - 1) / 255, 0, bins - 1)
        ai = a.astype(np.int32)
        bi = b.astype(np.int32)
        aj = np.minimum(ai + 1, bins - 1)
        bj = np.minimum(bi + 1, bins - 1)
        da, db = a - ai, b - bi
        counts = (
            np.bincount(ai * bins + bi, weights=(1-da)*(1-db), minlength=bins*bins)
            + np.bincount(aj * bins + bi, weights=da*(1-db), minlength=bins*bins)
            + np.bincount(ai * bins + bj, weights=(1-da)*db, minlength=bins*bins)
            + np.bincount(aj * bins + bj, weights=da*db, minlength=bins*bins)
        ).reshape(bins, bins)
        pxy = counts / max(counts.sum(), 1.0)
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        independent = px @ py
        nonzero = pxy > 0
        return float(np.sum(pxy[nonzero] * np.log(pxy[nonzero] / independent[nonzero])))

    def registration_loss(data, z, criterion, mi_bins, overlap_threshold):
        moving_values, valid = sample_moving(data, z, criterion)
        coverage = float(np.count_nonzero(valid) / data["sample_count"])
        if coverage < overlap_threshold:
            return 10.0 + 10.0 * (overlap_threshold - coverage), coverage
        if criterion == "l1":
            reference_values = data["reference_normalized"][valid]
            loss = float(np.mean(np.abs(reference_values - moving_values)))
        elif criterion == "mi":
            reference_values = data["reference"][valid]
            loss = -soft_mutual_information(reference_values, moving_values, mi_bins)
        else:
            raise ValueError(f"Неизвестный критерий: {criterion}")
        # Штраф за потерю пикселей при сдвиге изображения за пределы кадра.
        loss += 0.15 * (1.0 - coverage)
        return loss, coverage

    return make_registration_data, registration_loss, to_params


@app.cell
def _(make_registration_data, np, registration_loss, to_params):
    def estimate_alignment(reference, moving, ref_mask, mov_mask, criterion,
                           pixel_step, max_registration_pixels,
                           max_iterations, max_function_evaluations,
                           max_shift_percent, max_scale_change_percent,
                           max_angle_degrees, mi_bins, overlap_threshold):
        data = make_registration_data(reference, moving, ref_mask, mov_mask,
                                      pixel_step, max_registration_pixels)
        height, width = reference.shape
        lower = np.array([
            -width * max_shift_percent / 100,
            -height * max_shift_percent / 100,
            -max_scale_change_percent, -max_angle_degrees,
        ])
        upper = -lower

        def objective(z):
            return registration_loss(data, z, criterion, mi_bins, overlap_threshold)[0]

        x_step = max(2.0, width * 0.01)
        y_step = max(2.0, height * 0.02)
        starts = [np.array([x, y, 0.0, 0.0], dtype=np.float64)
                  for x in (-x_step, 0.0, x_step)
                  for y in (-y_step, 0.0, y_step)]
        z0 = min([np.clip(z, lower, upper) for z in starts], key=objective)
        start_loss = objective(z0)
        history = [{"iteration": 0, "loss": float(start_loss)}]

        # метод Нелдера — Мида (симплекс из n+1 точек). Все вычисления функции потерь идут на одной и той же сетке пикселей. Разные единицы параметров учитываем размером начального симплекса.
        initial_steps = np.array([x_step, y_step, 0.5, 0.3])
        simplex = [z0.copy()]
        for i, step in enumerate(initial_steps):
            vertex = z0.copy()
            vertex[i] = min(upper[i], z0[i] + step)
            if vertex[i] == z0[i]:
                vertex[i] = max(lower[i], z0[i] - step)
            simplex.append(vertex)
        simplex = np.asarray(simplex)
        nfev = 0

        def evaluate(z):
            nonlocal nfev
            nfev += 1
            return float(objective(z))

        values = np.array([evaluate(v) for v in simplex])
        best = simplex[np.argmin(values)].copy()
        best_loss = float(values.min())
        success = False
        message = "Достигнут лимит итераций"
        nit = 0
        for iteration in range(1, max_iterations + 1):
            # За итерацию возможны отражение, сжатие и уменьшение 4 вершин.
            if nfev + len(z0) + 2 > max_function_evaluations:
                message = "Достигнут лимит вычислений функции"
                break
            order = np.argsort(values)
            simplex, values = simplex[order], values[order]
            if (np.max(np.abs((simplex[1:] - simplex[0]) / initial_steps)) < 1e-3
                    and values[-1] - values[0] < 1e-5):
                success = True
                message = "Симплекс сошёлся"
                break
            nit = iteration
            centroid = simplex[:-1].mean(axis=0)
            worst = simplex[-1].copy()
            reflected = np.clip(centroid + (centroid - worst), lower, upper)
            reflected_loss = evaluate(reflected)
            if reflected_loss < values[0]:
                expanded = np.clip(centroid + 2*(reflected - centroid), lower, upper)
                expanded_loss = evaluate(expanded)
                if expanded_loss < reflected_loss:
                    simplex[-1], values[-1] = expanded, expanded_loss
                else:
                    simplex[-1], values[-1] = reflected, reflected_loss
            elif reflected_loss < values[-2]:
                simplex[-1], values[-1] = reflected, reflected_loss
            else:
                outside = reflected_loss < values[-1]
                anchor = reflected if outside else worst
                contracted = np.clip(centroid + 0.5*(anchor - centroid), lower, upper)
                contracted_loss = evaluate(contracted)
                threshold = reflected_loss if outside else values[-1]
                if contracted_loss < threshold:
                    simplex[-1], values[-1] = contracted, contracted_loss
                else:
                    for i in range(1, len(simplex)):
                        simplex[i] = simplex[0] + 0.5*(simplex[i] - simplex[0])
                        values[i] = evaluate(simplex[i])
            index = int(np.argmin(values))
            if values[index] < best_loss:
                best, best_loss = simplex[index].copy(), float(values[index])
            history.append({"iteration": iteration, "loss": best_loss})

        z = best
        final_loss, coverage = registration_loss(
            data, z, criterion, mi_bins, overlap_threshold)
        sampling = {
            "pixel_step": data["pixel_step"],
            "sample_count": data["sample_count"],
        }
        report = {
            "method": "custom_nelder_mead",
            "success": success,
            "message": message,
            "nit": nit,
            "nfev": nfev,
            "initial_loss": float(start_loss),
        }
        return to_params(z), history, float(final_loss), float(coverage), sampling, report

    return (estimate_alignment,)


@app.cell
def _(Path, cv2, np, similarity_points):
    def get_gt_transforms(sample):
        gt = sample["gt"]
        if sample["kind"] == "real":
            matrices = []
            for entry in gt["models"]["similarity"]["panels"]:
                p = entry["parameters"]
                tx, ty, scale, theta = p["tx"], p["ty"], p["scale"], p["theta"]
                c, s = np.cos(theta), np.sin(theta)
                matrices.append(np.array([
                    [scale*c, -scale*s, tx],
                    [scale*s, scale*c, ty],
                    [0, 0, 1],
                ], dtype=np.float64))
            return matrices
        starts = [0] + list(sample["config"]["cut_lines_y"])
        to_original = []
        for i, entry in enumerate(gt["transforms"]):
            src = np.asarray(entry["scan_quad"], dtype=np.float32).copy()
            src[:, 1] -= starts[i]
            dst = np.asarray(entry["original_quad"], dtype=np.float32)
            to_original.append(cv2.getPerspectiveTransform(src, dst))
        inverse_reference = np.linalg.inv(to_original[1])
        return [inverse_reference @ matrix for matrix in to_original]

    def gt_corner_error(estimated, gt_matrix, mask):
        xs = np.flatnonzero(np.any(mask > 0, axis=0))
        ys = np.flatnonzero(np.any(mask > 0, axis=1))
        points = np.array([
            [xs[0], ys[0]], [xs[-1], ys[0]],
            [xs[-1], ys[-1]], [xs[0], ys[-1]],
        ], dtype=np.float64)
        predicted = similarity_points(estimated, points)
        homogeneous = np.column_stack([points, np.ones(4)]) @ gt_matrix.T
        expected = homogeneous[:, :2] / homogeneous[:, 2:3]
        return float(np.sqrt(np.mean(np.sum((predicted - expected) ** 2, axis=1))))

    def load_original_rgb(sample):
        if sample["kind"] != "synthetic":
            return None
        name = sample["gt"].get("original_image")
        if not name:
            return None
        path = Path(name.replace("\\", "/"))
        project_root = sample["scan_path"].parent.parent
        candidates = [project_root / "rgb_images" / path.name,
                      project_root / path, sample["scan_path"].parent / path, path]
        for candidate in candidates:
            if candidate.is_file():
                return cv2.imread(str(candidate), cv2.IMREAD_COLOR)
        return None

    def compare_to_original(color_bgr, valid_mask, original_bgr, sample):
        if original_bgr is None:
            return {"rgb_mae": None, "rgb_psnr_db": None}
        entry = sample["gt"]["transforms"][1]
        source = np.asarray(entry["scan_quad"], dtype=np.float32).copy()
        source[:, 1] -= sample["config"]["cut_lines_y"][0]
        target = np.asarray(entry["original_quad"], dtype=np.float32)
        transform = cv2.getPerspectiveTransform(source, target)
        height, width = color_bgr.shape[:2]
        expected = cv2.warpPerspective(
            original_bgr, transform, (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        valid = valid_mask > 0
        if not np.any(valid):
            return {"rgb_mae": None, "rgb_psnr_db": None}
        difference = color_bgr[valid].astype(np.float32) - expected[valid].astype(np.float32)
        mae = float(np.mean(np.abs(difference)))
        mse = float(np.mean(difference ** 2))
        psnr = float(10 * np.log10(255**2 / mse)) if mse > 0 else None
        return {"rgb_mae": mae, "rgb_psnr_db": psnr}

    return (
        compare_to_original,
        get_gt_transforms,
        gt_corner_error,
        load_original_rgb,
    )


@app.cell
def _(cv2, np, warp_panel):
    def restore_color(panels, masks, params):
        height, width = panels[1].shape
        aligned = []
        overlap = masks[1] > 0
        for i, panel in enumerate(panels):
            if i == 1:
                aligned.append(panel)
            else:
                aligned.append(warp_panel(panel, params[i], (height, width)))
                warped_mask = warp_panel(
                    masks[i], params[i], (height, width), cv2.INTER_NEAREST)
                overlap &= warped_mask > 0
        color_bgr = np.dstack(aligned)
        color_bgr[~overlap] = 0
        return color_bgr, (overlap.astype(np.uint8) * 255)

    return (restore_color,)


@app.cell
def _(
    collect_samples,
    max_samples,
    real_dir,
    real_scans_dir,
    source_mode,
    synthetic_dir,
):
    samples, warnings = collect_samples(
        source_mode, synthetic_dir, real_dir, real_scans_dir, max_samples)
    print(f"Найдено сканов: {len(samples)}")
    for warning in warnings:
        print("Предупреждение:", warning)
    if not samples:
        print("Проверьте generated_dataset/, alignment_results/ и пути к исходным сканам")
    return (samples,)


@app.cell
def _(
    compare_to_original,
    cv2,
    estimate_alignment,
    get_gt_transforms,
    gt_corner_error,
    json,
    load_original_rgb,
    load_panels,
    max_angle_degrees,
    max_function_evaluations,
    max_iterations,
    max_registration_pixels,
    max_scale_change_percent,
    max_shift_percent,
    mi_bins,
    np,
    output_dir,
    overlap_threshold,
    pd,
    pixel_step,
    real_trim_percent,
    restore_color,
    samples,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    def portable_path(path):
        try:
            return path.resolve().relative_to(output_dir.parent).as_posix()
        except ValueError:
            return str(path)

    metric_rows = []
    results = {}
    failed = []
    for sample in samples:
        try:
            scan, panels, masks, bounds = load_panels(sample, real_trim_percent)
            gt = get_gt_transforms(sample)
            original = load_original_rgb(sample)
            sample_results = {}
            for criterion in ("l1", "mi"):
                params = [[0.0, 0.0, 1.0, 0.0] for _ in range(3)]
                history = {}
                errors = {}
                sampling_info = {}
                optimization_info = {}
                for index in (0, 2):
                    estimated, history_steps, loss, coverage, sampling, report = estimate_alignment(
                        panels[1], panels[index], masks[1], masks[index], criterion,
                        pixel_step, max_registration_pixels,
                        max_iterations, max_function_evaluations, max_shift_percent,
                        max_scale_change_percent, max_angle_degrees, mi_bins,
                        overlap_threshold)
                    channel = ["B", "G", "R"][index]
                    params[index] = estimated.tolist()
                    history[channel] = history_steps
                    sampling_info[channel] = sampling
                    optimization_info[channel] = report
                    errors[channel] = {
                        "corner_rmse_px": gt_corner_error(estimated, gt[index], masks[index]),
                        "final_loss": loss, "coverage": coverage,
                        "iterations": report["nit"],
                    }
                color, valid_mask = restore_color(panels, masks, params)
                rgb_metrics = compare_to_original(color, valid_mask, original, sample)
                stem = f"{sample['kind']}_{sample['name']}_{criterion}"
                image_path = output_dir / f"{stem}.png"
                mask_path = output_dir / f"{stem}_mask.png"
                if not cv2.imwrite(str(image_path), color):
                    raise OSError(f"Не удалось сохранить {image_path}")
                if not cv2.imwrite(str(mask_path), valid_mask):
                    raise OSError(f"Не удалось сохранить {mask_path}")
                sample_results[criterion] = {
                    "criterion": criterion,
                    "optimizer": "custom_nelder_mead",
                    "model": "Сдвиг + масштаб + поворот",
                    "transform_direction": "source_panel_to_middle_panel",
                    "coordinate_system": "local_panel_xy_pixels",
                    "theta_unit": "radians", "reference_index": 1,
                    "bounds": bounds,
                    "scan_size": {"width": int(scan.shape[1]), "height": int(scan.shape[0])},
                    "input_scan": portable_path(sample["scan_path"]),
                    "input_config": portable_path(sample["config_path"]),
                    "input_gt": portable_path(sample["gt_path"]),
                    "estimated_parameters": {
                        channel: dict(zip(["tx", "ty", "scale", "theta"], values))
                        for channel, values in zip("BGR", params)
                    },
                    "optimization_history": history,
                    "optimization_sampling": sampling_info,
                    "optimizer_report": optimization_info,
                    "comparison_with_gt": errors,
                    "comparison_with_original_rgb": rgb_metrics,
                    "output_color": portable_path(image_path),
                    "output_valid_mask": portable_path(mask_path),
                }
                metric_rows.append({
                    "Тип": sample["kind"], "Скан": sample["name"],
                    "Критерий": criterion.upper(),
                    "Ошибка B, px": errors["B"]["corner_rmse_px"],
                    "Ошибка R, px": errors["R"]["corner_rmse_px"],
                    "Средняя ошибка, px": (
                        errors["B"]["corner_rmse_px"] + errors["R"]["corner_rmse_px"]) / 2,
                    "MAE RGB": rgb_metrics["rgb_mae"],
                    "PSNR RGB, dB": rgb_metrics["rgb_psnr_db"],
                    "Шаг выборки, px": sampling_info["B"]["pixel_step"],
                    "Точек для L1/MI": sampling_info["B"]["sample_count"],
                    "Результат": portable_path(image_path),
                })
                key = (sample["kind"], sample["name"])
                if len(results) < 2 or key in results:
                    if key not in results:
                        results[key] = {"scan": scan, "original": original}
                    results[key][criterion] = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            with (output_dir / f"{sample['kind']}_{sample['name']}_estimated.json").open(
                    "w", encoding="utf-8") as file:
                json.dump(sample_results, file, ensure_ascii=False, indent=2)
            print(f"Готово: {sample['kind']}/{sample['name']}")
        except (OSError, ValueError, KeyError, TypeError, IndexError,
                np.linalg.LinAlgError) as error:
            failed.append((sample["name"], str(error)))
            print(f"Ошибка: {sample['name']}: {error}")
    metrics = pd.DataFrame(metric_rows)
    if not metrics.empty:
        metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    print(f"Обработано: {len(samples) - len(failed)} из {len(samples)}")
    print(f"Результаты: {output_dir.resolve()}")
    return metrics, results


@app.cell
def _(metrics):
    metrics
    return


@app.cell
def _(cv2, plt, results):
    for (kind, name), example in results.items():
        columns = 4 if example["original"] is not None else 3
        fig, axes = plt.subplots(1, columns, figsize=(5 * columns, 8))
        axes[0].imshow(example["scan"], cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(f"{kind}/{name}: скан")
        axes[1].imshow(example["l1"])
        axes[1].set_title("Яркостный критерий L1")
        axes[2].imshow(example["mi"])
        axes[2].set_title("Взаимная информация MI")
        if columns == 4:
            axes[3].imshow(cv2.cvtColor(example["original"], cv2.COLOR_BGR2RGB))
            axes[3].set_title("Исходный RGB")
        for axis in axes:
            axis.axis("off")
        fig.tight_layout()
        plt.show()
    return


if __name__ == "__main__":
    app.run()
