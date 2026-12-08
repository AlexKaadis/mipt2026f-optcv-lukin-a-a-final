import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    return Path, cv2, np, plt


@app.cell
def _(Path):
    rgb_path = Path("rgb_images/image1.jpg")
    output_dir = Path(".")
    required_points = 20

    # Параметры детектора Ши — Томаси.
    max_candidates = 1500  # На каждом канале отдельно
    quality_level = 0.005  # Доля максимального отклика детектора
    detector_min_distance = 4  # Минимальное расстояние между углами одного канала, px
    block_size = 3

    tolerance = 4.0  # Радиус согласования углов между каналами, px
    border_margin = 20  # Отступ от края каждого кадра, px
    min_spacing = 0.0  # Дополнительное жёсткое ограничение расстояния между группами, px

    annotation_mode = "exact"
    return (
        annotation_mode,
        block_size,
        border_margin,
        detector_min_distance,
        max_candidates,
        min_spacing,
        output_dir,
        quality_level,
        required_points,
        rgb_path,
        tolerance,
    )


@app.cell
def _(border_margin, cv2, np, rgb_path):
    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Не удалось прочитать RGB: {rgb_path}")
    height, width = image.shape[:2]
    if border_margin < 0 or min(height, width) <= 2 * border_margin + 2:
        raise ValueError("Слишком большой border_margin для этого изображения")

    panels = list(cv2.split(image))
    channel_names = ["B", "G", "R"]
    bounds = (height, 2 * height)
    scan = np.vstack(panels)
    detector_mask = np.zeros((height, width), dtype=np.uint8)
    detector_mask[border_margin:height-border_margin, border_margin:width-border_margin] = 255
    return (
        bounds,
        channel_names,
        detector_mask,
        height,
        image,
        panels,
        scan,
        width,
    )


@app.cell
def _(cv2, np):
    def detect_corners(panel, mask, max_candidates, quality_level,
                       detector_min_distance, block_size):
        corners = cv2.goodFeaturesToTrack(
            panel, maxCorners=max_candidates, qualityLevel=quality_level,
            minDistance=detector_min_distance, mask=mask, blockSize=block_size,
            useHarrisDetector=False,
        )
        if corners is None:
            return np.empty((0, 2), dtype=np.float64), np.empty(0)
        points = corners.reshape(-1, 2).astype(np.float64)
        response = cv2.cornerMinEigenVal(panel, blockSize=block_size)
        xy = np.rint(points).astype(int)
        scores = response[xy[:, 1], xy[:, 0]].astype(np.float64)
        scores = np.maximum(scores, 0)
        scores /= max(float(scores.max()), 1e-12)
        return points, scores

    def nearest_points(source, target):
        indices = np.empty(len(source), dtype=int)
        distances = np.empty(len(source), dtype=float)
        for i, point in enumerate(source):
            squared = np.sum((target - point) ** 2, axis=1)
            indices[i] = np.argmin(squared)
            distances[i] = np.sqrt(squared[indices[i]])
        return indices, distances

    def match_triplets(corners, scores, tolerance):
        blue, green, red = corners
        if min(map(len, corners)) == 0:
            return np.empty((0, 3, 2)), np.empty(0), np.empty(0)
        gb, db = nearest_points(green, blue)
        gr, dr = nearest_points(green, red)
        bg, _ = nearest_points(blue, green)
        rg, _ = nearest_points(red, green)
        groups, strengths, deviations = [], [], []
        for i, point in enumerate(green):
            j, k = gb[i], gr[i]
            if bg[j] != i or rg[k] != i:
                continue
            deviation = max(db[i], dr[i], np.linalg.norm(blue[j] - red[k]))
            if deviation > tolerance:
                continue
            groups.append([blue[j], point, red[k]])
            strengths.append(min(scores[0][j], scores[1][i], scores[2][k]))
            deviations.append(deviation)
        return (np.asarray(groups, dtype=float).reshape(-1, 3, 2),
                np.asarray(strengths), np.asarray(deviations))

    return detect_corners, match_triplets


@app.cell
def _(
    block_size,
    channel_names,
    detect_corners,
    detector_mask,
    detector_min_distance,
    match_triplets,
    max_candidates,
    panels,
    quality_level,
    tolerance,
):
    if tolerance < 0 or max_candidates < 1 or detector_min_distance < 0:
        raise ValueError("Некорректные параметры детектора или tolerance")
    detections = [detect_corners(panel, detector_mask, max_candidates, quality_level,
                                 detector_min_distance, block_size) for panel in panels]
    corners = [entry[0] for entry in detections]
    scores = [entry[1] for entry in detections]
    triplets, strengths, deviations = match_triplets(corners, scores, tolerance)
    for _channel, _points in zip(channel_names, corners):
        print(f"{_channel}: найдено углов {len(_points)}")
    print(f"После межканального согласования: {len(triplets)} троек")
    return corners, deviations, strengths, triplets


@app.cell
def _(np):
    def spatial_thinning(triplets, strengths, deviations, required_points,
                         width, height, min_spacing):
        if required_points < 1 or min_spacing < 0:
            raise ValueError("required_points должен быть >= 1, min_spacing >= 0")
        if len(triplets) == 0:
            return np.empty(0, dtype=int)

        points = triplets[:, 1, :]
        normalized = points / np.array([max(width - 1, 1), max(height - 1, 1)])
        selected = [int(np.lexsort((deviations, -strengths))[0])]
        nearest = np.full(len(points), np.inf)
        nearest_px = np.full(len(points), np.inf)
        while len(selected) < min(required_points, len(points)):
            last = selected[-1]
            nearest = np.minimum(nearest, np.linalg.norm(normalized - normalized[last], axis=1))
            distance_px = np.linalg.norm(triplets - triplets[last], axis=2).min(axis=1)
            nearest_px = np.minimum(nearest_px, distance_px)
            allowed = nearest_px >= min_spacing
            allowed[selected] = False
            indices = np.flatnonzero(allowed)
            if len(indices) == 0:
                break
            order = np.lexsort((deviations[indices], -strengths[indices], -nearest[indices]))
            selected.append(int(indices[order[0]]))
        return np.asarray(selected, dtype=int)

    return (spatial_thinning,)


@app.cell
def _(
    annotation_mode,
    deviations,
    height,
    min_spacing,
    np,
    required_points,
    spatial_thinning,
    strengths,
    triplets,
    width,
):
    selected_indices = spatial_thinning(triplets, strengths, deviations, required_points,
                                        width, height, min_spacing)
    selected_triplets = triplets[selected_indices].copy()
    if annotation_mode == "exact":
        points_local = np.repeat(selected_triplets[:, 1:2, :], 3, axis=1)
    elif annotation_mode == "detected":
        points_local = selected_triplets.copy()
    else:
        raise ValueError("annotation_mode должен быть exact или detected")
    print(f"Выбрано троек: {len(points_local)} из {required_points}")
    if len(points_local) < required_points:
        print("Недостаточно точек: уменьшите quality_level, border_margin или min_spacing, "
              "увеличьте tolerance или max_candidates. CSV не будет сохранён.")
    if len(points_local) < 4:
        print("Внимание: для надёжной оценки всех моделей рекомендуется не менее 4 разнесённых точек.")
    if len(points_local) > 1:
        _xy = points_local[:, 1, :]
        _dist = np.linalg.norm(_xy[:, None, :] - _xy[None, :, :], axis=2)
        np.fill_diagonal(_dist, np.inf)
        print(f"Минимальное расстояние между выбранными точками G: {_dist.min():.2f} px")
    if len(selected_indices):
        print(f"Максимальное расхождение детекций в выбранных тройках: "
              f"{deviations[selected_indices].max():.2f} px")
    return points_local, selected_triplets


@app.cell
def _(
    channel_names,
    corners,
    cv2,
    image,
    panels,
    plt,
    points_local,
    selected_triplets,
    triplets,
):
    _fig, _axes = plt.subplots(3, 3, figsize=(15, 11), squeeze=False)
    for _index, _panel in enumerate(panels):
        for _row, (_points, _title) in enumerate([
            (corners[_index], "Все углы"),
            (triplets[:, _index, :], "Согласованные углы"),
            (selected_triplets[:, _index, :], "После прореживания"),
        ]):
            _axis = _axes[_row, _index]
            _axis.imshow(_panel, cmap="gray", vmin=0, vmax=255)
            _axis.scatter(_points[:, 0], _points[:, 1], marker=".", c="red",
                          s=10 if _row < 2 else 35, linewidths=1.2)
            _axis.set_title(f"{channel_names[_index]}: {_title} ({len(_points)})")
            _axis.axis("off")
    _fig.tight_layout()
    plt.show()
    plt.close(_fig)

    _fig, _axis = plt.subplots(figsize=(11, 8))
    _axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    _axis.scatter(points_local[:, 1, 0], points_local[:, 1, 1], marker=".", c="red",
                  s=20, linewidths=2.5)
    for _number, (_x, _y) in enumerate(points_local[:, 1, :], start=1):
        _axis.annotate(str(_number), (_x, _y), xytext=(5, 4), textcoords="offset points",
                       color="white", fontsize=9, bbox=dict(facecolor="black", alpha=0.6, pad=1))
    _axis.set_title("Итоговые точки в координатах RGB (G — опорный канал)")
    _axis.axis("off")
    _fig.tight_layout()
    plt.show()
    plt.close(_fig)
    return


@app.cell
def _(channel_names, panels, plt, points_local, selected_triplets):
    # В каждой строке — одна тройка. Красный крест: детекция,
    # голубой плюс: точка, которая попадёт в CSV.
    # Разбиваем длинные таблицы на блоки по 5 троек.
    _radius = 20
    for _start in range(0, len(points_local), 5):
        _end = min(_start + 5, len(points_local))
        _fig, _axes = plt.subplots(_end - _start, 3, figsize=(9, 2.7 * (_end - _start)), squeeze=False)
        for _row, _i in enumerate(range(_start, _end)):
            for _index, _panel in enumerate(panels):
                _x, _y = selected_triplets[_i, _index]
                _cx, _cy = int(round(_x)), int(round(_y))
                _l, _r = max(0, _cx-_radius), min(_panel.shape[1], _cx+_radius+1)
                _t, _b = max(0, _cy-_radius), min(_panel.shape[0], _cy+_radius+1)
                _axis = _axes[_row, _index]
                _axis.imshow(_panel[_t:_b, _l:_r], cmap="gray", vmin=0, vmax=255,
                             interpolation="nearest", extent=(_l-.5, _r-.5, _b-.5, _t-.5))
                _axis.scatter(_x, _y, marker="x", c="red", s=55, linewidths=1.5)
                _px, _py = points_local[_i, _index]
                _axis.scatter(_px, _py, marker="+", c="cyan", s=55, linewidths=1.5)
                _axis.set_xlim(_cx-_radius-.5, _cx+_radius+.5)
                _axis.set_ylim(_cy+_radius+.5, _cy-_radius-.5)
                _axis.set_title(f"№{_i+1} — {channel_names[_index]}")
                _axis.axis("off")
        _fig.suptitle("Красный ×: детектор; голубой +: точка для CSV")
        _fig.tight_layout()
        plt.show()
        plt.close(_fig)
    return


@app.cell
def _(
    annotation_mode,
    bounds,
    cv2,
    np,
    output_dir,
    points_local,
    required_points,
    rgb_path,
    scan,
):
    points_scan = points_local.copy()
    points_scan[:, 1, 1] += bounds[0]
    points_scan[:, 2, 1] += bounds[1]
    if len(points_scan) == required_points:
        output_dir.mkdir(parents=True, exist_ok=True)
        name = f"{rgb_path.stem}_synthetic"
        scan_path = output_dir / f"{name}.png"
        points_path = output_dir / f"{name}_points.csv"
        if scan_path.resolve() == rgb_path.resolve():
            raise ValueError("Выходной скан совпадает с исходным RGB")
        if not cv2.imwrite(str(scan_path), scan):
            raise OSError(f"Не удалось сохранить {scan_path}")
        np.savetxt(points_path, points_scan.reshape(-1, 6), delimiter=",", fmt="%.10g")
        print(f"Скан: {scan_path.resolve()}")
        print(f"CSV: {points_path.resolve()}")
        print(f"Режим разметки: {annotation_mode}")
        print("Добавьте в scan_bounds второй ячейки alignment_new:")
        print(f'    "{name}": ({bounds[0]}, {bounds[1]}),')
    else:
        print("Экспорт пропущен: требуемое число троек не набрано. Старые файлы не изменены.")
    return


if __name__ == "__main__":
    app.run()
