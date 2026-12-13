import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import csv
    import cv2
    import json
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pathlib import Path

    return Path, csv, cv2, json, mo, np, pd, plt


@app.cell
def _(Path, csv, np):
    scans_dir = Path(__file__).resolve().parent.parent / "scans"
    scan_bounds = {
        "00458u": (3231, 6470),
        "00757v": (335, 678),
        "00029u": (3251, 6443),
        "image1_synthetic": (667, 1334)
    }
    datasets = {}
    for _points_path in sorted(scans_dir.glob("*_points.csv")):
        _name = _points_path.stem.removesuffix("_points")
        with _points_path.open("r", encoding="utf-8-sig", newline="") as _file:
            _rows = [row for row in csv.reader(_file) if row]
        # Каждая строка: x1,y1,x2,y2,x3,y3 (порядок B, G, R).
        if not _rows or any(len(row) != 6 for row in _rows):
            raise ValueError(f"Ожидаются 6 чисел в каждой строке: {_points_path}")
        _points = np.asarray(_rows, dtype=np.float64).reshape(-1, 3, 2)
        if _name not in scan_bounds:
            raise ValueError(f"Задайте границы разрезки для {_name} в scan_bounds")
        _bounds = scan_bounds[_name]
        if not np.all(np.isfinite(_points)) or not (0 < _bounds[0] < _bounds[1]):
            raise ValueError(f"Некорректные точки или границы: {_points_path}")
        _candidates = [
            path for path in scans_dir.glob(f"{_name}.*")
            if path.is_file() and path.suffix.lower() in (".tif", ".tiff", ".jpg", ".jpeg", ".png")
        ]
        if len(_candidates) > 1:
            raise ValueError(f"Найдено несколько сканов с именем {_name}: {_candidates}")
        _image_path = _candidates[0] if _candidates else scans_dir / _name
        datasets[_name] = {
            "path": _image_path,
            "bounds": _bounds,
            "points": _points,
        }
    if not datasets:
        print(f"Не найдены файлы *_points.csv в {scans_dir.resolve()}")
    reference_index = 1
    models = ["Сдвиг", "Сдвиг + масштаб + поворот", "Проективное"]
    return datasets, models, reference_index


@app.cell
def _(cv2, datasets, np, plt):
    for _name, _data in datasets.items():
        _scan = cv2.imread(str(_data["path"]), cv2.IMREAD_GRAYSCALE)
        if _scan is None:
            print(f"Не найден скан: {_data['path']}")
            continue
        _points = np.asarray(_data["points"], dtype=float)
        _fig, _axis = plt.subplots(figsize=(7, 18))
        _axis.imshow(_scan, cmap="gray", vmin=0, vmax=255)
        for _index in range(3):
            _xy = _points[:, _index, :]
            _axis.scatter(_xy[:, 0], _xy[:, 1], marker=".", c="red", s=10, linewidths=2.5)
            for _number, (_x, _y) in enumerate(_xy, start=1):
                _axis.annotate(str(_number), (_x, _y), xytext=(5, 4),
                               textcoords="offset points", color="red", fontsize=8)
        for _bound in _data["bounds"]:
            _axis.axhline(_bound - 0.5, color="yellow", linewidth=0.8, linestyle="--")
        _axis.set_title(f"{_name}: исходные точки из CSV")
        _axis.axis("off")
        _fig.tight_layout()
        plt.show()
    return


@app.cell
def _(cv2, datasets, np, plt):
    prepared_scans = {}
    for _name, _data in datasets.items():
        _image = cv2.imread(str(_data["path"]), cv2.IMREAD_COLOR)
        if _image is None:
            print(f"Не найден скан: {_data['path']}")
            continue
        _height, _width = _image.shape[:2]
        _bound_1, _bound_2 = _data["bounds"]
        if not (0 < _bound_1 < _bound_2 < _height):
            raise ValueError(f"Некорректные границы кадров: {_name}: {_data['bounds']}")
        _y_ranges = [(0, _bound_1), (_bound_1, _bound_2), (_bound_2, _height)]
        _panels = [_image[_start:_end, :, :] for _start, _end in _y_ranges]

        _points_local = np.asarray(_data["points"], dtype=np.float64).copy()
        for _index, (_start, _end) in enumerate(_y_ranges):
            _points_local[:, _index, 1] -= _start
        prepared_scans[_name] = {
            "shape": (_height, _width), "y_ranges": _y_ranges,
            "panels": _panels, "points_local": _points_local,
        }
        _gray_panels = [cv2.cvtColor(_panel, cv2.COLOR_BGR2GRAY) for _panel in _panels]
        _styles = [("deepskyblue", "o", 85), ("lime", "+", 65), ("red", "x", 48)]
        _channels = ["B", "G (эталон)", "R"]
        _common_height = min(_panel.shape[0] for _panel in _gray_panels)
        _color_image = np.dstack([_panel[:_common_height] for _panel in _gray_panels])
        _fig, _axis = plt.subplots(figsize=(11, 9))
        _axis.imshow(cv2.cvtColor(_color_image, cv2.COLOR_BGR2RGB))
        for _index, (_color, _marker, _size) in enumerate(_styles):
            _xy = _points_local[:, _index, :]
            _axis.scatter(_xy[:, 0], _xy[:, 1], marker=_marker, s=_size,
                          facecolors="none" if _index == 0 else _color,
                          edgecolors=_color if _index == 0 else None,
                          linewidths=1.5, label=_channels[_index])
        for _number, (_x, _y) in enumerate(_points_local[:, 1, :], start=1):
            _axis.annotate(str(_number), (_x, _y), xytext=(6, 5),
                           textcoords="offset points", color="white", fontsize=9,
                           bbox=dict(facecolor="black", alpha=0.6, pad=1))
        _axis.set_title(f"{_name}: B + G + R без совмещения")
        _axis.legend(loc="lower right")
        _axis.axis("off")
        _fig.tight_layout()
        plt.show()
        plt.close(_fig)

        _radius = 20
        _n = len(_points_local)
        _fig, _axes = plt.subplots(_n, 3, figsize=(9, 2.55 * _n), squeeze=False)
        for _row in range(_n):
            for _index, _panel in enumerate(_gray_panels):
                _x, _y = _points_local[_row, _index]
                _cx, _cy = int(round(_x)), int(round(_y))
                _left, _right = max(0, _cx - _radius), min(_panel.shape[1], _cx + _radius + 1)
                _top, _bottom = max(0, _cy - _radius), min(_panel.shape[0], _cy + _radius + 1)
                _axis = _axes[_row, _index]
                _axis.set_title(f"№{_row + 1} — {_channels[_index]}: ({_x:g}, {_y:g})", fontsize=9)
                if _left < _right and _top < _bottom:
                    _axis.imshow(_panel[_top:_bottom, _left:_right], cmap="gray", vmin=0, vmax=255,
                                 interpolation="nearest",
                                 extent=(_left - 0.5, _right - 0.5, _bottom - 0.5, _top - 0.5))
                    _axis.scatter(_x, _y, marker="+", c="red", s=80, linewidths=1.4)
                else:
                    _axis.text(0.5, 0.5, "Вне кадра", transform=_axis.transAxes, ha="center")
                _axis.set_xlim(_cx - _radius - 0.5, _cx + _radius + 0.5)
                _axis.set_ylim(_cy + _radius + 0.5, _cy - _radius - 0.5)
                _axis.set_aspect("equal")
                _axis.axis("off")
        _fig.suptitle(f"{_name}: исходные окрестности всех точек (±20 px)", y=0.998)
        _fig.tight_layout(rect=(0, 0, 1, 0.99))
        plt.show()
        plt.close(_fig)
    return (prepared_scans,)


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

    def fit_transform(source_points, target_points, model, panel_shape):
        shift = np.mean(target_points - source_points, axis=0)
        height, width = panel_shape[:2]
        size = float(max(width, height, 1))
        initial = [*shift]
        units = [1.0, 1.0]
        if model != "Сдвиг":
            initial += [1.0, 0.0]
            units += [1 / size, 1 / size]
        if model == "Проективное":
            initial += [0.0, 0.0]
            units += [1 / size**2, 1 / size**2]
        initial, units = np.array(initial), np.array(units)
        z = np.zeros(len(initial))
        corners = np.array([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]])

        def valid(params):
            if not np.all(np.isfinite(params)):
                return False
            if model != "Сдвиг" and params[2] <= 1e-6:
                return False
            if model == "Проективное":
                return np.all(1 + corners @ params[4:6] > 1e-6)
            return True

        def loss(z):
            params = initial + z * units
            if not valid(params):
                return np.inf
            difference = transform_points(params, source_points, model) - target_points
            return float(np.mean(np.sum(difference ** 2, axis=1)))
        learning_rate = 1.0
        max_iterations = 2000
        h = 1e-3  # Шаг центральных конечных разностей.
        tolerance = 1e-8
        current_loss = loss(z)
        for iteration in range(max_iterations):
            gradient = np.zeros_like(z)
            for i in range(z.size):
                delta = np.zeros_like(z)
                delta[i] = h
                gradient[i] = (loss(z + delta) - loss(z - delta)) / (2 * h)
            if not np.all(np.isfinite(gradient)):
                break
            if np.max(np.abs(gradient)) < tolerance:
                break
            step = learning_rate
            while step >= 1e-6:
                candidate = z - step * gradient
                new_loss = loss(candidate)
                if new_loss < current_loss:
                    z = candidate
                    current_loss = new_loss
                    break
                step *= 0.5
            else:
                break

        params = initial + z * units
        predicted = transform_points(params, source_points, model)
        errors = np.linalg.norm(predicted - target_points, axis=1)
        return params, errors

    def get_matrix(params, model):
        if model == "Сдвиг":
            tx, ty = params
            return np.array(
                [[1.0, 0.0, tx],
                 [0.0, 1.0, ty]],
                dtype=np.float64,
            )
        if model == "Сдвиг + масштаб + поворот":
            tx, ty, scale, theta = params
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            return np.array(
                [
                    [scale * cos_theta, -scale * sin_theta, tx],
                    [scale * sin_theta, scale * cos_theta, ty],
                ],
                dtype=np.float64,
            )
        tx, ty, scale, theta, g, h = params
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        return np.array(
            [
                [scale * cos_theta, -scale * sin_theta, tx],
                [scale * sin_theta, scale * cos_theta, ty],
                [g, h, 1.0],
            ],
            dtype=np.float64,
        )

    return fit_transform, get_matrix, transform_points


@app.cell
def _(
    Path,
    cv2,
    datasets,
    fit_transform,
    get_matrix,
    json,
    models,
    np,
    pd,
    prepared_scans,
    reference_index,
    transform_points,
):
    results = {}
    transformed_points = {}
    metric_rows = []
    parameter_rows = []
    processed_names = []
    output_dir = Path(__file__).resolve().parent.parent / "alignment_results"
    output_dir.mkdir(exist_ok=True)
    model_names = {
        "Сдвиг": ("translation", ["tx", "ty"]),
        "Сдвиг + масштаб + поворот": ("similarity", ["tx", "ty", "scale", "theta"]),
        "Проективное": ("projective", ["tx", "ty", "scale", "theta", "g", "h"]),
    }
    panel_names = ["top", "middle", "bottom"]
    channel_names = ["B", "G", "R"]
    for image_name, data in datasets.items():
        image_path = data["path"]
        if image_name not in prepared_scans:
            continue
        height, width = prepared_scans[image_name]["shape"]
        bound_1, bound_2 = data["bounds"]
        y_ranges = prepared_scans[image_name]["y_ranges"]
        panels = prepared_scans[image_name]["panels"]
        points_local = prepared_scans[image_name]["points_local"]
        reference_panel = panels[reference_index]
        target_points = points_local[:, reference_index, :]
        gt_data = {
            "image": image_name,
            "models": {},
        }
        results[image_name] = {}
        transformed_points[image_name] = {}
        for model in models:
            model_key, parameter_names = model_names[model]
            model_gt = {
                "name": model,
                "panels": [None, None, None],
            }
            identity = {"tx": 0.0, "ty": 0.0}
            if model != "Сдвиг":
                identity.update({"scale": 1.0, "theta": 0.0})
            if model == "Проективное":
                identity.update({"g": 0.0, "h": 0.0})
            model_gt["panels"][reference_index] = {
                "index": reference_index,
                "name": panel_names[reference_index],
                "channel": channel_names[reference_index],
                "is_reference": True,
                "estimated": False,
                "parameters": identity,
            }
            aligned_points = points_local.copy()
            aligned_panels = [None, None, None]
            aligned_panels[reference_index] = reference_panel
            for panel_index in range(3):
                if panel_index == reference_index:
                    continue
                source_points = points_local[:, panel_index, :]
                params, errors = fit_transform(
                    source_points,
                    target_points,
                    model,
                    panels[panel_index].shape,
                )
                aligned_points[:, panel_index, :] = transform_points(params, source_points, model)
                model_gt["panels"][panel_index] = {
                    "index": panel_index,
                    "name": panel_names[panel_index],
                    "channel": channel_names[panel_index],
                    "is_reference": False,
                    "estimated": True,
                    "parameters": {
                        key: float(value)
                        for key, value in zip(parameter_names, params)
                    },
                    "fit_rmse_px": float(np.sqrt(np.mean(errors ** 2))),
                }
                matrix = get_matrix(params, model)
                output_size = (width, reference_panel.shape[0])
                if model == "Проективное":
                    warped = cv2.warpPerspective(
                        panels[panel_index],
                        matrix,
                        output_size,
                    )
                else:
                    warped = cv2.warpAffine(
                        panels[panel_index],
                        matrix,
                        output_size,
                    )
                aligned_panels[panel_index] = warped
                metric_rows.append(
                    {
                        "Изображение": image_name,
                        "Метод": model,
                        "Экспозиция": ["Верхняя", "Средняя", "Нижняя"][panel_index],
                        "Средняя ошибка, px": errors.mean(),
                        "RMSE, px": np.sqrt(np.mean(errors ** 2)),
                        "Максимальная ошибка, px": errors.max(),
                    }
                )
                if model == "Сдвиг":
                    parameter_text = (
                        f"tx={params[0]:.4f}, ty={params[1]:.4f}"
                    )
                elif model == "Сдвиг + масштаб + поворот":
                    parameter_text = (
                        f"tx={params[0]:.4f}, ty={params[1]:.4f}, "
                        f"s={params[2]:.8f}, theta={params[3]:.8f} рад"
                    )
                else:
                    parameter_text = (
                        f"tx={params[0]:.4f}, ty={params[1]:.4f}, "
                        f"s={params[2]:.8f}, theta={params[3]:.8f} рад, "
                        f"g={params[4]:.10g}, h={params[5]:.10g}"
                    )
                parameter_rows.append(
                    {
                        "Изображение": image_name,
                        "Метод": model,
                        "Экспозиция": ["Верхняя", "Средняя", "Нижняя"][panel_index],
                        "Найденные параметры": parameter_text,
                    }
                )
            gray_panels = [
                cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
                for panel in aligned_panels
            ]
            color_image = np.zeros(
                (*gray_panels[reference_index].shape, 3),
                dtype=np.uint8,
            )
            color_image[:, :, 0] = gray_panels[0]
            color_image[:, :, 1] = gray_panels[1]
            color_image[:, :, 2] = gray_panels[2]
            results[image_name][model] = color_image
            transformed_points[image_name][model] = aligned_points
            cv2.imwrite(
                str(output_dir / f"{image_name}_{model_key}.png"),
                color_image,
            )
            gt_data["models"][model_key] = model_gt
        config_data = {
            "image": image_name,
            "image_path": image_path.relative_to(output_dir.parent).as_posix(),
            "scan_size": {"width": int(width), "height": int(height)},
            "bounds": [int(bound_1), int(bound_2)],
            "panels": [
                {
                    "index": index,
                    "name": panel_names[index],
                    "channel": channel_names[index],
                    "y_start": int(y_start),
                    "y_end": int(y_end),
                    "width": int(width),
                    "height": int(y_end - y_start),
                }
                for index, (y_start, y_end) in enumerate(y_ranges)
            ],
            "reference_index": int(reference_index),
            "output_size": {
                "width": int(width),
                "height": int(reference_panel.shape[0]),
            },
            "coordinate_system": "local_panel_xy_pixels",
            "transform_direction": "source_panel_to_reference_panel",
            "theta_unit": "radians",
            "bounds_convention": "y_start_inclusive_y_end_exclusive",
            "parameterization": {
                "translation": "x'=x+tx; y'=y+ty",
                "similarity": "x'=scale*(cos(theta)*x-sin(theta)*y)+tx; y'=scale*(sin(theta)*x+cos(theta)*y)+ty",
                "projective": "d=g*x+h*y+1; x'=(scale*(cos(theta)*x-sin(theta)*y)+tx)/d; y'=(scale*(sin(theta)*x+cos(theta)*y)+ty)/d",
            },
        }
        with open(output_dir / f"{image_name}_gt.json", "w", encoding="utf-8") as _file:
            json.dump(gt_data, _file, indent=2, ensure_ascii=False, allow_nan=False)
        with open(output_dir / f"{image_name}_config.json", "w", encoding="utf-8") as _file:
            json.dump(config_data, _file, indent=2, ensure_ascii=False, allow_nan=False)
        processed_names.append(image_name)
    metrics = pd.DataFrame(metric_rows)
    parameters = pd.DataFrame(parameter_rows)
    print(f"Обработано изображений: {len(processed_names)} из {len(datasets)}")
    print(f"Результаты сохранены в папку: {output_dir.resolve()}")
    return metrics, parameters, processed_names, results, transformed_points


@app.cell
def _(metrics, mo):
    mo.md("## Ошибки совмещения")
    metrics
    return


@app.cell
def _(parameters):
    parameters
    return


@app.cell
def _(cv2, models, plt, processed_names, results):
    for _image_name in processed_names:
        fig, axes = plt.subplots(1, len(models), figsize=(18, 6))

        for axis, _model in zip(axes, models):
            axis.imshow(cv2.cvtColor(results[_image_name][_model], cv2.COLOR_BGR2RGB))
            axis.set_title(_model)
            axis.axis("off")

        fig.suptitle(f"{_image_name}: сравнение трёх методов")
        fig.tight_layout()
        plt.show()
    return


@app.cell
def _(cv2, models, np, plt, processed_names, results, transformed_points):
    for _name in processed_names:
        _height, _width = results[_name][models[0]].shape[:2]
        _reference_points = transformed_points[_name][models[0]][:, 1, :]
        _normalized = _reference_points / np.array([max(_width - 1, 1), max(_height - 1, 1)])
        _selected = [0]
        while len(_selected) < min(4, len(_reference_points)):
            _distances = np.linalg.norm(_normalized[:, None, :] - _normalized[_selected][None, :, :], axis=2)
            _nearest = _distances.min(axis=1)
            _nearest[_selected] = -1
            _selected.append(int(np.argmax(_nearest)))

        _fig, _axes = plt.subplots(1 + len(_selected), len(models), figsize=(15, 5 + 2.8 * len(_selected)), squeeze=False)
        _styles = [("deepskyblue", "o", 85), ("lime", "+", 65), ("red", "x", 48)]
        _radii = []
        for _point_index in _selected:
            _center = _reference_points[_point_index]
            _max_offset = max(float(np.max(np.abs(transformed_points[_name][_model][_point_index] - _center))) for _model in models)
            _radii.append(max(12, int(np.ceil(_max_offset)) + 5))

        for _column, _model in enumerate(models):
            _rgb = cv2.cvtColor(results[_name][_model], cv2.COLOR_BGR2RGB)
            _points = transformed_points[_name][_model]
            _axis = _axes[0, _column]
            _axis.imshow(_rgb)
            for _index, (_color, _marker, _size) in enumerate(_styles):
                _xy = _points[:, _index, :]
                _axis.scatter(_xy[:, 0], _xy[:, 1], marker=_marker, s=_size,
                              facecolors="none" if _index == 0 else _color,
                              edgecolors=_color if _index == 0 else None,
                              linewidths=1.4, label=["B", "G (эталон)", "R"][_index])
            for _number, (_x, _y) in enumerate(_points[:, 1, :], start=1):
                _axis.annotate(str(_number), (_x, _y), xytext=(6, 5),
                               textcoords="offset points", color="white", fontsize=8,
                               bbox=dict(facecolor="black", alpha=0.5, pad=1))
            _axis.set_title(_model)
            _axis.legend(loc="lower right", fontsize=8)
            _axis.axis("off")

            for _row, (_point_index, _radius) in enumerate(zip(_selected, _radii), start=1):
                _axis = _axes[_row, _column]
                _x, _y = _reference_points[_point_index]
                _left, _right = max(0, int(np.floor(_x - _radius))), min(_width, int(np.ceil(_x + _radius)) + 1)
                _top, _bottom = max(0, int(np.floor(_y - _radius))), min(_height, int(np.ceil(_y + _radius)) + 1)
                if _left < _right and _top < _bottom:
                    _axis.imshow(_rgb[_top:_bottom, _left:_right], interpolation="nearest", extent=(_left - 0.5, _right - 0.5, _bottom - 0.5, _top - 0.5))
                for _index, (_color, _marker, _size) in enumerate(_styles):
                    _px, _py = _points[_point_index, _index]
                    _axis.scatter(_px, _py, marker=_marker, s=_size, facecolors="none" if _index == 0 else _color, edgecolors=_color if _index == 0 else None, linewidths=1.4)
                _axis.set_xlim(_x - _radius, _x + _radius)
                _axis.set_ylim(_y + _radius, _y - _radius)
                _axis.set_aspect("equal")
                _axis.set_title(f"Точка №{_point_index + 1}")
                _axis.axis("off")
        _fig.suptitle(f"{_name}: точки после применения GT")
        _fig.tight_layout()
        plt.show()
        plt.close(_fig)
    return


@app.cell
def _(Path, metrics, parameters):
    _export_dir = Path(__file__).resolve().parent.parent / "alignment_results"
    _export_dir.mkdir(exist_ok=True)
    metrics.to_csv(_export_dir / "metrics.csv", index=False)
    parameters.to_csv(_export_dir / "parameters.csv", index=False)
    return


if __name__ == "__main__":
    app.run()
