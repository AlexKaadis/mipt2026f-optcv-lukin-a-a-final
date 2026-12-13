import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import cv2
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    return Path, cv2, json, np, plt


@app.cell
def _(Path, json):
    project_root = Path(__file__).resolve().parent.parent
    gt_dir = project_root / "alignment_results"
    scans_dir = project_root / "scans"
    models = ["Сдвиг", "Сдвиг + масштаб + поворот", "Проективное"]
    datasets = {}
    for _gt_path in sorted(gt_dir.glob("*_gt.json")):
        _name = _gt_path.name.removesuffix("_gt.json")
        _config_path = gt_dir / f"{_name}_config.json"
        try:
            with _gt_path.open("r", encoding="utf-8") as _file:
                _gt = json.load(_file)
            with _config_path.open("r", encoding="utf-8") as _file:
                _config = json.load(_file)
            if "models" not in _gt:
                print(f"Пропущен {_name}: ожидаются параметры GT из alignment_new")
                continue
            if _gt["image"] != _config["image"]:
                raise ValueError("GT и config относятся к разным сканам")
            if _config["coordinate_system"] != "local_panel_xy_pixels":
                raise ValueError("Неизвестная система координат")
            if _config["transform_direction"] != "source_panel_to_reference_panel":
                raise ValueError("Неизвестное направление преобразования")
            if _config["theta_unit"] != "radians":
                raise ValueError("Угол должен задаваться в радианах")
            _path = Path(_config["image_path"].replace("\\", "/"))
            _candidates = [
                scans_dir / _path.name,
                project_root / _path,
                _config_path.parent / _path,
                _path,
            ]
            _image_path = next((_p for _p in _candidates if _p.is_file()), None)
            if _image_path is None:
                raise FileNotFoundError(f"Не найден скан: {_path}")
            datasets[_name] = {
                "path": _image_path,
                "bounds": _config["bounds"],
                "gt": _gt,
                "config": _config,
            }
        except (OSError, ValueError, KeyError) as _error:
            print(f"Ошибка {_name}: {_error}")
    return datasets, models


@app.cell
def _(np):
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

    return (get_matrix,)


@app.cell
def _(Path, cv2, datasets, get_matrix, models, np):
    results = {}
    processed_names = []
    output_dir = Path(__file__).resolve().parent.parent / "gt_application_results"
    output_dir.mkdir(exist_ok=True)
    model_names = {
        "Сдвиг": ("translation", ["tx", "ty"]),
        "Сдвиг + масштаб + поворот": ("similarity", ["tx", "ty", "scale", "theta"]),
        "Проективное": ("projective", ["tx", "ty", "scale", "theta", "g", "h"]),
    }
    channel_names = ["B", "G", "R"]
    for image_name, data in datasets.items():
        image_path = data["path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        height, width = image.shape[:2]
        bound_1, bound_2 = data["bounds"]
        if not (0 < bound_1 < bound_2 < height):
            raise ValueError(f"Некорректные границы кадров: {image_name}: {data['bounds']}")
        y_ranges = [(0, bound_1), (bound_1, bound_2), (bound_2, height)]
        panels = [
            image[y_start:y_end, :, :]
            for y_start, y_end in y_ranges
        ]
        config_data = data["config"]
        gt_data = data["gt"]
        reference_index = config_data["reference_index"]
        if reference_index not in (0, 1, 2):
            raise ValueError(f"Некорректный reference_index: {image_name}")
        reference_panel = panels[reference_index]
        if config_data["scan_size"] != {"width": width, "height": height}:
            raise ValueError(f"Размер скана не совпадает с config: {image_name}")
        if config_data["output_size"] != {"width": width, "height": reference_panel.shape[0]}:
            raise ValueError(f"Размер результата не совпадает с config: {image_name}")
        results[image_name] = {}
        for model in models:
            model_key, parameter_names = model_names[model]
            model_gt = gt_data["models"][model_key]
            if len(model_gt["panels"]) != 3 or any(
                entry["index"] != i or entry["channel"] != channel_names[i]
                or entry["is_reference"] != (i == reference_index)
                for i, entry in enumerate(model_gt["panels"])
            ):
                raise ValueError(f"Некорректный порядок каналов GT: {image_name}/{model}")
            aligned_panels = [None, None, None]
            aligned_panels[reference_index] = reference_panel
            for panel_index in range(3):
                if panel_index == reference_index:
                    continue
                parameters = model_gt["panels"][panel_index]["parameters"]
                params = np.array([parameters[key] for key in parameter_names], dtype=np.float64)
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
            if not cv2.imwrite(
                str(output_dir / f"{image_name}_{model_key}_gt.png"),
                color_image,
            ):
                raise OSError(f"Не удалось сохранить {image_name}/{model}")
        processed_names.append(image_name)
    print(f"Обработано изображений: {len(processed_names)} из {len(datasets)}")
    print(f"Результаты сохранены в папку: {output_dir.resolve()}")
    return processed_names, results


@app.cell
def _(cv2, models, plt, processed_names, results):
    for _image_name in processed_names:
        fig, axes = plt.subplots(1, len(models), figsize=(18, 6))
        for axis, _model in zip(axes, models):
            axis.imshow(cv2.cvtColor(results[_image_name][_model], cv2.COLOR_BGR2RGB))
            axis.set_title(_model)
            axis.axis("off")
        fig.suptitle(f"{_image_name}: применение готового GT")
        fig.tight_layout()
        plt.show()
    return


if __name__ == "__main__":
    app.run()
