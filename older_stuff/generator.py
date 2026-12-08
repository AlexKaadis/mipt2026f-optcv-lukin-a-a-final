import csv
from pathlib import Path
import numpy as np
from PIL import Image

def generate_point_cloud(n_points=100,
                         image_shape=(480, 640),
                         theta_range=(0.0, np.pi),
                         noise_type="gaussian",
                         noise_scale=2.0,
                         outlier_fraction=0.1,
                         outlier_scale=20.0,
                         seed=42):
    rng = np.random.default_rng(seed)
    height, width = image_shape

    theta = rng.uniform(*theta_range)
    x0 = rng.uniform(0.0, width - 1)
    y0 = rng.uniform(0.0, height - 1)

    normal = np.array([np.cos(theta), np.sin(theta)])
    direction = np.array([-np.sin(theta), np.cos(theta)])
    rho = x0*np.cos(theta) + y0*np.sin(theta)

    tx = [-np.inf, np.inf]
    ty = [-np.inf, np.inf]

    if abs(direction[0]) > 1e-10:
        tx = sorted([(0.0 - x0)/direction[0],
                     (width - 1.0 - x0)/direction[0]])
    if abs(direction[1]) > 1e-10:
        ty = sorted([(0.0 - y0)/direction[1],
                     (height - 1.0 - y0)/direction[1]])

    t_min = max(tx[0], ty[0])
    t_max = min(tx[1], ty[1])
    t = rng.uniform(t_min, t_max, n_points)

    anchor = np.array([x0, y0])
    points_true = anchor + t[:, None]*direction

    if noise_type == "gaussian":
        noise = rng.normal(0.0, noise_scale, n_points)
    elif noise_type == "uniform":
        noise = rng.uniform(-noise_scale, noise_scale, n_points)
    elif noise_type == "laplace":
        noise = rng.laplace(0.0, noise_scale, n_points)
    elif noise_type == "none":
        noise = np.zeros(n_points)
    else:
        raise ValueError("wrong noise type")

    points = points_true + noise[:, None]*normal
    n_outliers = round(n_points*outlier_fraction)
    outlier_mask = np.zeros(n_points, dtype=bool)

    if n_outliers > 0:
        indices = rng.choice(n_points, n_outliers, replace=False)
        outlier_mask[indices] = True
        outlier_noise = rng.normal(0.0, outlier_scale, n_outliers)
        points[indices] += outlier_noise[:, None]*normal

    points[:, 0] = np.clip(points[:, 0], 0.0, width - 1.0)
    points[:, 1] = np.clip(points[:, 1], 0.0, height - 1.0)
    weights = np.ones(n_points)

    return {"rho": rho,
            "theta": theta,
            "points": points,
            "points_true": points_true,
            "weights": weights,
            "outlier_mask": outlier_mask,
            "image_shape": image_shape}

def generate_raster(n_points=1500,
                    image_shape=(480, 640),
                    theta_range=(0.0, np.pi),
                    noise_type="gaussian",
                    noise_scale=2.0,
                    outlier_fraction=0.1,
                    outlier_scale=20.0,
                    seed=42):
    cloud = generate_point_cloud(n_points=n_points,
                                 image_shape=image_shape,
                                 theta_range=theta_range,
                                 noise_type=noise_type,
                                 noise_scale=noise_scale,
                                 outlier_fraction=outlier_fraction,
                                 outlier_scale=outlier_scale,
                                 seed=seed)

    height, width = image_shape
    x = np.rint(cloud["points"][:, 0]).astype(int)
    y = np.rint(cloud["points"][:, 1]).astype(int)
    raster = np.zeros((height, width), dtype=float)
    np.add.at(raster, (y, x), cloud["weights"])

    return {"rho": cloud["rho"],
            "theta": cloud["theta"],
            "raster": raster,
            "image_shape": image_shape}

def line_points(rho, theta, t):
    normal = np.array([np.cos(theta), np.sin(theta)])
    direction = np.array([-np.sin(theta), np.cos(theta)])
    return rho*normal + t[:, None]*direction

def save_point_cloud(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["x", "y", "w"])
        writer.writerow([data["rho"], data["theta"], ""])
        for point, weight in zip(data["points"], data["weights"]):
            writer.writerow([point[0], point[1], weight])

    return path

def load_point_cloud(path):
    path = Path(path)

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))

    rho = float(rows[1][0])
    theta = float(rows[1][1])
    points = np.array([[float(row[0]), float(row[1])] for row in rows[2:]])
    weights = np.array([float(row[2]) for row in rows[2:]])

    return {"rho": rho,
            "theta": theta,
            "points": points,
            "weights": weights}

def save_raster(data, image_path, ground_truth_path):
    image_path = Path(image_path)
    ground_truth_path = Path(ground_truth_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)

    raster = data["raster"]
    if raster.max() > 0:
        image = np.rint(255*raster/raster.max()).astype(np.uint8)
    else:
        image = np.zeros_like(raster, dtype=np.uint8)

    Image.fromarray(image, mode="L").save(image_path)

    with ground_truth_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "rho", "theta"])
        writer.writerow([str(image_path), data["rho"], data["theta"]])

    return image_path, ground_truth_path

def load_raster(image_path, ground_truth_path):
    image_path = Path(image_path)
    ground_truth_path = Path(ground_truth_path)
    raster = np.array(Image.open(image_path).convert("L"), dtype=float)

    with ground_truth_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    row = rows[0]
    return {"rho": float(row["rho"]),
            "theta": float(row["theta"]),
            "raster": raster}
