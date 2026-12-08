import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from generator import generate_point_cloud, generate_raster, line_points, save_point_cloud, load_point_cloud, save_raster, load_raster

    return (
        generate_point_cloud,
        generate_raster,
        line_points,
        load_point_cloud,
        load_raster,
        np,
        plt,
        save_point_cloud,
        save_raster,
    )


@app.cell
def _(np):
    cloud_config = {"n_points": 100,
                    "image_shape": (600, 800),
                    "theta_range": (0.0, np.pi),
                    "noise_type": "gaussian",
                    "noise_scale": 2.0,
                    "outlier_fraction": 0.1,
                    "outlier_scale": 20.0,
                    "seed": 74}

    raster_config = {"n_points": 2500,
                     "image_shape": (600, 800),
                     "theta_range": (0.0, np.pi),
                     "noise_type": "gaussian",
                     "noise_scale": 2.0,
                     "outlier_fraction": 0.1,
                     "outlier_scale": 20.0,
                     "seed": 74}
    return cloud_config, raster_config


@app.cell
def _(cloud_config, generate_point_cloud):
    cloud_data = generate_point_cloud(**cloud_config)
    return (cloud_data,)


@app.cell
def _(cloud_data):
    {"rho": cloud_data["rho"],
     "theta": cloud_data["theta"],
     "points": len(cloud_data["points"]),
     "outliers": int(cloud_data["outlier_mask"].sum()),
     "image_shape": cloud_data["image_shape"]}
    return


@app.cell
def _(cloud_data, line_points, np, plt):
    _points = cloud_data["points"]
    _mask = cloud_data["outlier_mask"]
    _height, _width = cloud_data["image_shape"]
    _t = np.linspace(-1000.0, 1000.0, 2000)
    _line = line_points(cloud_data["rho"], cloud_data["theta"], _t)
    _inside = ((_line[:, 0] >= 0.0)
               & (_line[:, 0] <= _width - 1)
               & (_line[:, 1] >= 0.0)
               & (_line[:, 1] <= _height - 1))

    _fig, _ax = plt.subplots(figsize=(9, 6))
    _ax.scatter(_points[~_mask, 0], _points[~_mask, 1], s=20, label="Measurements")
    _ax.scatter(_points[_mask, 0], _points[_mask, 1], marker="x", s=45, label="Outliers")
    _ax.plot(_line[_inside, 0], _line[_inside, 1], label="Ground truth")
    _ax.set_xlim(0, _width - 1)
    _ax.set_ylim(_height - 1, 0)
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.set_title("Generated point cloud")
    _ax.grid()
    _ax.legend()
    _fig
    return


@app.cell
def _(cloud_data, save_point_cloud):
    cloud_path = save_point_cloud(cloud_data, "data/point_cloud/pc_demo_0001.csv")
    cloud_path
    return (cloud_path,)


@app.cell
def _(cloud_path, load_point_cloud):
    loaded_cloud = load_point_cloud(cloud_path)
    {"rho": loaded_cloud["rho"],
     "theta": loaded_cloud["theta"],
     "points": len(loaded_cloud["points"])}
    return


@app.cell
def _(generate_raster, raster_config):
    raster_data = generate_raster(**raster_config)
    return (raster_data,)


@app.cell
def _(line_points, np, plt, raster_data):
    _height, _width = raster_data["image_shape"]
    _t = np.linspace(-1000.0, 1000.0, 2000)
    _line = line_points(raster_data["rho"], raster_data["theta"], _t)
    _inside = ((_line[:, 0] >= 0.0)
               & (_line[:, 0] <= _width - 1)
               & (_line[:, 1] >= 0.0)
               & (_line[:, 1] <= _height - 1))

    _fig, _ax = plt.subplots(figsize=(9, 6))
    _ax.imshow(np.log1p(raster_data["raster"]), cmap="gray_r", origin="upper") # сделал, чтобы лучше было видно точки, они до этого были ещё незаметнее
    _ax.plot(_line[_inside, 0], _line[_inside, 1], label="Ground truth")
    _ax.set_title("Generated raster")
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.legend()
    _fig
    return


@app.cell
def _(raster_data, save_raster):
    raster_image_path, raster_gt_path = save_raster(
        raster_data,
        "data/raster/images/img_demo_0001.png",
        "data/raster/ground_truth.csv"
    )
    (raster_image_path, raster_gt_path)
    return raster_gt_path, raster_image_path


@app.cell
def _(load_raster, np, raster_gt_path, raster_image_path):
    loaded_raster = load_raster(raster_image_path, raster_gt_path)
    {"rho_loaded": loaded_raster["rho"],
     "theta_loaded_deg": np.degrees(loaded_raster["theta"]),
     "raster_shape": loaded_raster["raster"].shape}
    return


if __name__ == "__main__":
    app.run()
