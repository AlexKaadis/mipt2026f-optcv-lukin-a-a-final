import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.optimize import minimize, least_squares
    from time import perf_counter
    from generator import load_point_cloud, load_raster, line_points

    return (
        least_squares,
        line_points,
        load_point_cloud,
        load_raster,
        minimize,
        mo,
        np,
        perf_counter,
        plt,
    )


@app.cell
def _(load_point_cloud, load_raster):
    cloud_data = load_point_cloud("data/point_cloud/pc_demo_0001.csv")
    raster_data = load_raster("data/raster/images/img_demo_0001.png", "data/raster/ground_truth.csv")
    return cloud_data, raster_data


@app.cell
def _(cloud_data, plt):
    _points = cloud_data["points"]
    _fig, _ax = plt.subplots(figsize=(9, 6))
    _ax.scatter(_points[:, 0], _points[:, 1], s=20)
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.set_title("Point cloud")
    _ax.grid()
    _ax.invert_yaxis() # пришлось добавить, чтобы облако и растр совпадали
    _fig
    return


@app.cell
def _(plt, raster_data):
    _fig, _ax = plt.subplots(figsize=(9, 6))
    _ax.imshow(raster_data["raster"], cmap="gray_r", origin="upper")
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.set_title("Raster")
    _fig
    return


@app.cell
def _(np):
    def normalize_line(rho, theta):
        theta = theta%(2*np.pi)
        if theta >= np.pi:
            theta -= np.pi
            rho = -rho
        return rho, theta

    def residuals(params, points):
        rho, theta = params
        return points[:, 0]*np.cos(theta) + points[:, 1]*np.sin(theta) - rho

    def weighted_l2(params, points, weights):
        r = residuals(params, points)
        return np.sum(weights*r**2)/np.sum(weights)

    def weighted_l1(params, points, weights):
        r = residuals(params, points)
        return np.sum(weights*np.abs(r))/np.sum(weights)

    def rho_error(rho_estimated, rho_true):
        return rho_estimated - rho_true

    def theta_error_rad(theta_estimated, theta_true):
        return (theta_estimated - theta_true + np.pi)%(2*np.pi) - np.pi

    def theta_error_deg(theta_estimated, theta_true):
        return np.degrees(theta_error_rad(theta_estimated, theta_true))

    def evaluate_result(rho_true,
                        theta_true,
                        rho_estimated,
                        theta_estimated):
        return {"rho_error": rho_error(rho_estimated, rho_true),
                "theta_error_rad": theta_error_rad(theta_estimated, theta_true),
                "theta_error_deg": theta_error_deg(theta_estimated, theta_true)}

    return evaluate_result, normalize_line, residuals, weighted_l1, weighted_l2


@app.cell
def _(mo):
    mo.md(r"""
    Мой градиентный спуск

    Для \(L2\) используются производные

    \[
    \frac{\partial J}{\partial\rho}
    =
    -2\frac{\sum_i w_i r_i}{\sum_i w_i},
    \]

    \[
    \frac{\partial J}{\partial\theta}
    =
    2\frac{\sum_i w_i r_i
    (-x_i\sin\theta+y_i\cos\theta)}
    {\sum_i w_i}.
    \]

    На каждом шаге параметры сдвигаются в сторону антиградиента:

    \[
    \rho_{k+1}=\rho_k-\eta_\rho
    \frac{\partial J}{\partial\rho},
    \qquad
    \theta_{k+1}=\theta_k-\eta_\theta
    \frac{\partial J}{\partial\theta}.
    \]

    Для \(L1\) всё почти то же самое, но функция \(|r|\) негладкая в нуле, из-за чего используется `sign(r)`.

    [Градиентный спуск — Wikipedia](https://ru.wikipedia.org/wiki/Градиентный_спуск)
    """)
    return


@app.cell
def _(normalize_line, np, residuals, weighted_l1, weighted_l2):
    def solve_gd_l2(points,
                    weights,
                    rho_start=0.0,
                    theta_start=np.pi/4,
                    lr_rho=0.05,
                    lr_theta=2e-6,
                    n_iter=3000):
        rho, theta = rho_start, theta_start
        x, y = points[:, 0], points[:, 1]
        weight_sum = np.sum(weights)
        history = []
        for _ in range(n_iter):
            r = residuals((rho, theta), points)
            loss = np.sum(weights*r**2)/weight_sum
            history.append((rho, theta, loss))
            drho = -2*np.sum(weights*r)/weight_sum
            dtheta = 2*np.sum(weights*r*(-x*np.sin(theta) + y*np.cos(theta)))/weight_sum
            rho -= lr_rho*drho
            theta -= lr_theta*dtheta
            rho, theta = normalize_line(rho, theta)
        history.append((rho, theta, weighted_l2((rho, theta), points, weights)))
        return {"params": np.array([rho, theta]),
                "history": np.array(history),
                "iterations": n_iter,
                "loss": history[-1][2]}

    def solve_gd_l1(points,
                    weights,
                    rho_start=0.0,
                    theta_start=np.pi/4,
                    lr_rho=0.25,
                    lr_theta=1e-4,
                    n_iter=4000):
        rho, theta = rho_start, theta_start
        x, y = points[:, 0], points[:, 1]
        weight_sum = np.sum(weights)
        history = []
        for _ in range(n_iter):
            r = residuals((rho, theta), points)
            loss = np.sum(weights*np.abs(r))/weight_sum
            history.append((rho, theta, loss))
            sign_r = np.sign(r)
            drho = -np.sum(weights*sign_r)/weight_sum
            dtheta = np.sum(weights*sign_r*(-x*np.sin(theta) + y*np.cos(theta)))/weight_sum
            rho -= lr_rho*drho
            theta -= lr_theta*dtheta
            rho, theta = normalize_line(rho, theta)
        history.append((rho, theta, weighted_l1((rho, theta), points, weights)))
        return {"params": np.array([rho, theta]),
                "history": np.array(history),
                "iterations": n_iter,
                "loss": history[-1][2]}

    return solve_gd_l1, solve_gd_l2


@app.cell
def _(mo):
    mo.md(r"""
    Библиотечные оптимизаторы

    Nelder–Mead

    `scipy.optimize.minimize(..., method="Nelder-Mead")` — метод прямого поиска.
    Он не использует производные: в двумерном пространстве параметров \((\rho,\theta)\) алгоритм перемещает и деформирует симплекс и сравнивает значения целевой функции в его вершинах.

    Источники:

    [Метод Нелдера — Мида — Wikipedia](https://ru.wikipedia.org/wiki/Метод_Нелдера_—_Мида)

    [SciPy: minimize(method="Nelder-Mead")](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-neldermead.html)

    Soft-L1

    `scipy.optimize.least_squares(..., loss="soft_l1")` использует гладкую робастную функцию штрафа. Около нуля она ведёт себя похоже на квадратичную ошибку, а большие остатки штрафует значительно слабее обычного L2.

    [SciPy: least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
    """)
    return


@app.cell
def _(least_squares, minimize, normalize_line, np, residuals, weighted_l2):
    def solve_nelder_mead(points,
                          weights,
                          rho_start=0.0,
                          theta_start=np.pi/4):
        history = []
        def callback(params):
            rho, theta = normalize_line(*params)
            history.append((rho, theta, weighted_l2((rho, theta), points, weights)))
        result = minimize(
            weighted_l2,
            np.array([rho_start, theta_start]),
            args=(points, weights),
            method="Nelder-Mead",
            callback=callback,
        )
        rho, theta = normalize_line(*result.x)
        return {"params": np.array([rho, theta]),
                "history": np.array(history),
                "iterations": result.nit,
                "function_calls": result.nfev,
                "loss": weighted_l2((rho, theta), points, weights)}

    def solve_soft_l1(points,
                      weights,
                      rho_start=0.0,
                      theta_start=np.pi/4):
        sqrt_weights = np.sqrt(weights)
        def weighted_residuals(params):
            return sqrt_weights*residuals(params, points)
        result = least_squares(
            weighted_residuals,
            np.array([rho_start, theta_start]),
            loss="soft_l1",
        )
        rho, theta = normalize_line(*result.x)
        return {"params": np.array([rho, theta]),
                "history": None,
                "iterations": result.nfev,
                "function_calls": result.nfev,
                "loss": float(result.cost)}

    return solve_nelder_mead, solve_soft_l1


@app.cell
def _(
    np,
    perf_counter,
    solve_gd_l1,
    solve_gd_l2,
    solve_nelder_mead,
    solve_soft_l1,
):
    def solve_point_cloud(points, weights, method="gd_l2"):
        start = perf_counter()
        if method == "gd_l2":
            result = solve_gd_l2(points, weights)
        elif method == "gd_l1":
            result = solve_gd_l1(points, weights)
        elif method == "nelder_l2":
            result = solve_nelder_mead(points, weights)
        elif method == "soft_l1":
            result = solve_soft_l1(points, weights)
        else:
            raise ValueError("unknown method")
        result["time_ms"] = 1000*(perf_counter() - start)
        return result

    def raster_to_point_cloud(raster):
        y, x = np.nonzero(raster)
        points = np.column_stack([x, y])
        weights = raster[y, x]
        return points, weights

    def solve_raster(raster, method="gd_l2"):
        start = perf_counter()
        points, weights = raster_to_point_cloud(raster)
        result = solve_point_cloud(points, weights, method)
        result["time_ms"] = 1000*(perf_counter() - start)
        return result

    return solve_point_cloud, solve_raster


@app.cell
def _(cloud_data, solve_point_cloud):
    method_keys = ["gd_l2", "gd_l1", "nelder_l2", "soft_l1"]
    cloud_solutions = {
        method: solve_point_cloud(
            cloud_data["points"],
            cloud_data["weights"],
            method,
        )
        for method in method_keys
    }
    return cloud_solutions, method_keys


@app.cell
def _(method_keys, raster_data, solve_raster):
    raster_solutions = {
        method: solve_raster(raster_data["raster"], method)
        for method in method_keys
    }
    return (raster_solutions,)


@app.cell
def _(cloud_data, cloud_solutions, line_points, np, plt, raster_data):
    _height, _width = raster_data["raster"].shape
    _points = cloud_data["points"]
    _t = np.linspace(-1200.0, 1200.0, 2500)
    _fig, _ax = plt.subplots(figsize=(9, 6))
    _ax.scatter(_points[:, 0], _points[:, 1], s=18, label="Measurements")
    _all_lines = [
        ((cloud_data["rho"], cloud_data["theta"]), "Ground truth"),
        (cloud_solutions["gd_l2"]["params"], "GD L2"),
        (cloud_solutions["gd_l1"]["params"], "GD L1"),
        (cloud_solutions["nelder_l2"]["params"], "Nelder-Mead L2"),
        (cloud_solutions["soft_l1"]["params"], "Soft-L1"),
    ]
    for _params, _label in _all_lines:
        _line = line_points(_params[0], _params[1], _t)
        _inside = ((_line[:, 0] >= 0.0)
                   & (_line[:, 0] <= _width - 1)
                   & (_line[:, 1] >= 0.0)
                   & (_line[:, 1] <= _height - 1))
        _ax.plot(_line[_inside, 0], _line[_inside, 1], label=_label)
    _ax.set_xlim(0, _width - 1)
    _ax.set_ylim(_height - 1, 0)
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.set_title("Point cloud fitting")
    _ax.grid()
    _ax.legend()
    _fig
    return


@app.cell
def _(line_points, np, plt, raster_data, raster_solutions):
    _height, _width = raster_data["raster"].shape
    _t = np.linspace(-1500.0, 1500.0, 3000)
    _fig, _ax = plt.subplots(figsize=(9, 6))
    _ax.imshow(raster_data["raster"], cmap="gray_r", origin="upper")
    _all_lines = [
        ((raster_data["rho"], raster_data["theta"]), "Ground truth"),
        (raster_solutions["gd_l2"]["params"], "GD L2"),
        (raster_solutions["gd_l1"]["params"], "GD L1"),
        (raster_solutions["nelder_l2"]["params"], "Nelder-Mead L2"),
        (raster_solutions["soft_l1"]["params"], "Soft-L1"),
    ]
    for _params, _label in _all_lines:
        _line = line_points(_params[0], _params[1], _t)
        _inside = ((_line[:, 0] >= 0.0)
                   & (_line[:, 0] <= _width - 1)
                   & (_line[:, 1] >= 0.0)
                   & (_line[:, 1] <= _height - 1))
        _ax.plot(_line[_inside, 0], _line[_inside, 1], label=_label)
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.set_title("Raster fitting")
    _ax.legend()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Для облака точек и растра все методы дают близкие оценки прямой. Результаты GD L2, Nelder–Mead L2 и Soft-L1 практически совпадают с эталоном.

    GD L1 даёт относительно близкое решение. По дальнейшим графикам траектории и сходимости будет видно, что субградиентный метод при постоянном шаге продолжает колебаться около найденного минимума.
    """)
    return


@app.cell
def _(cloud_data, cloud_solutions, np, plt, weighted_l2):
    _gd_history = cloud_solutions["gd_l2"]["history"]
    _nelder_history = cloud_solutions["nelder_l2"]["history"]
    _rho_min = min(cloud_data["rho"], _gd_history[:, 0].min(), _nelder_history[:, 0].min()) - 20.0
    _rho_max = max(cloud_data["rho"], _gd_history[:, 0].max(), _nelder_history[:, 0].max()) + 20.0
    _rho_values = np.linspace(_rho_min, _rho_max, 120)
    _theta_values = np.linspace(0.0, np.pi, 120)
    _R, _T = np.meshgrid(_rho_values, _theta_values)
    _loss = np.empty_like(_R)
    for _i in range(_R.shape[0]):
        for _j in range(_R.shape[1]):
            _loss[_i, _j] = weighted_l2(
                (_R[_i, _j], _T[_i, _j]),
                cloud_data["points"],
                cloud_data["weights"],
            )
    _fig, _ax = plt.subplots(figsize=(9, 7))
    _contour = _ax.contourf(_R, _T, _loss, levels=45)
    _ax.plot(_gd_history[:, 0],
             _gd_history[:, 1],
             linewidth=1.5,
             label="GD L2")
    _ax.plot(_nelder_history[:, 0],
             _nelder_history[:, 1],
             linewidth=1.5,
             label="Nelder-Mead L2")
    _ax.scatter(cloud_data["rho"],
                cloud_data["theta"],
                marker="x",
                s=90,
                label="Ground truth")
    _ax.set_xlabel("rho")
    _ax.set_ylabel("theta, rad")
    _ax.set_title("L2 loss landscape")
    _ax.legend()
    _fig.colorbar(_contour, ax=_ax, label="L2 loss")
    _fig
    return


@app.cell
def _(cloud_data, cloud_solutions, np, plt, weighted_l1):
    _history = cloud_solutions["gd_l1"]["history"]
    _rho_min = min(cloud_data["rho"], _history[:, 0].min()) - 20.0
    _rho_max = max(cloud_data["rho"], _history[:, 0].max()) + 20.0
    _rho_values = np.linspace(_rho_min, _rho_max, 120)
    _theta_values = np.linspace(0.0, np.pi, 120)
    _R, _T = np.meshgrid(_rho_values, _theta_values)
    _loss = np.empty_like(_R)
    for _i in range(_R.shape[0]):
        for _j in range(_R.shape[1]):
            _loss[_i, _j] = weighted_l1(
                (_R[_i, _j], _T[_i, _j]),
                cloud_data["points"],
                cloud_data["weights"],
            )
    _fig, _ax = plt.subplots(figsize=(9, 7))
    _contour = _ax.contourf(_R, _T, _loss, levels=45)
    _ax.plot(_history[:, 0],
             _history[:, 1],
             linewidth=1.5,
             label="GD L1")
    _ax.scatter(cloud_data["rho"],
                cloud_data["theta"],
                marker="x",
                s=90,
                label="Ground truth")
    _ax.set_xlabel("rho")
    _ax.set_ylabel("theta, rad")
    _ax.set_title("L1 loss landscape")
    _ax.legend()
    _fig.colorbar(_contour, ax=_ax, label="L1 loss")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Для L2 градиентный спуск достаточно быстро выходит в область минимума
    и затем плавно стабилизируется. Nelder–Mead движется по другой траектории,
    но приходит примерно в ту же область решения.

    Для L1 используется субградиентный спуск. После изменения параметров
    он также доходит до области минимума, однако в конце траектории заметны
    колебания около решения, но не дойдя до него. Скорее всего это связано с использованием постоянного шага. Также хочу заметить, что я долго подбирал нормальные вводные параметры в solve_gd_l1, чтобы он вообще смог даже до области ответа дойти
    """)
    return


@app.cell
def _(cloud_solutions, plt):
    _history = cloud_solutions["gd_l2"]["history"]
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.plot(_history[:, 2])
    _ax.set_xlabel("Iteration")
    _ax.set_ylabel("L2 loss")
    _ax.set_title("GD L2 convergence")
    _ax.grid()
    _fig
    return


@app.cell
def _(cloud_solutions, plt):
    _history = cloud_solutions["gd_l1"]["history"]
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.plot(_history[:, 2])
    _ax.set_xlabel("Iteration")
    _ax.set_ylabel("L1 loss")
    _ax.set_title("GD L1 convergence")
    _ax.grid()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    Оценка результатов

    \[
    \Delta\rho=\hat\rho-\rho_{\text{true}},
    \]

    \[
    \Delta\theta=
    [(\hat\theta-\theta_{\text{true}}+\pi)\bmod 2\pi]-\pi,
    \]

    \[
    \Delta\theta_{\deg}=
    \Delta\theta\frac{180}{\pi}.
    \]
    """)
    return


@app.cell
def _(evaluate_result, normalize_line):
    def result_row(input_type,
                   method_name,
                   rho_true,
                   theta_true,
                   result):
        rho_estimated, theta_estimated = normalize_line(*result["params"])
        errors = evaluate_result(rho_true, theta_true, rho_estimated, theta_estimated)
        return {
            "input": input_type,
            "method": method_name,
            "rho_true": rho_true,
            "theta_true": theta_true,
            "rho_estimated": rho_estimated,
            "theta_estimated": theta_estimated,
            **errors,
            "iterations": result["iterations"],
            "time_ms": result["time_ms"],
        }

    return (result_row,)


@app.cell
def _(
    cloud_data,
    cloud_solutions,
    mo,
    raster_data,
    raster_solutions,
    result_row,
):
    _names = {
        "gd_l2": "Gradient descent L2",
        "gd_l1": "Gradient descent L1",
        "nelder_l2": "Nelder-Mead L2",
        "soft_l1": "Soft-L1",
    }
    result_rows = []
    for _method, _name in _names.items():
        result_rows.append(
            result_row(
                "point cloud",
                _name,
                cloud_data["rho"],
                cloud_data["theta"],
                cloud_solutions[_method],
            )
        )
    for _method, _name in _names.items():
        result_rows.append(
            result_row(
                "raster",
                _name,
                raster_data["rho"],
                raster_data["theta"],
                raster_solutions[_method],
            )
        )
    mo.ui.table(result_rows)
    return


if __name__ == "__main__":
    app.run()
