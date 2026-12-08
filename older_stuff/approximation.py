import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt

    return np, plt


@app.function
def ground_truth(x, model, coeffs):
    if model == "linear":
        a, b = coeffs
        return a*x + b
    if model == "quadratic":
        a, b, c = coeffs
        return a*x**2 + b*x + c
    raise ValueError("wrong model")


@app.cell
def _(np):
    def generate_cloud(
        model="linear",
        n_points=100,
        x_range=(-5.0, 5.0),
        noise_std=1.1,
        outlier_fraction=0.1,
        outlier_scale=5.0,
        seed=42,
    ):
        rng = np.random.default_rng(seed)
        if model == "linear":
            coeffs = np.array([1.5, 2.0])
        elif model == "quadratic":
            coeffs = np.array([0.5, -1.5, 2.0])
        else:
            raise ValueError("wrong model")
        x = rng.uniform(x_range[0], x_range[1], size=n_points)
        x.sort()
        y_true = ground_truth(x, model, coeffs)
        y = y_true + rng.normal(0.0, noise_std, size=n_points)
        n_outliers = round(n_points*outlier_fraction)
        outlier_mask = np.zeros(n_points, dtype=bool)
        if n_outliers > 0:
            indices = rng.choice(n_points, size=n_outliers, replace=False)
            outlier_mask[indices] = True
            y[indices] += rng.normal(0.0, outlier_scale, size=n_outliers)
        return {
            "model": model,
            "coeffs": coeffs,
            "x": x,
            "y": y,
            "y_true": y_true,
            "outlier_mask": outlier_mask,
        }

    return (generate_cloud,)


@app.cell
def _(generate_cloud):
    cloud_data = generate_cloud(
        model="linear",
        n_points=100,
        noise_std=1.1,
        outlier_fraction=0.1,
        seed=42,
    )
    return (cloud_data,)


@app.cell
def _(cloud_data):
    (
        cloud_data["x"].shape,
        cloud_data["y"].shape,
        cloud_data["outlier_mask"].sum(),
        cloud_data["coeffs"],
    )
    return


@app.cell
def _(cloud_data, plt):
    _x = cloud_data["x"]
    _y = cloud_data["y"]
    _y_true = cloud_data["y_true"]
    _mask = cloud_data["outlier_mask"]

    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.plot(_x, _y_true, label="Ground truth")
    _ax.scatter(_x[~_mask], _y[~_mask], label="Measurements")
    _ax.scatter(_x[_mask], _y[_mask], marker="x", label="Outliers")
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.set_title("Generated data")
    _ax.grid()
    _ax.legend()
    _fig
    return


@app.cell
def _():
    from scipy.optimize import least_squares
    from scipy.optimize import minimize

    return least_squares, minimize


@app.cell
def _(np):
    def mse_loss(coeffs, x, y, model):
        y_pred = ground_truth(x, model, coeffs)
        return np.mean((y_pred - y)**2)

    return (mse_loss,)


@app.cell
def _(np):
    def solve_gradient_descent(x, y, learning_rate=0.03, n_iter=100):
        a = 0.0
        b = 0.0
        history = []
        loss = np.mean((a*x + b - y)**2)
        history.append((a, b, loss))
        for _ in range(n_iter):
            error = a*x + b - y
            da = 2*np.mean(error*x)
            db = 2*np.mean(error)
            a -= learning_rate*da
            b -= learning_rate*db
            loss = np.mean((a*x + b - y)**2)
            history.append((a, b, loss))
        return np.array([a, b]), np.array(history)

    return (solve_gradient_descent,)


@app.cell
def _(cloud_data, solve_gradient_descent):
    gd_coeffs, gd_history = solve_gradient_descent(
        cloud_data["x"],
        cloud_data["y"],
    )

    gd_coeffs
    return (gd_history,)


@app.cell
def _(cloud_data, gd_history, mse_loss, np, plt):
    _a_values = np.linspace(-0.5, 2.5, 120)
    _b_values = np.linspace(-1.0, 4.0, 120)

    _A, _B = np.meshgrid(_a_values, _b_values)
    _loss = np.empty_like(_A)

    for _i in range(_A.shape[0]):
        for _j in range(_A.shape[1]):
            _coeffs = np.array([_A[_i, _j], _B[_i, _j]])
            _loss[_i, _j] = mse_loss(
                _coeffs,
                cloud_data["x"],
                cloud_data["y"],
                "linear",
            )
    _fig, _ax = plt.subplots(figsize=(9, 7))
    _contour = _ax.contourf(
        _A,
        _B,
        _loss,
        levels=40,
    )
    _ax.plot(
        gd_history[:, 0],
        gd_history[:, 1],
        marker="o",
        markersize=2,
        label="Gradient descent",
    )
    _ax.scatter(
        gd_history[0, 0],
        gd_history[0, 1],
        s=80,
        label="Start",
    )
    _ax.scatter(
        gd_history[-1, 0],
        gd_history[-1, 1],
        s=80,
        label="Finish",
    )
    _ax.scatter(
        cloud_data["coeffs"][0],
        cloud_data["coeffs"][1],
        marker="x",
        s=100,
        label="Ground truth",
    )
    _ax.set_xlabel("a")
    _ax.set_ylabel("b")
    _ax.set_title("MSE landscape")
    _ax.legend()

    _fig.colorbar(_contour, ax=_ax, label="MSE")
    _fig
    return


@app.cell
def _(minimize, mse_loss, np):
    def solve_nelder_mead(x, y, model):
        n_coeffs = 2 if model == "linear" else 3
        result = minimize(
            mse_loss,
            np.zeros(n_coeffs),
            args=(x, y, model),
            method="Nelder-Mead",
        )
        return result

    return (solve_nelder_mead,)


@app.cell
def _(cloud_data, solve_nelder_mead):
    nelder_result = solve_nelder_mead(
        cloud_data["x"],
        cloud_data["y"],
        cloud_data["model"],
    )

    nelder_coeffs = nelder_result.x
    nelder_coeffs
    return (nelder_coeffs,)


@app.cell
def _(np):
    def build_matrix(x, model):
        if model == "linear":
            return np.column_stack((x, np.ones_like(x)))
        if model == "quadratic":
            return np.column_stack((x**2, x, np.ones_like(x)))
        raise ValueError("wrong model")
    def solve_lstsq(x, y, model):
        A = build_matrix(x, model)
        coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        return coeffs

    return build_matrix, solve_lstsq


@app.cell
def _(cloud_data, solve_lstsq):
    lstsq_coeffs = solve_lstsq(
        cloud_data["x"],
        cloud_data["y"],
        cloud_data["model"],
    )

    lstsq_coeffs
    return (lstsq_coeffs,)


@app.cell
def _(build_matrix, cloud_data, least_squares, np):
    def solve_robust(x, y, model):
        A = build_matrix(x, model)
        def residuals(coeffs):
            return A@coeffs - y
        result = least_squares(
            residuals,
            np.zeros(A.shape[1]),
            loss="soft_l1",
        )
        return result
    robust_result = solve_robust(
        cloud_data["x"],
        cloud_data["y"],
        cloud_data["model"],
    )

    robust_coeffs = robust_result.x
    robust_coeffs
    return robust_coeffs, solve_robust


@app.cell
def _(cloud_data, lstsq_coeffs, nelder_coeffs, robust_coeffs):
    (
        cloud_data["coeffs"],
        lstsq_coeffs,
        robust_coeffs,
        nelder_coeffs
    )
    return


@app.cell
def _(cloud_data, lstsq_coeffs, nelder_coeffs, np, plt, robust_coeffs):
    _x = np.linspace(cloud_data["x"].min(), cloud_data["x"].max(), 500)

    _y_true = ground_truth(_x, cloud_data["model"], cloud_data["coeffs"])
    _y_lstsq = ground_truth(_x, cloud_data["model"], lstsq_coeffs)
    _y_nelder = ground_truth(_x, cloud_data["model"], nelder_coeffs)
    _y_robust = ground_truth(_x, cloud_data["model"], robust_coeffs)

    _mask = cloud_data["outlier_mask"]

    _fig, _ax = plt.subplots(figsize=(9, 6))
    _ax.scatter(
        cloud_data["x"][~_mask],
        cloud_data["y"][~_mask],
        s=20,
        label="Measurements",
    )
    _ax.scatter(
        cloud_data["x"][_mask],
        cloud_data["y"][_mask],
        marker="x",
        s=40,
        label="Outliers",
    )

    _ax.plot(_x, _y_true, label="Ground truth")
    _ax.plot(_x, _y_lstsq, label="Least squares")
    _ax.plot(_x, _y_nelder, label="Nelder-Mead")
    _ax.plot(_x, _y_robust, label="Robust")

    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.grid()
    _ax.legend()
    _fig
    return


@app.cell
def _():
    import time
    import tracemalloc

    return time, tracemalloc


@app.cell
def _(np, solve_lstsq, solve_nelder_mead, solve_robust, time, tracemalloc):
    def run_lstsq(x, y, model):
        coeffs = solve_lstsq(x, y, model)
        return coeffs, None, None

    def run_nelder_mead(x, y, model):
        result = solve_nelder_mead(x, y, model)
        return result.x, result.nit, result.nfev

    def run_robust(x, y, model):
        result = solve_robust(x, y, model)
        return result.x, None, result.nfev

    def evaluate_solver(name, solver, data, repeats=20):
        x = data["x"]
        y = data["y"]
        y_true = data["y_true"]
        true_coeffs = data["coeffs"]
        model = data["model"]
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            coeffs, iterations, function_calls = solver(x, y, model)
            times.append(time.perf_counter() - start)
        tracemalloc.start()
        coeffs, iterations, function_calls = solver(x, y, model)
        _, peak_memory = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        y_pred = ground_truth(x, model, coeffs)
        coeff_error = np.linalg.norm(coeffs - true_coeffs)
        mse = np.mean((y_pred - y_true)**2)
        return {
            "method": name,
            "time_ms": np.median(times)*1000,
            "iterations": iterations,
            "function_calls": function_calls,
            "coeff_error": coeff_error,
            "mse": mse,
            "memory_kb": peak_memory/1024,
        }

    return evaluate_solver, run_lstsq, run_nelder_mead, run_robust


@app.cell
def _(cloud_data, evaluate_solver, mo, run_lstsq, run_nelder_mead, run_robust):
    results = [
        evaluate_solver("Least squares", run_lstsq, cloud_data),
        evaluate_solver("Nelder-Mead", run_nelder_mead, cloud_data),
        evaluate_solver("Robust least squares", run_robust, cloud_data),
    ]

    mo.ui.table(results)
    return


if __name__ == "__main__":
    app.run()
