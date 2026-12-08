import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Одномерная оптимизация

    Рассматривается задача поиска минимума функции одной переменной

    \[
    \min_{x \in [a,b]} f(x).
    \]

    Будем считать, что функция унимодальна на рассматриваемом отрезке.

    Рассмотрим два метода:
    - метод дихотомии;
    - метод золотого сечения.
    """)
    return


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
def f(x):
    return (x - 2) ** 2 + 1


@app.cell
def _(np):
    x = np.linspace(-2, 6, 500)
    y = f(x)
    return x, y


@app.cell
def _(plt, x, y):
    fig, ax = plt.subplots()

    ax.plot(x, y)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("Тестовая функция")
    ax.grid()

    fig
    return


@app.function
def dichotomy(f, a, b, eps=1e-5):
    delta = eps / 4
    iterations = 0
    history = []

    while b - a > eps:
        history.append((a, b))

        mid = (a + b) / 2
        x1 = mid - delta
        x2 = mid + delta

        if f(x1) < f(x2):
            b = x2
        else:
            a = x1

        iterations += 1

    history.append((a, b))

    return (a + b) / 2, iterations, history


@app.cell
def _():
    x_min_dichotomy, iterations_dichotomy, history_dichotomy = dichotomy(
        f, -2, 6
    )

    x_min_dichotomy, f(x_min_dichotomy), iterations_dichotomy
    return (x_min_dichotomy,)


@app.cell
def _(np):
    def golden_section(f, a, b, eps=1e-5):
        ratio = (np.sqrt(5) - 1) / 2

        x1 = b - ratio * (b - a)
        x2 = a + ratio * (b - a)

        f1 = f(x1)
        f2 = f(x2)

        iterations = 0
        history = []

        while b - a > eps:
            history.append((a, b))

            if f1 < f2:
                b = x2
                x2 = x1
                f2 = f1

                x1 = b - ratio * (b - a)
                f1 = f(x1)
            else:
                a = x1
                x1 = x2
                f1 = f2

                x2 = a + ratio * (b - a)
                f2 = f(x2)

            iterations += 1

        history.append((a, b))

        return (a + b) / 2, iterations, history

    return (golden_section,)


@app.cell
def _(golden_section):
    x_min_golden, iterations_golden, history_golden = golden_section(
        f, -2, 6
    )

    x_min_golden, f(x_min_golden), iterations_golden
    return (x_min_golden,)


@app.cell
def _(np, plt, x_min_dichotomy, x_min_golden):
    _x = np.linspace(-2, 6, 500)
    _y = f(_x)

    _fig, _ax = plt.subplots()

    _ax.plot(_x, _y, label="f(x)")
    _ax.scatter(
        [x_min_dichotomy],
        [f(x_min_dichotomy)],
        label="Dichotomy",
    )
    _ax.scatter(
        [x_min_golden],
        [f(x_min_golden)],
        label="Golden section",
    )

    _ax.set_xlabel("x")
    _ax.set_ylabel("f(x)")
    _ax.set_title("Function and estimated minima")
    _ax.grid()
    _ax.legend()

    _fig
    return


if __name__ == "__main__":
    app.run()
