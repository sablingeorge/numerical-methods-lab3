from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
COLORS = {"setosa": "#1769aa", "versicolor": "#b44b15", "virginica": "#39803c"}


def save_png(fig, output, name):
    fig.savefig(Path(output) / "figures" / (name + ".png"), dpi=220, facecolor="white")
    plt.close(fig)


def save_html(fig, output, name):
    fig.update_layout(template="plotly_white", font={"family": "Arial", "size": 14}, height=510)
    fig.write_html(
        Path(output) / "html" / (name + ".html"),
        include_plotlyjs=True,
        full_html=True,
        auto_open=False,
    )


def ecdf(values):
    x, counts = np.unique(np.asarray(values), return_counts=True)
    y = np.cumsum(counts) / counts.sum()
    return x, y


def ecdf_points(values, limits):
    x, y = ecdf(values)
    return np.r_[limits[0], x, limits[1]], np.r_[0, y, 1]


def plot_synthetic(samples, output):
    edges = np.linspace(samples.to_numpy().min(), samples.to_numpy().max(), 21)
    fig, axes = plt.subplots(
        1, 3, figsize=(11.4, 3.5), sharex=True, sharey=True, layout="constrained"
    )
    interactive = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=["A", "B", "C"])
    for i, (name, ax) in enumerate(zip(samples, axes), 1):
        x = samples[name].to_numpy()
        mean, median = x.mean(), np.median(x)
        counts, _ = np.histogram(x, edges)
        ax.hist(x, bins=edges, color="0.85", edgecolor="black", linewidth=0.6)
        ax.axvline(mean, color="#1769aa", linewidth=2, label=f"Среднее {mean:.4f}")
        ax.axvline(median, color="#b44b15", linestyle="--", label=f"Медиана {median:.4f}")
        ax.set(title=name, xlabel="Значение (безразмерное)")
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False)
        interactive.add_trace(
            go.Bar(
                x=(edges[:-1] + edges[1:]) / 2,
                y=counts,
                width=np.diff(edges),
                marker={"color": "lightgray", "line": {"color": "black", "width": 1}},
                showlegend=False,
                hovertemplate="Центр интервала: %{x:.3f}<br>Число: %{y}<extra></extra>",
            ),
            row=1,
            col=i,
        )
        interactive.add_vline(x=mean, line_color="#1769aa", row=1, col=i, line_width=3)
        interactive.add_vline(x=median, line_color="#b44b15", line_dash="dash", row=1, col=i)
        interactive.layout.annotations[i - 1].text = (
            f"{name}<br>"
            f"<span style='color:#1769aa'>Среднее {mean:.4f}</span><br>"
            f"<span style='color:#b44b15'>Медиана {median:.4f}</span>"
        )
        interactive.update_xaxes(
            title_text="Значение (безразмерное)", range=[edges[0], edges[-1]], row=1, col=i
        )
    axes[0].set_ylabel("Число наблюдений")
    fig.suptitle("Гистограммы A, B и C (20 общих интервалов)")
    interactive.update_yaxes(title_text="Число наблюдений", row=1, col=1)
    interactive.update_layout(
        title="Гистограммы A, B и C (20 интервалов)", margin={"t": 140}, bargap=0
    )
    save_png(fig, output, "01_histograms")
    save_html(interactive, output, "01_histograms")


def plot_bins(samples, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3), sharex=True, layout="constrained")
    x = samples["C"].to_numpy()
    for bins, ax in zip([5, 15, 40], axes):
        ax.hist(
            x,
            bins=np.linspace(x.min(), x.max(), bins + 1),
            color="0.85",
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set(
            title=f"{bins} интервалов", xlabel="Значение (безразмерное)", ylabel="Число наблюдений"
        )
    fig.suptitle("Влияние числа интервалов на гистограмму C")
    save_png(fig, output, "02_bins")


def plot_iris(iris, output):
    names = list(COLORS)
    counts = [int((iris["species"] == name).sum()) for name in names]
    fig, ax = plt.subplots(figsize=(7.8, 3.5), layout="constrained")
    bars = ax.bar(names, counts, color="0.85", edgecolor="black")
    ax.bar_label(bars, labels=[f"{n} ({n / len(iris):.1%})" for n in counts], padding=4)
    ax.set(
        title="Число растений каждого вида в Iris",
        xlabel="Вид ириса",
        ylabel="Число растений",
        ylim=(0, 60),
    )
    save_png(fig, output, "03_species")
    groups = [iris.loc[iris["species"] == name, "petal_length"].to_numpy() for name in names]
    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
    ax.boxplot(
        groups,
        tick_labels=names,
        whis=1.5,
        patch_artist=True,
        boxprops={"facecolor": "0.9"},
        medianprops={"color": "black", "linewidth": 1.6},
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "none"},
    )
    ax.set(title="Длина лепестка по видам ирисов", xlabel="Вид ириса", ylabel="Длина лепестка (см)")
    save_png(fig, output, "04_boxplot")
    fig, ax = plt.subplots(figsize=(7.8, 4), layout="constrained")
    interactive = go.Figure()
    for name, marker in zip(names, ["o", "s", "^"]):
        group = iris[iris["species"] == name]
        ax.scatter(
            group["petal_length"],
            group["petal_width"],
            color=COLORS[name],
            marker=marker,
            label=name,
            s=28,
            alpha=0.8,
        )
        interactive.add_trace(
            go.Scatter(
                x=group["petal_length"],
                y=group["petal_width"],
                mode="markers",
                name=name,
                marker={
                    "color": COLORS[name],
                    "symbol": {"o": "circle", "s": "square", "^": "triangle-up"}[marker],
                    "size": 9,
                    "opacity": 0.8,
                },
                hovertemplate="Длина: %{x} см<br>Ширина: %{y} см<extra>%{fullData.name}</extra>",
            )
        )
    ax.set(
        title="Связь длины и ширины лепестка у ирисов",
        xlabel="Длина лепестка (см)",
        ylabel="Ширина лепестка (см)",
    )
    ax.legend()
    interactive.update_layout(
        title="Связь длины и ширины лепестка у ирисов",
        xaxis_title="Длина лепестка (см)",
        yaxis_title="Ширина лепестка (см)",
        legend_title="Вид",
    )
    save_png(fig, output, "05_scatter")
    save_html(interactive, output, "05_scatter")


def plot_correlation(iris, output):
    corr = iris[FEATURES].corr()
    labels = ["Длина чашелистика", "Ширина чашелистика", "Длина лепестка", "Ширина лепестка"]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(4), labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(4), labels, fontsize=9)
    ax.set(
        title="Корреляции Пирсона между измерениями",
        xlabel="Числовой признак",
        ylabel="Числовой признак",
    )
    for i in range(4):
        for j in range(4):
            value = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.6 else "black",
            )
    fig.colorbar(image, ax=ax, label="Коэффициент корреляции r (безразмерный)")
    save_png(fig, output, "06_correlation")
    interactive = go.Figure(
        go.Heatmap(
            z=corr.to_numpy(),
            x=FEATURES,
            y=FEATURES,
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            texttemplate="%{z:.2f}",
            colorbar={"title": "r"},
            hovertemplate="%{y} / %{x}<br>r = %{z:.4f}<extra></extra>",
        )
    )
    interactive.update_layout(
        title="Корреляции Пирсона (безразмерные)",
        xaxis_title="Числовой признак",
        yaxis_title="Числовой признак",
        margin={"l": 120, "r": 70, "b": 100, "t": 70},
    )
    interactive.update_yaxes(autorange="reversed", automargin=True)
    save_html(interactive, output, "06_correlation")


def plot_ecdf(samples, iris, output):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    lo, hi = samples.to_numpy().min() - 0.2, samples.to_numpy().max() + 0.2
    for name, style, color in zip(samples, ["-", "--", "-."], COLORS.values()):
        values = samples[name].to_numpy()
        x, y = ecdf_points(values, (lo, hi))
        median = np.median(values)
        ax.step(
            x, y, where="post", color=color, linestyle=style, label=f"{name}, медиана {median:.4f}"
        )
        ax.vlines(
            median, 0, (values <= median).mean(), color=color, linestyles=style, linewidth=0.8
        )
        ax.plot(median, (values <= median).mean(), "o", color=color, markersize=4)
    ax.axhline(0.5, color="0.65", linestyle=":")
    ax.set(
        title="Эмпирические функции распределения A, B и C",
        xlabel="Значение (безразмерное)",
        ylabel="Накопленная доля наблюдений",
        ylim=(-0.02, 1.02),
        xlim=(lo, hi),
    )
    ax.legend(fontsize=9, loc="upper left")
    save_png(fig, output, "07_ecdf_synthetic")
    fig, ax = plt.subplots(figsize=(8.8, 4.5), layout="constrained")
    for name, style in zip(COLORS, ["-", "--", "-."]):
        color = COLORS[name]
        values = iris.loc[iris["species"] == name, "petal_length"].to_numpy()
        x, y = ecdf_points(values, (0.7, 7.1))
        median = np.median(values)
        ax.step(
            x,
            y,
            where="post",
            color=color,
            linestyle=style,
            label=f"{name}, медиана {median:.2f} см",
        )
        ax.vlines(
            median, 0, (values <= median).mean(), color=color, linestyles=style, linewidth=0.8
        )
        ax.plot(median, (values <= median).mean(), "o", color=color, markersize=4)
    ax.axhline(0.5, color="0.65", linestyle=":")
    ax.axvline(4, color="0.4", linestyle=":", linewidth=1.1)
    ax.set(
        title="Распределение длины лепестка по видам ирисов",
        xlabel="Длина лепестка (см)",
        ylabel="Накопленная доля внутри вида",
        ylim=(-0.02, 1.02),
        xlim=(0.7, 7.1),
    )
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    save_png(fig, output, "08_ecdf_iris")


def plot_bootstrap(iris, boot, output):
    original = iris.loc[iris["species"] == "versicolor", "petal_length"].to_numpy()
    lo, hi = (
        min(boot["mean"].min(), boot["median"].min()),
        max(boot["mean"].max(), boot["median"].max()),
    )
    edges = np.linspace(lo - 0.01, hi + 0.01, 26)
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, name, label, value in zip(
        axes, ["mean", "median"], ["Средние", "Медианы"], [original.mean(), np.median(original)]
    ):
        ax.hist(boot[name], bins=edges, color="0.85", edgecolor="black", linewidth=0.6)
        ax.axvline(value, color="black", linestyle="--", label=f"Исходное значение {value:.3f}")
        ax.set(title=label, xlabel="Длина лепестка (см)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Число бутстреп-выборок")
    fig.suptitle("1000 повторных выборок по 50 растений versicolor")
    save_png(fig, output, "09_bootstrap")


def build_plots(samples, iris, boot, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    plot_synthetic(samples, output)
    plot_bins(samples, output)
    plot_iris(iris, output)
    plot_correlation(iris, output)
    plot_ecdf(samples, iris, output)
    plot_bootstrap(iris, boot, output)
