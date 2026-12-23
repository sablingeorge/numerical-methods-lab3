import json
from pathlib import Path

import numpy as np
import pandas as pd
from plots import FEATURES, build_plots
from sklearn.datasets import load_iris

SEED = 67


def prepare_data(rng):
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    left = rng.normal(-2, 0.5, 500)
    right = rng.normal(2, 0.5, 500)
    c = np.concatenate([left, right])
    rng.shuffle(c)
    samples = pd.DataFrame({"A": a, "B": b, "C": c})

    data = load_iris(as_frame=True)
    iris = data.data.copy()
    iris.columns = FEATURES
    iris["species"] = data.target_names[data.target]
    return samples, iris


def describe(values):
    x = values.dropna()
    q25 = x.quantile(0.25)
    q75 = x.quantile(0.75)
    return {
        "n": len(x),
        "min": x.min(),
        "max": x.max(),
        "mean": x.mean(),
        "median": x.median(),
        "std": x.std(ddof=1),
        "q25": q25,
        "q75": q75,
        "range": x.max() - x.min(),
        "iqr": q75 - q25,
    }


def box_summary(values):
    q25 = values.quantile(0.25)
    q75 = values.quantile(0.75)
    iqr = q75 - q25
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    inside = values.between(lower, upper)
    return {
        "lower_whisker": values[inside].min(),
        "upper_whisker": values[inside].max(),
        "outliers": sorted(values[~inside]),
    }


def bootstrap(values, rng):
    rows = []
    for i in range(1000):
        sample = rng.choice(values, size=len(values), replace=True)
        rows.append([i + 1, sample.mean(), np.median(sample)])
    return pd.DataFrame(rows, columns=["replicate", "mean", "median"])


def strongest_pair(correlation):
    best = 0
    pair = []
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            value = correlation.iloc[i, j]
            if abs(value) > abs(best):
                best = value
                pair = [FEATURES[i], FEATURES[j]]
    return {"features": pair, "r": best}


def run(output):
    for folder in ["data", "tables", "figures", "html"]:
        (output / folder).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    samples, iris = prepare_data(rng)
    samples.to_csv(output / "data/synthetic.csv", index=False)
    iris.to_csv(output / "data/iris.csv", index=False)
    print(iris.head())
    print("Размер таблицы", iris.shape)
    print(iris.dtypes)
    print("Пропуски", iris.isna().sum(), sep="\n")
    print(iris["species"].value_counts())

    synthetic = {}
    near_zero = {}
    for name in samples:
        synthetic[name] = describe(samples[name])
        near_zero[name] = int(samples[name].between(-0.5, 0.5).sum())

    numeric = {}
    for name in FEATURES:
        numeric[name] = describe(iris[name])

    groups = {}
    boxes = {}
    rates = {}
    medians = {}
    for name, group in iris.groupby("species"):
        x = group["petal_length"]
        groups[name] = describe(x)
        boxes[name] = box_summary(x)
        count = int((x <= 4).sum())
        rates[name] = {"count": count, "n": len(x), "share": count / len(x)}
        median = x.median()
        medians[name] = {
            "median": median,
            "left": (x < median).mean(),
            "at": (x <= median).mean(),
        }

    tables = {
        "synthetic": synthetic,
        "iris": numeric,
        "petal_by_species": groups,
        "boxplots": boxes,
    }
    for name, rows in tables.items():
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.to_csv(output / "tables" / (name + ".csv"), index_label="sample")
        print(name, table.round(4).to_string(), sep="\n")

    ordered = samples["A"].sort_values()
    ordered.to_csv(output / "data/A_sorted.csv", index=False)
    largest_std = pd.DataFrame(synthetic).loc["std"].idxmax()
    largest_iqr = pd.DataFrame(numeric).loc["iqr"].idxmax()
    print("Первые пять значений A", ordered.head().tolist())
    print("Последние пять значений A", ordered.tail().tolist())
    print("Наибольшее стандартное отклонение у", largest_std)
    print("Наибольший IQR у", largest_iqr)
    print("Число значений от -0.5 до 0.5", near_zero)
    print("Длина лепестка до 4 см включительно", rates)

    correlation = iris[FEATURES].corr(method="pearson")
    correlation.to_csv(output / "tables/correlation.csv")
    pair = strongest_pair(correlation)
    print("Самая сильная связь", pair)

    values = iris.loc[iris["species"] == "versicolor", "petal_length"]
    boot = bootstrap(values, rng)
    boot.to_csv(output / "data/bootstrap.csv", index=False)
    print("Исходные среднее и медиана", values.mean(), values.median())
    print("Разброс средних и медиан", boot["mean"].std(), boot["median"].std())

    results = {
        "seed": SEED,
        "iris_dtypes": iris.dtypes.astype(str).to_dict(),
        "synthetic": synthetic,
        "near_zero": near_zero,
        "iris": numeric,
        "A_sorted_first": ordered.head().tolist(),
        "A_sorted_last": ordered.tail().tolist(),
        "largest_synthetic_std": largest_std,
        "largest_iris_iqr": largest_iqr,
        "petal_by_species": groups,
        "petal_le4": rates,
        "ecdf_medians_iris": medians,
        "correlation": correlation.to_dict(),
        "strongest_pair": pair,
        "bootstrap": {
            "original_mean": values.mean(),
            "original_median": values.median(),
            "means": describe(boot["mean"]),
            "medians": describe(boot["median"]),
        },
    }
    with open(output / "results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    build_plots(samples, iris, boot, output)


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
