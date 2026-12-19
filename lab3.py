import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_iris


FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SEED = 67


def prepare_data(rng):
    samples = pd.DataFrame({
        "A": rng.normal(0, 1, 1000),
        "B": rng.uniform(-3, 3, 1000),
        "C": np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)]),
    })
    mixed = samples["C"].to_numpy(copy=True)
    rng.shuffle(mixed)
    samples["C"] = mixed
    bunch = load_iris(as_frame=True)
    iris = bunch.data.copy()
    iris.columns = FEATURES
    iris["species"] = [str(bunch.target_names[i]) for i in bunch.target]
    return samples, iris


def describe(values):
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    q25, q75 = np.quantile(x, [0.25, 0.75], method="linear")
    return {
        "n": int(len(x)), "min": float(x.min()), "max": float(x.max()),
        "mean": float(x.mean()), "median": float(np.median(x)),
        "std": float(x.std(ddof=1)), "q25": float(q25), "q75": float(q75),
        "range": float(np.ptp(x)), "iqr": float(q75 - q25),
    }


def ecdf(values):
    x, counts = np.unique(np.asarray(values, dtype=float), return_counts=True)
    return x, np.cumsum(counts) / counts.sum()


def box_summary(values):
    x = np.asarray(values, dtype=float)
    q25, med, q75 = np.quantile(x, [0.25, 0.5, 0.75], method="linear")
    width = q75 - q25
    lower, upper = q25 - 1.5 * width, q75 + 1.5 * width
    return {
        "q25": float(q25), "median": float(med), "q75": float(q75),
        "iqr": float(width), "lower_fence": float(lower), "upper_fence": float(upper),
        "lower_whisker": float(x[x >= lower].min()),
        "upper_whisker": float(x[x <= upper].max()),
        "outliers": sorted(x[(x < lower) | (x > upper)].tolist()),
    }


def bootstrap(values, rng, repetitions=1000):
    x = np.asarray(values, dtype=float)
    rows = []
    for i in range(repetitions):
        sample = rng.choice(x, size=len(x), replace=True)
        rows.append({"replicate": i + 1, "mean": sample.mean(), "median": np.median(sample)})
    return pd.DataFrame(rows)


def analyze(samples, iris, boot):
    synthetic = {name: describe(samples[name]) for name in samples}
    numeric = {name: describe(iris[name]) for name in FEATURES}
    grouped = {name: describe(group["petal_length"]) for name, group in iris.groupby("species", sort=False)}
    correlation = iris[FEATURES].corr(method="pearson")
    pairs = [(a, b) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]]
    a, b = max(pairs, key=lambda pair: abs(correlation.loc[pair[0], pair[1]]))
    rates = {}
    medians = {}
    for name, group in iris.groupby("species", sort=False):
        x = group["petal_length"].to_numpy()
        count = int((x <= 4).sum())
        rates[name] = {"count": count, "n": len(x), "share": count / len(x)}
        median = float(np.median(x))
        medians[name] = {"median": median, "left": float((x < median).mean()), "at": float((x <= median).mean())}
    ordered = np.sort(samples["A"].to_numpy())
    return {
        "seed": SEED, "generator": "numpy.random.default_rng / PCG64",
        "random_order": "A, B, C left group, C right group, shuffle C, bootstrap versicolor",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "iris_shape": list(iris.shape),
        "iris_dtypes": {name: str(dtype) for name, dtype in iris.dtypes.items()},
        "iris_missing": {name: int(n) for name, n in iris.isna().sum().items()},
        "species_counts": {name: int(n) for name, n in iris["species"].value_counts(sort=False).items()},
        "synthetic": synthetic, "iris": numeric, "petal_by_species": grouped,
        "A_sorted_first": ordered[:5].tolist(), "A_sorted_last": ordered[-5:].tolist(),
        "largest_synthetic_std": max(synthetic, key=lambda name: synthetic[name]["std"]),
        "largest_iris_iqr": max(numeric, key=lambda name: numeric[name]["iqr"]),
        "correlation": correlation.to_dict(),
        "strongest_pair": {"features": [a, b], "r": float(correlation.loc[a, b])},
        "petal_le4": rates, "ecdf_medians_iris": medians,
        "boxplots": {name: box_summary(group["petal_length"]) for name, group in iris.groupby("species", sort=False)},
        "bootstrap": {
            "species": "versicolor", "n": grouped["versicolor"]["n"], "repetitions": len(boot),
            "original_mean": grouped["versicolor"]["mean"],
            "original_median": grouped["versicolor"]["median"],
            "means": describe(boot["mean"]), "medians": describe(boot["median"]),
            "std_ratio_median_to_mean": float(boot["median"].std(ddof=1) / boot["mean"].std(ddof=1)),
        },
    }


def run(output):
    output = Path(output)
    for name in ["data", "tables", "figures", "html"]:
        (output / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    samples, iris = prepare_data(rng)
    values = iris.loc[iris["species"] == "versicolor", "petal_length"]
    boot = bootstrap(values, rng)
    results = analyze(samples, iris, boot)
    samples.to_csv(output / "data/synthetic.csv", index=False)
    iris.to_csv(output / "data/iris.csv", index=False)
    boot.to_csv(output / "data/bootstrap.csv", index=False)
    for key in ["synthetic", "iris", "petal_by_species", "boxplots"]:
        pd.DataFrame.from_dict(results[key], orient="index").rename_axis("sample").to_csv(output / "tables" / (key + ".csv"))
    iris[FEATURES].corr().to_csv(output / "tables/correlation.csv")
    np.savetxt(output / "data/A_sorted.csv", np.sort(samples["A"]), delimiter=",", header="A_sorted", comments="")
    (output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    from plots import build_plots
    build_plots(samples, iris, boot, output)
    print(iris.head().to_string(index=False))
    print("\nРазмер Iris:", iris.shape)
    print("\nТипы:\n", iris.dtypes.to_string())
    print("\nПропуски:\n", iris.isna().sum().to_string())
    print("\nЧисло растений:\n", iris["species"].value_counts().to_string())
    print("\nСтатистики синтетических выборок:\n", pd.DataFrame(results["synthetic"]).T.to_string())
    print("\nСтатистики Iris:\n", pd.DataFrame(results["iris"]).T.to_string())
    print("\nДлина лепестка по видам:\n", pd.DataFrame(results["petal_by_species"]).T.to_string())
    print("\nПервые пять A:", results["A_sorted_first"])
    print("Последние пять A:", results["A_sorted_last"])
    print("Наибольшее стандартное отклонение:", results["largest_synthetic_std"])
    print("Наибольший IQR в Iris:", results["largest_iris_iqr"])
    print("Наиболее сильная корреляция:", results["strongest_pair"])
    print("Доля с длиной лепестка <= 4 см:", results["petal_le4"])
    print("Бутстреп: стандартное отклонение средних", results["bootstrap"]["means"]["std"])
    print("Бутстреп: стандартное отклонение медиан", results["bootstrap"]["medians"]["std"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    run(parser.parse_args().output)
