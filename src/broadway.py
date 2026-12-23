"""Shared functions for the Broadway closing project.

Every notebook imports from this module so that cleaning, run construction,
features, samples, clustering and the logistic regression set-up are defined
once (Requirement 4.9).

AI-generated code (Requirement 6.6): written by Claude (Anthropic) at my request,
"write the shared module that cleans the weekly grosses, splits titles into runs,
builds the first-four-week features and defines the samples and the train/test
split, so that every notebook uses the same definitions". Reviewed and run by me;
see the appendix of the paper.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"

SOURCE = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
          "master/data/2020/2020-04-28/")
RAW_FILES = ["grosses.csv", "cpi.csv", "synopses.csv"]

# Project-wide choices, explained in the paper (Section 5).
GAP_NEW_RUN = 8          # a gap of more than 8 weeks starts a new run (revival or return)
FEATURE_WEEKS = 4        # features use the first 4 weeks of a run only
MIN_WEEKS = FEATURE_WEEKS + 1
HORIZON = 26             # target: the run closes within 26 weeks
LONG_HORIZON = 52        # robustness check
CAP_WEEKS = 260          # run length is top-coded at 5 years for the regression
SPLIT_DATE = "2010-01-01"  # runs opening before this date train the models, later ones test them
SEED = 42

FEATURES = [
    "cap_mean", "cap_change", "log_real_gross", "gross_growth",
    "log_real_price", "log_seats", "preview_weeks", "perf_per_week",
    "revival", "holiday_open", "open_year",
]
FEATURES_NO_YEAR = [f for f in FEATURES if f != "open_year"]
ROLLING_CUTS = [2005, 2008, 2010, 2012]   # rolling-origin check: train before the cut, test on the next 5 years
FEATURE_LABELS = {
    "cap_mean": "Average capacity (weeks 1-4)",
    "cap_change": "Change in capacity, week 4 minus week 1",
    "log_real_gross": "Log average real weekly gross",
    "gross_growth": "Log growth of real gross, week 1 to 4",
    "log_real_price": "Log average real ticket price (USD 2020)",
    "log_seats": "Log theatre size (seats)",
    "preview_weeks": "Weeks of previews among weeks 1-4",
    "perf_per_week": "Performances and previews per week",
    "revival": "Return of a title already seen since 1985",
    "holiday_open": "Opens in November or December",
    "open_year": "Opening year",
    "gross_to_potential": "Gross as share of potential gross",
}


def load_raw():
    """Read the raw files saved by notebook 01."""
    grosses = pd.read_csv(RAW / "grosses.csv", parse_dates=["week_ending"])
    cpi = pd.read_csv(RAW / "cpi.csv", parse_dates=["year_month"])
    return grosses, cpi


def clean_weeks(grosses, cpi):
    """Clean the weekly panel and return it with a log of what was changed."""
    g = grosses.copy()
    log = {"raw_rows": len(g)}

    # 1. Dark weeks: no performance and no preview.
    dark = (g.performances + g.previews) == 0
    log["dark_weeks_dropped"] = int(dark.sum())
    g = g[~dark].copy()

    # 2. Weeks with shows played but zero gross or zero seats sold are recording errors.
    bad = (g.weekly_gross == 0) | (g.seats_sold == 0)
    log["zero_gross_or_seats_set_missing"] = int(bad.sum())
    g.loc[bad, ["weekly_gross", "seats_sold", "avg_ticket_price", "pct_capacity"]] = np.nan

    # 3. Impossible values.
    g.loc[g.avg_ticket_price == 0, "avg_ticket_price"] = np.nan
    over = g.pct_capacity > 1.1
    log["capacity_above_110pct_set_missing"] = int(over.sum())
    g.loc[over, "pct_capacity"] = np.nan
    zero_seats = g.seats_in_theatre == 0
    log["zero_theatre_size_imputed"] = int(zero_seats.sum())
    g.loc[zero_seats, "seats_in_theatre"] = np.nan
    g["seats_in_theatre"] = g.groupby("theatre").seats_in_theatre.transform(
        lambda s: s.fillna(s.median()))

    # 4. Potential gross is not reported before 1997: keep it missing, never impute it.
    g.loc[g.potential_gross == 0, "potential_gross"] = np.nan

    # 5. Deflate money to constant 2020 dollars with the monthly CPI.
    cpi = cpi.assign(ym=cpi.year_month.dt.to_period("M"))[["ym", "cpi"]]
    g["ym"] = g.week_ending.dt.to_period("M")
    g = g.merge(cpi, on="ym", how="left")
    g["cpi"] = g.cpi.ffill()
    base = cpi.cpi.iloc[-1]
    g["real_gross"] = g.weekly_gross * base / g.cpi
    g["real_potential"] = g.potential_gross * base / g.cpi
    g["real_price"] = g.avg_ticket_price * base / g.cpi
    g = g.drop(columns=["ym"])
    log["clean_rows"] = len(g)
    return g.sort_values(["show", "week_ending"]).reset_index(drop=True), log


def build_runs(weeks):
    """Split each title into runs: a gap of more than GAP_NEW_RUN weeks starts a new run."""
    w = weeks.copy()
    gap = w.groupby("show").week_ending.diff().dt.days / 7
    w["run_no"] = (gap > GAP_NEW_RUN).groupby(w.show).cumsum() + 1
    w["run_id"] = w.show + " #" + w.run_no.astype(str)
    w["week_of_run"] = ((w.week_ending - w.groupby("run_id").week_ending.transform("min"))
                        .dt.days // 7 + 1)

    first_week, last_week = weeks.week_ending.min(), weeks.week_ending.max()
    runs = w.groupby("run_id").agg(
        show=("show", "first"), run_no=("run_no", "first"),
        start=("week_ending", "min"), end=("week_ending", "max"),
        weeks_played=("week_ending", "nunique"), theatre=("theatre", "first"))
    runs["length_weeks"] = (runs.end - runs.start).dt.days // 7 + 1
    runs["left_censored"] = runs.start == first_week
    runs["right_censored"] = runs.end == last_week
    # A title already seen in an earlier run since 1985.
    runs["revival"] = (runs.run_no > 1).astype(int)
    return w, runs


def build_features(weeks_with_runs, runs, n_weeks=FEATURE_WEEKS):
    """Features from the first `n_weeks` weeks of each run (default 4), and the targets."""
    w = weeks_with_runs[weeks_with_runs.week_of_run <= n_weeks]
    grp = w.groupby("run_id")

    def first_last(col):
        s = w.sort_values("week_of_run").groupby("run_id")[col]
        return s.first(), s.last()

    cap_first, cap_last = first_last("pct_capacity")
    gross_first, gross_last = first_last("real_gross")
    f = pd.DataFrame({
        "cap_mean": grp.pct_capacity.mean(),
        "cap_change": cap_last - cap_first,
        "log_real_gross": np.log(grp.real_gross.mean()),
        "gross_growth": np.log(gross_last / gross_first),
        "log_real_price": np.log(grp.real_price.mean()),
        "log_seats": np.log(grp.seats_in_theatre.median()),
        "preview_weeks": grp.apply(lambda d: int(((d.previews > 0) & (d.performances == 0)).sum()),
                                   include_groups=False),
        "perf_per_week": grp.apply(lambda d: (d.performances + d.previews).mean(),
                                   include_groups=False),
        "gross_to_potential": grp.real_gross.sum() / grp.real_potential.sum(min_count=1),
    })
    data = runs.join(f, how="inner").dropna(subset=["cap_mean", "log_real_gross"])
    data["holiday_open"] = data.start.dt.month.isin([11, 12]).astype(int)
    data["open_year"] = data.start.dt.year
    data["closes_26w"] = (data.length_weeks <= HORIZON).astype(int)
    data["closes_52w"] = (data.length_weeks <= LONG_HORIZON).astype(int)
    data["log_length_capped"] = np.log(data.length_weeks.clip(upper=CAP_WEEKS))
    return data


def classification_sample(data, horizon=HORIZON):
    """Runs whose opening is observed and whose outcome at `horizon` weeks is known."""
    last = data.end.max()
    cutoff = last - pd.Timedelta(weeks=horizon)
    keep = (~data.left_censored) & (data.start <= cutoff) & (data.length_weeks >= MIN_WEEKS)
    return data[keep].copy()


def regression_sample(data):
    """Runs whose length is known up to the 5-year cap."""
    last = data.end.max()
    cutoff = last - pd.Timedelta(weeks=CAP_WEEKS)
    keep = (~data.left_censored) & (data.start <= cutoff) & (data.length_weeks >= MIN_WEEKS)
    return data[keep].copy()


def time_split(df):
    """Train on runs opening before SPLIT_DATE, test on later ones."""
    train = df[df.start < SPLIT_DATE]
    test = df[df.start >= SPLIT_DATE]
    return train, test


# ---------------------------------------------------------------------------
# Clustering of the first four weeks (notebooks 04 and 08)

CLUSTER_ORDER = ["Strong start", "Building", "Weak start"]


def early_trajectories(weeks_with_runs, index):
    """Capacity in weeks 1-4 and log change of real gross in weeks 3 and 4 relative to week 2."""
    early = weeks_with_runs[weeks_with_runs.week_of_run <= FEATURE_WEEKS].pivot_table(
        index="run_id", columns="week_of_run", values=["pct_capacity", "real_gross"])
    cap = early["pct_capacity"].add_prefix("cap_w")
    shape = (np.log(early["real_gross"][[3, 4]].div(early["real_gross"][2], axis=0))
             .add_prefix("gross_w").add_suffix("_vs_w2"))
    return pd.concat([cap, shape], axis=1).reindex(index)


def fit_clusters(traj, train_index, k=3):
    """Fit k-means on the training runs; return a function that labels any runs.

    Missing cells are filled with the training mean. Clusters are named from their
    centres: rising gross = Building, highest week-1 capacity = Strong start, other = Weak start.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    fill = traj.loc[train_index].mean()
    scaler = StandardScaler().fit(traj.loc[train_index].fillna(fill))
    km = KMeans(k, n_init=20, random_state=SEED).fit(scaler.transform(traj.loc[train_index].fillna(fill)))
    centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=traj.columns)
    build = centres["gross_w4_vs_w2"].idxmax()
    strong = centres.drop(index=build)["cap_w1"].idxmax()
    names = {build: "Building", strong: "Strong start"}
    names.update({i: "Weak start" for i in range(k) if i not in names})

    def label(index):
        z = scaler.transform(traj.loc[index].fillna(fill))
        return pd.Series(km.predict(z), index=index).map(names)

    centres.index = [names[i] for i in range(k)]
    return label, centres, scaler, km


def survival_sample(data):
    """Runs whose opening is observed and that played at least five weeks; censored runs are kept."""
    keep = (~data.left_censored) & (data.length_weeks >= MIN_WEEKS)
    out = data[keep].copy()
    out["closed"] = (~out.right_censored).astype(int)
    return out


# ---------------------------------------------------------------------------
# Logistic regression set-up and scores (notebooks 03, 04, 06 and 08)

LOGIT_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1, 10]


def logit_search(weighted=True, scoring="roc_auc"):
    """Standardised logistic regression, penalty C chosen by 5-fold time-series CV.

    weighted=True uses balanced class weights (good for ranking, notebook 03);
    weighted=False keeps calibrated probabilities (notebook 08).
    The training rows must be sorted by opening date.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced" if weighted else None))
    return GridSearchCV(pipe, {"logisticregression__C": LOGIT_GRID},
                        cv=TimeSeriesSplit(n_splits=5), scoring=scoring)


def logit_fixed(C, weighted=True):
    """Standardised logistic regression with a given penalty C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, C=C, class_weight="balanced" if weighted else None))


def classification_scores(name, y, p):
    """AUC, balanced accuracy (threshold 0.5) and Brier score of predicted probabilities p."""
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

    return {"model": name, "n_test": len(y), "base_rate": round(float(y.mean()), 3),
            "auc": round(roc_auc_score(y, p), 3),
            "balanced_accuracy": round(balanced_accuracy_score(y, p > 0.5), 3),
            "brier": round(brier_score_loss(y, p), 3)}
