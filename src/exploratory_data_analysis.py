"""Reproduce the encounter-level exploratory analysis in notebook 02."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency


target_col = "readmitted"
target_labels = {0: "NO", 1: "<30", 2: ">30"}
target_order = list(target_labels.values())
target_colors = ["#55A868", "#DD8452", "#4C72B0"]
metadata_cols = ["patient_nbr", "encounter_id"]

num_cols = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "oral_med_count",
    "total_changes",
    "total_visits",
    "total_procedures",
    "medication_complexity",
]

demographic_cols = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "weight",
    "payer_code",
]

clinical_diag_cols = ["medical_specialty", "diag_1", "diag_2", "diag_3"]

medication_cols = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
    "citoglipton",
    "examide",
]

lab_treatment_cols = [
    "change",
    "diabetesMed",
    "a1c_measured",
    "glu_measured",
    "a1c_level",
    "glu_level",
    "a1c_high",
    "glu_high",
    "A1Cresult",
    "max_glu_serum",
]

cat_cols = demographic_cols + clinical_diag_cols + medication_cols + lab_treatment_cols
cluster_size_label = "Eligible encounters per patient"


def save_figure(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def analyze_target_distribution(data, target_col, table_dir, figure_dir):
    """Export class counts, percentages and the encounter count plot."""
    counts = data[target_col].value_counts().reindex(target_labels, fill_value=0)
    counts = counts.rename(index=target_labels)
    percentages = counts.div(len(data)).mul(100)
    pd.DataFrame({"count": counts, "percentage": percentages}).to_csv(
        table_dir / "target_distribution.csv"
    )

    ax = counts.plot(kind="bar", figsize=(8, 5), color=target_colors)
    ax.set_title("Distribution of the target variable in the full cohort")
    ax.set_xlabel("Readmission classes")
    ax.set_ylabel("Number of encounters")
    plt.xticks(rotation=0)
    plt.tight_layout()
    save_figure(ax.figure, figure_dir / "target_distribution.png")


def summarize_cohort_targets(df):
    lowest_encounter_id = df.groupby("patient_nbr")["encounter_id"].transform("min")
    historical_mask = df["encounter_id"].eq(lowest_encounter_id)

    cohort_targets = {
        "Historical cohort": df.loc[historical_mask, target_col],
        "Full cohort": df[target_col],
        "Additional encounters": df.loc[~historical_mask, target_col],
    }
    cohort_sizes = pd.Series({name: len(target) for name, target in cohort_targets.items()})
    cohort_counts = pd.DataFrame(
        {
            name: target.value_counts().reindex(target_labels, fill_value=0)
            for name, target in cohort_targets.items()
        }
    ).T.rename(columns=target_labels)
    cohort_percentages = cohort_counts.div(cohort_sizes, axis=0).mul(100)
    return pd.concat(
        {
            "Encounter counts": cohort_counts.assign(Total=cohort_sizes),
            "Within-cohort (%)": cohort_percentages,
        },
        axis=1,
    )


def describe_repeated_encounters(df):
    # Sort by identifiers for display only. Their values do not establish chronology.
    sort_cols = ["patient_nbr", "encounter_id"]
    repeated_records = df[df.duplicated(subset=["patient_nbr"], keep=False)].sort_values(
        by=sort_cols
    )

    patient_totals = (
        repeated_records.groupby("patient_nbr")
        .size()
        .reset_index(name="total_encounters")
        .assign(additional_encounters=lambda x: x["total_encounters"] - 1)
        .sort_values(by="total_encounters", ascending=False)
        .reset_index(drop=True)
    )

    cols_to_check = [
        c for c in repeated_records.columns if c not in ["patient_nbr", "encounter_id"]
    ]
    n_repeated_patients = repeated_records["patient_nbr"].nunique()

    variation_summary = []
    for col in cols_to_check:
        patients_with_change = (
            repeated_records.groupby("patient_nbr")[col].nunique(dropna=False) > 1
        ).sum()
        pct_change = (patients_with_change / n_repeated_patients) * 100
        variation_summary.append(
            {
                "variable": col,
                "patients_with_change": patients_with_change,
                "pct_patients_changing": round(pct_change, 2),
            }
        )

    variation_df = (
        pd.DataFrame(variation_summary)
        .sort_values(by="pct_patients_changing", ascending=False)
        .reset_index(drop=True)
    )
    top_patient_id = patient_totals["patient_nbr"].iloc[0]
    top_patient_df = repeated_records[repeated_records["patient_nbr"] == top_patient_id]
    varying_cols = [
        c for c in top_patient_df.columns if top_patient_df[c].nunique(dropna=False) > 1
    ]

    return variation_df, top_patient_df[["patient_nbr"] + [c for c in varying_cols if c != "patient_nbr"]]


def summarize_cluster_sizes(df):
    encounters_per_patient = df.groupby("patient_nbr").size()
    cluster_size_by_encounter = df["patient_nbr"].map(encounters_per_patient)

    patients_by_size = (
        encounters_per_patient.value_counts().sort_index().rename_axis(cluster_size_label)
    )
    target_by_size = (
        pd.crosstab(cluster_size_by_encounter.rename(cluster_size_label), df[target_col])
        .reindex(columns=target_labels, fill_value=0)
        .rename(columns=target_labels)
    )
    encounters_by_size = target_by_size.sum(axis=1)
    cluster_summary = pd.DataFrame(
        {
            "Patients": patients_by_size,
            "Encounters": encounters_by_size,
        }
    )
    cluster_summary["Encounters (%)"] = cluster_summary["Encounters"].div(len(df)).mul(100)
    target_by_size_pct = target_by_size.div(encounters_by_size, axis=0).mul(100)

    # Pool the upper tail only for the two plots.
    band_edges = [0, 1, 2, 3, 4, 9, np.inf]
    band_labels = ["1", "2", "3", "4", "5–9", "10+"]
    patient_bands = pd.cut(encounters_per_patient, bins=band_edges, labels=band_labels)
    encounter_bands = pd.cut(cluster_size_by_encounter, bins=band_edges, labels=band_labels)
    patients_by_band = patient_bands.value_counts(sort=False)
    target_by_band = (
        pd.crosstab(encounter_bands, df[target_col])
        .reindex(columns=target_labels, fill_value=0)
        .rename(columns=target_labels)
    )
    band_percentages = target_by_band.div(target_by_band.sum(axis=1), axis=0).mul(100)
    target_summary = pd.concat(
        {
            "Encounter counts": target_by_size.assign(Total=encounters_by_size),
            "Within cluster size (%)": target_by_size_pct,
        },
        axis=1,
    )
    return cluster_summary, target_summary, patients_by_band, band_percentages


def describe_sample(data, num_cols, cat_cols, table_dir):
    """Export summary statistics and categorical frequencies."""
    print(f"Total encounters: {len(data):,}")
    data[num_cols].describe().T.to_csv(table_dir / "sample_numerical.csv")
    for col in cat_cols:
        counts = data[col].value_counts(dropna=False)
        percentages = counts.div(len(data)).mul(100)
        summary = pd.concat([counts, percentages], axis=1, keys=["count", "percentage"])
        summary.to_csv(table_dir / f"sample_categorical_{col}.csv")


def analyze_numerical_univariate(data, columns, figure_dir):
    """
    Generates histograms and boxplots for numerical variables to evaluate
    distributions and detect extreme values.
    """
    for col in columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        data[col].plot(
            kind="hist", bins=30, ax=axes[0], color="#4C72B0", edgecolor="black"
        )
        axes[0].set_title(f"Distribution of {col}")
        axes[0].set_xlabel(col)
        axes[0].set_ylabel("Frequency")

        data[col].plot(kind="box", ax=axes[1], vert=False)
        axes[1].set_title(f"Extreme values in {col}")
        axes[1].set_xlabel(col)

        plt.tight_layout()
        save_figure(fig, figure_dir / f"univariate_{col}.png")


def analyze_categorical_univariate(data, columns, figure_dir, threshold=0.03):
    """
    Creates bar charts for categorical variables and identifies categories
    that appear less than a specific frequency threshold.
    """
    for col in columns:
        counts = data[col].value_counts()
        proportions = data[col].value_counts(normalize=True)
        rare_cats = proportions[proportions < threshold].index.tolist()

        if col == "medical_specialty":
            plot_counts = counts.head(15).sort_values()
            ax = plot_counts.plot.barh(figsize=(10, 5.5), color="#55A868")
            ax.set_title(
                f"Distribution of {col} (top {len(plot_counts)} of {len(counts)} categories)"
            )
            ax.set_xlabel("Number of encounters")
            ax.set_ylabel("")
            ax.figure.tight_layout()
        else:
            ax = counts.plot.bar(figsize=(8, 4), color="#55A868", rot=45)
            ax.set_title(f"Distribution of {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Number of encounters")
        save_figure(ax.figure, figure_dir / f"univariate_{col}.png")

        if rare_cats:
            print(f"Low frequency categories in {col} are: {rare_cats}")
            print("\n")


def summarize_medication_states(df):
    medication_states = ["No", "Steady", "Change", "Up", "Down"]
    medication_rows = []
    for medication in medication_cols:
        recorded = df[medication]
        observed = recorded.notna()
        assert recorded[observed].isin(medication_states).all(), (
            f"Unexpected medication state in {medication}"
        )
        state_counts = recorded.value_counts().reindex(medication_states, fill_value=0)
        non_no = observed & recorded.ne("No")
        missing_count = int((~observed).sum())
        non_no_count = int(non_no.sum())
        non_no_patients = df.loc[non_no, "patient_nbr"].nunique()
        observed_categories = recorded.nunique(dropna=True)

        row = {"Medication": medication}
        for state, count in state_counts.items():
            row[f"{state} n"] = count
            row[f"{state} %"] = 100 * count / len(df)
        row.update(
            {
                "Non-No encounters n": non_no_count,
                "Non-No encounters %": 100 * non_no_count / len(df),
                "Non-No patients n": non_no_patients,
                "Observed categories n": observed_categories,
                "Missing n": missing_count,
                "Missing %": 100 * missing_count / len(df),
                "Constant among observed": observed_categories == 1,
            }
        )
        medication_rows.append(row)

    medication_summary = (
        pd.DataFrame(medication_rows)
        .sort_values(["Non-No encounters n", "Medication"])
        .set_index("Medication")
    )
    return medication_summary


def plot_categorical_vs_target(data, cat_col, target_col, label_mapping, target_order, figure_dir):
    """
    Plots side-by-side stacked bar charts showing both absolute counts and
    100% normalized proportions of target classes across a categorical predictor.
    """
    target_labels = data[target_col].map(label_mapping)
    ct_counts = (
        pd.crosstab(data[cat_col], target_labels)
        .reindex(columns=target_order)
        .fillna(0)
    )
    ct_pct = ct_counts.div(ct_counts.sum(axis=1), axis=0).mul(100)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    ct_counts.plot(
        kind="bar",
        stacked=True,
        ax=axes[0],
        color=target_colors,
        edgecolor="white",
        legend=False,
    )
    axes[0].set_title(f"Readmission counts by {cat_col}")
    axes[0].set_xlabel(cat_col)
    axes[0].set_ylabel("Number of encounters")
    axes[0].tick_params(axis="x", rotation=45)
    plt.setp(axes[0].get_xticklabels(), ha="right")

    totals = ct_counts.sum(axis=1)
    axes[0].set_ylim(0, totals.max() * 1.1)
    axes[0].bar_label(
        axes[0].containers[-1],
        labels=[f"{int(t)}" for t in totals],
        padding=3,
        fontsize=8,
    )

    ct_pct.plot(
        kind="bar", stacked=True, ax=axes[1], color=target_colors, edgecolor="white"
    )
    axes[1].set_title(f"Readmission proportions by {cat_col}")
    axes[1].set_xlabel(cat_col)
    axes[1].set_ylabel("Encounters within category (%)")
    axes[1].tick_params(axis="x", rotation=45)
    plt.setp(axes[1].get_xticklabels(), ha="right")
    axes[1].legend(title="Readmitted", bbox_to_anchor=(1.02, 1), loc="upper left")

    for container in axes[1].containers:
        labels = [f"{v:.1f}%" if v >= 4 else "" for v in container.datavalues]
        axes[1].bar_label(
            container,
            labels=labels,
            label_type="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )

    plt.tight_layout()
    save_figure(fig, figure_dir / f"readmission_by_category_{cat_col}.png")


def plot_numerical_vs_target(data, num_cols, target_col, label_mapping, target_order, figure_dir):
    """
    Plots grouped boxplots with mean markers to compare the distribution
    of numerical predictors across target classes.
    """
    plot_df = data[num_cols].copy()
    plot_df["target_label"] = data[target_col].map(label_mapping)

    for col in num_cols:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(
            data=plot_df,
            x="target_label",
            y=col,
            hue="target_label",
            order=target_order,
            palette=target_colors,
            legend=False,
            showfliers=False,
            showmeans=True,
            meanprops={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markersize": 6,
            },
            ax=ax,
        )
        ax.set_title(f"{col} by readmission status")
        ax.set_xlabel("Readmission classes")
        ax.set_ylabel(col)
        plt.tight_layout()
        save_figure(fig, figure_dir / f"readmission_by_number_{col}.png")


def analyze_numerical_correlations(data, num_cols, figure_dir, threshold=0.6):
    corr_matrix = data[num_cols].corr(method="spearman")
    n = len(corr_matrix)
    mask = np.triu(np.ones((n, n), dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 8.5},
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )

    ax.set_title("Spearman correlation between numerical predictors", pad=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    save_figure(fig, figure_dir / "spearman_correlations.png")

    redundant_pairs = []
    for i in range(n):
        for j in range(i):
            val = corr_matrix.iloc[i, j]
            if abs(val) >= threshold:
                redundant_pairs.append(
                    {
                        "var_1": corr_matrix.columns[i],
                        "var_2": corr_matrix.columns[j],
                        "spearman_rho": round(val, 4),
                    }
                )

    redundant_df = pd.DataFrame(redundant_pairs)
    if not redundant_df.empty:
        redundant_df = redundant_df.reindex(
            redundant_df["spearman_rho"].abs().sort_values(ascending=False).index
        ).reset_index(drop=True)
        print("High numerical correlations:")
        print(redundant_df.to_string(index=False))
    else:
        print(f"No numerical pairs found above threshold {threshold}")

    return corr_matrix, redundant_df


def compute_cramers_v(series_1, series_2):
    ct = pd.crosstab(series_1, series_2)
    min_dim = min(ct.shape) - 1
    if min_dim < 1:
        return np.nan

    n = ct.to_numpy().sum()
    chi2 = chi2_contingency(ct).statistic
    return np.sqrt(chi2 / (n * min_dim))


def analyze_categorical_associations(data, cat_cols, figure_dir, threshold=0.5):
    n = len(cat_cols)
    cramers_matrix = pd.DataFrame(np.eye(n), index=cat_cols, columns=cat_cols)

    for i in range(n):
        for j in range(i):
            v = compute_cramers_v(data[cat_cols[i]], data[cat_cols[j]])
            cramers_matrix.iloc[i, j] = v
            cramers_matrix.iloc[j, i] = v

    mask = np.triu(np.ones((n, n), dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cramers_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 7.5},
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )

    ax.set_title("Cramér's V association between categorical predictors", pad=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    save_figure(fig, figure_dir / "cramers_v_associations.png")

    redundant_pairs = []
    for i in range(n):
        for j in range(i):
            val = cramers_matrix.iloc[i, j]
            if val >= threshold:
                redundant_pairs.append(
                    {
                        "var_1": cat_cols[i],
                        "var_2": cat_cols[j],
                        "cramers_v": round(val, 4),
                    }
                )

    redundant_df = pd.DataFrame(redundant_pairs)
    if not redundant_df.empty:
        redundant_df = redundant_df.sort_values(
            by="cramers_v", ascending=False
        ).reset_index(drop=True)
        print("High categorical associations:")
        print(redundant_df.to_string(index=False))
    else:
        print(f"No categorical pairs found above threshold {threshold}")

    return cramers_matrix, redundant_df


def main(root=Path(__file__).resolve().parents[1]):
    table_dir = root / "results/tables/eda"
    figure_dir = root / "results/figures/eda"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Load eligible encounters from the full-cohort export of notebook 01.
    # Empty fields are missing; the literal lab category "None" is preserved.
    df = pd.read_csv(
        root / "data/processed/df_processed_all_encounters.csv",
        dtype={"payer_code": str},
        keep_default_na=False,
        na_values=[""],
    )
    predictor_cols = num_cols + cat_cols
    expected_cols = metadata_cols + [target_col] + predictor_cols
    assert len(expected_cols) == len(df.columns) and set(expected_cols) == set(df.columns)
    assert df[metadata_cols].notna().all().all() and df["encounter_id"].is_unique
    assert df[target_col].isin(target_labels).all()

    # Target distribution and cohort comparison
    analyze_target_distribution(df, target_col, table_dir, figure_dir)
    cohort_summary = summarize_cohort_targets(df)
    cohort_summary.to_csv(table_dir / "cohort_target_distribution.csv")
    cohort_percentages = cohort_summary["Within-cohort (%)"]
    ax = cohort_percentages.plot.barh(
        stacked=True, color=target_colors, figsize=(9, 3.5), legend=False
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Encounters within cohort (%)")
    ax.set_ylabel("")
    ax.set_title("Readmission class distribution by cohort")
    for container, text_color in zip(ax.containers, ["white", "black", "white"]):
        ax.bar_label(container, fmt="%.1f%%", label_type="center", color=text_color)
    ax.figure.legend(
        *ax.get_legend_handles_labels(), title="Readmission", loc="lower center", ncol=3
    )
    ax.figure.tight_layout(rect=(0, 0.18, 1, 1))
    save_figure(ax.figure, figure_dir / "cohort_target_distribution.png")

    # Repeated encounters and exact cluster sizes
    variation_df, top_patient_df = describe_repeated_encounters(df)
    variation_df.to_csv(table_dir / "repeated_patient_variation.csv", index=False)
    top_patient_df.to_csv(table_dir / "top_repeated_patient.csv")
    cluster_summary, target_by_size, patients_by_band, band_percentages = summarize_cluster_sizes(df)
    cluster_summary.to_csv(table_dir / "cluster_sizes.csv")
    target_by_size.to_csv(table_dir / "target_by_cluster_size.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    patients_by_band.plot.bar(ax=axes[0], color="#4C72B0", rot=0)
    axes[0].set_title("Patients by number of eligible encounters")
    axes[0].set_xlabel(cluster_size_label)
    axes[0].set_ylabel("Number of patients")
    band_percentages.plot.bar(ax=axes[1], stacked=True, color=target_colors, rot=0)
    axes[1].set_title("Readmission distribution by cluster size")
    axes[1].set_xlabel(cluster_size_label)
    axes[1].set_ylabel("Encounters within cluster size (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend(
        title="Readmission", loc="lower center", bbox_to_anchor=(0.5, -0.46), ncol=3
    )
    fig.tight_layout()
    save_figure(fig, figure_dir / "cluster_size_distribution.png")

    # Sample description and univariate analysis
    describe_sample(df, num_cols, cat_cols, table_dir)
    analyze_numerical_univariate(df, num_cols, figure_dir)
    analyze_categorical_univariate(df, cat_cols, figure_dir)

    # Medication states
    summarize_medication_states(df).to_csv(table_dir / "medication_states.csv")

    # Descriptive associations at the encounter level
    cat_cols_to_plot = [
        "discharge_disposition_id",
        "admission_source_id",
        "age",
        "diabetesMed",
        "race",
    ]
    for col in cat_cols_to_plot:
        plot_categorical_vs_target(df, col, target_col, target_labels, target_order, figure_dir)

    plot_numerical_vs_target(df, num_cols, target_col, target_labels, target_order, figure_dir)

    num_corr, num_redundancies = analyze_numerical_correlations(df, num_cols, figure_dir, threshold=0.6)

    # Oral drugs are described in their own summary above.
    non_oral_cat_cols = [
        col for col in cat_cols if col not in medication_cols or col == "insulin"
    ]
    cat_assoc, cat_redundancies = analyze_categorical_associations(
        df, non_oral_cat_cols, figure_dir, threshold=0.5
    )
    num_corr.to_csv(table_dir / "spearman_correlations.csv")
    num_redundancies.to_csv(table_dir / "high_spearman_correlations.csv", index=False)
    cat_assoc.to_csv(table_dir / "cramers_v_associations.csv")
    cat_redundancies.to_csv(table_dir / "high_cramers_v_associations.csv", index=False)
    print(f"EDA tables saved to {table_dir}")
    print(f"EDA figures saved to {figure_dir}")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
