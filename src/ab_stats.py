from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "tiktok_ab_data.csv"


def load_tiktok_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned TikTok dataset and engineer engagement metrics."""
    df = pd.read_csv(csv_path)
    for col in ["plays", "likes", "comments", "shares", "saves", "duration_sec", "fans"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["engagement_rate"] = (
        (df["likes"] + df["comments"] + df["shares"] + df["saves"])
        / df["plays"].clip(lower=1)
    ) * 100.0
    df["video_length_group"] = np.where(
        df["duration_sec"] < 30, "Short (<30s)", "Long (>=30s)"
    )
    df["verified_group"] = np.where(df["verified"] == True, "Verified", "Non-Verified")
    return df


def run_ab_test(control: pd.Series, treatment: pd.Series, alpha: float = 0.05) -> dict:
    """Run Welch's t-test and Mann-Whitney U test between control and treatment."""
    c = pd.to_numeric(control, errors="coerce").dropna()
    t = pd.to_numeric(treatment, errors="coerce").dropna()

    c_mean, t_mean = float(c.mean()), float(t.mean())
    c_std, t_std = float(c.std(ddof=1)), float(t.std(ddof=1))
    diff = t_mean - c_mean
    rel_lift = (diff / c_mean * 100.0) if c_mean != 0 else 0.0

    t_stat, p_val_t = stats.ttest_ind(t, c, equal_var=False)
    u_stat, p_val_u = stats.mannwhitneyu(t, c, alternative="two-sided")

    se = np.sqrt((c_std ** 2 / max(len(c), 1)) + (t_std ** 2 / max(len(t), 1)))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_low = diff - z_crit * se
    ci_high = diff + z_crit * se

    return {
        "n_control": int(len(c)),
        "n_treatment": int(len(t)),
        "control_mean": c_mean,
        "treatment_mean": t_mean,
        "diff": diff,
        "rel_lift_pct": rel_lift,
        "p_value_ttest": float(p_val_t),
        "p_value_mannwhitney": float(p_val_u),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "significant": bool(p_val_t < alpha),
    }


def calculate_sample_size(
    baseline_rate: float, mde_rel_pct: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Estimate required sample size per group for a two-sided proportion test."""
    p1 = baseline_rate
    p2 = min(max(p1 * (1 + mde_rel_pct / 100.0), 0.0001), 0.9999)
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    pooled_var = p1 * (1 - p1) + p2 * (1 - p2)
    n = ((z_alpha + z_beta) ** 2 * pooled_var) / max((p2 - p1) ** 2, 1e-9)
    return int(np.ceil(n))
