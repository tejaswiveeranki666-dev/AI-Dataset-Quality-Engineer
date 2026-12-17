"""Deterministic sample dataset generators for out-of-the-box evaluation."""

from typing import Dict, Tuple
import numpy as np
import pandas as pd


def generate_fintech_loan_sample(seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic 480-row FinTech Loan & Customer Risk dataset containing
    intentional, authentic data quality issues:
      - Missing values across numeric & categorical columns
      - Exact duplicate rows & whitespace/case near-duplicates
      - Numeric outliers (income, loan_amount, credit_score)
      - Numeric values stored as dirty currency strings ("$54,200", "N/A")
      - Inconsistent date formats (YYYY-MM-DD, MM/DD/YYYY, DD-Mon-YYYY)
      - Inconsistent category casing & extra whitespace
      - Demographic / approval class imbalance for potential bias inspection
    """
    rng = np.random.default_rng(seed)
    n_base = 460

    customer_ids = [f"CUST-{1000 + i}" for i in range(n_base)]
    ages = rng.integers(21, 72, size=n_base).astype(float)
    annual_incomes = np.round(rng.lognormal(mean=10.9, sigma=0.45, size=n_base), 2)
    loan_amounts = np.round(rng.normal(loc=24000, scale=9500, size=n_base).clip(2500, 75000), 2)
    credit_scores = rng.integers(520, 835, size=n_base).astype(float)
    debt_to_income = np.round(rng.uniform(0.08, 0.58, size=n_base), 3)
    employment_years = np.round(rng.exponential(scale=6.5, size=n_base).clip(0, 40), 1)

    # Skewed demographic & regional distributions to showcase representation checks
    genders = rng.choice(["Female", "Male", "Non-Binary"], size=n_base, p=[0.34, 0.63, 0.03])
    regions = rng.choice(
        ["North America", "Europe", "Asia-Pacific", "Latin America"],
        size=n_base,
        p=[0.56, 0.24, 0.16, 0.04],
    )
    loan_purposes = rng.choice(
        ["Home Improvement", "Debt Consolidation", "Small Business", "Education", "Auto"],
        size=n_base,
        p=[0.28, 0.34, 0.18, 0.11, 0.09],
    )

    # Realistic approval probability correlated with credit score, income, and DTI
    score_norm = (credit_scores - 520) / 315.0
    dti_penalty = debt_to_income * 0.7
    logits = 2.4 * score_norm - dti_penalty - 0.55
    probs = 1.0 / (1.0 + np.exp(-logits))
    approved = np.where(rng.random(n_base) < probs, "Approved", "Rejected")

    # Application dates
    base_dates = pd.date_range("2024-01-05", periods=n_base, freq="18h")
    app_dates = [d.strftime("%Y-%m-%d") for d in base_dates]

    # Income formatted cleanly initially, then inject realistic formatting issues
    income_str = [f"{val:.2f}" for val in annual_incomes]

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": ages,
            "annual_income": income_str,
            "loan_amount": loan_amounts,
            "credit_score": credit_scores,
            "debt_to_income": debt_to_income,
            "employment_years": employment_years,
            "gender": genders,
            "region": regions,
            "loan_purpose": loan_purposes,
            "application_date": app_dates,
            "loan_status": approved,
        }
    )

    # 1. Inject Missing Values
    for col, rate in [
        ("age", 0.04),
        ("annual_income", 0.05),
        ("credit_score", 0.06),
        ("employment_years", 0.08),
        ("gender", 0.03),
        ("loan_purpose", 0.025),
    ]:
        mask = rng.random(n_base) < rate
        df.loc[mask, col] = np.nan

    # 2. Inject Outliers (extreme values + impossible ages/scores)
    outlier_idx = rng.choice(n_base, size=14, replace=False)
    df.loc[outlier_idx[:5], "loan_amount"] = [380000.0, 425000.0, 510000.0, 295000.0, 620000.0]
    df.loc[outlier_idx[5:9], "age"] = [142.0, 158.0, -4.0, 130.0]
    df.loc[outlier_idx[9:14], "debt_to_income"] = [1.85, 2.40, 3.10, -0.35, 1.95]

    # 3. Inject Invalid Data Types / Dirty String Numerics
    dirty_income_idx = rng.choice(df.index[df["annual_income"].notna()], size=26, replace=False)
    for i, idx in enumerate(dirty_income_idx):
        if i < 16:
            val = float(df.loc[idx, "annual_income"])
            df.loc[idx, "annual_income"] = f"${val:,.0f}"
        elif i < 22:
            df.loc[idx, "annual_income"] = rng.choice(["N/A", "unknown", "TBD", "--"])
        else:
            df.loc[idx, "annual_income"] = f"{df.loc[idx, 'annual_income']} USD"

    # 4. Inject Inconsistent Date Formats
    date_idx = rng.choice(n_base, size=55, replace=False)
    for i, idx in enumerate(date_idx):
        dt = pd.to_datetime(df.loc[idx, "application_date"])
        if i % 3 == 0:
            df.loc[idx, "application_date"] = dt.strftime("%m/%d/%Y")
        elif i % 3 == 1:
            df.loc[idx, "application_date"] = dt.strftime("%d-%b-%Y")
        else:
            df.loc[idx, "application_date"] = dt.strftime("%Y/%m/%d")

    # 5. Inject Inconsistent Casing & Whitespace in Categoricals
    case_idx_status = rng.choice(n_base, size=36, replace=False)
    for i, idx in enumerate(case_idx_status):
        val = str(df.loc[idx, "loan_status"])
        if i % 3 == 0:
            df.loc[idx, "loan_status"] = val.lower()
        elif i % 3 == 1:
            df.loc[idx, "loan_status"] = f"  {val.upper()} "
        else:
            df.loc[idx, "loan_status"] = f"{val} "

    case_idx_gender = rng.choice(df.index[df["gender"].notna()], size=22, replace=False)
    for i, idx in enumerate(case_idx_gender):
        val = str(df.loc[idx, "gender"])
        df.loc[idx, "gender"] = val.lower() if i % 2 == 0 else f" {val} "

    # 6. Inject Exact Duplicate Rows (12) + Near-Duplicate Whitespace Rows (8)
    exact_dups = df.iloc[rng.choice(n_base, size=12, replace=False)].copy()
    near_dups = df.iloc[rng.choice(n_base, size=8, replace=False)].copy()
    near_dups["customer_id"] = near_dups["customer_id"].astype(str) + " "
    near_dups["region"] = near_dups["region"].astype(str).str.lower()

    df = pd.concat([df, exact_dups, near_dups], ignore_index=True)
    # Shuffle rows deterministically
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def generate_ecommerce_churn_sample(seed: int = 99) -> pd.DataFrame:
    """Generate a smaller 320-row E-Commerce Customer Churn sample dataset."""
    rng = np.random.default_rng(seed)
    n = 305

    df = pd.DataFrame(
        {
            "account_id": [f"ACC-{5000 + i}" for i in range(n)],
            "tenure_months": rng.integers(1, 72, size=n).astype(float),
            "monthly_spend": np.round(rng.gamma(shape=3.0, scale=35.0, size=n), 2),
            "support_tickets": rng.poisson(lam=1.8, size=n).astype(float),
            "satisfaction_score": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n, p=[0.07, 0.12, 0.25, 0.34, 0.22]),
            "plan_tier": rng.choice(["Basic", "Pro", "Enterprise"], size=n, p=[0.52, 0.35, 0.13]),
            "signup_channel": rng.choice(["Organic", "Paid Search", "Referral", "Partner"], size=n, p=[0.45, 0.32, 0.18, 0.05]),
            "churned": rng.choice(["No", "Yes"], size=n, p=[0.74, 0.26]),
        }
    )

    # Inject missingness, outliers, casing issues, and duplicates
    df.loc[rng.choice(n, 18, replace=False), "satisfaction_score"] = np.nan
    df.loc[rng.choice(n, 12, replace=False), "tenure_months"] = np.nan
    df.loc[rng.choice(n, 6, replace=False), "monthly_spend"] = [980.0, 1250.0, 1520.0, -45.0, 890.0, 2100.0]
    df.loc[rng.choice(n, 20, replace=False), "plan_tier"] = rng.choice(["basic", "PRO ", " enterprise"], size=20)

    dups = df.iloc[rng.choice(n, 15, replace=False)].copy()
    df = pd.concat([df, dups], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


SAMPLE_DATASETS: Dict[str, Tuple[str, callable]] = {
    "FinTech Loan & Risk (480 rows)": (
        "Rich financial dataset with missing values, dirty currency strings, mixed date formats, outliers, duplicates, and demographic skew.",
        generate_fintech_loan_sample,
    ),
    "E-Commerce Customer Churn (320 rows)": (
        "SaaS/retail churn dataset with missing scores, spend outliers, inconsistent tiers, and duplicate accounts.",
        generate_ecommerce_churn_sample,
    ),
}
