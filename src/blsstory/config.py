"""
Single source of truth for paths, labels, and domain constants.

Every notebook, the Dash app, and the model pipeline import from here, so a label
or a sector choice changes in exactly one place.
"""
from __future__ import annotations

import os
from pathlib import Path


# ----------------------------------------------------------------------------- paths
def _find_root() -> Path:
    """Project root: $BLSSTORY_ROOT, else the repo this file lives in, else the nearest folder with data/."""
    if os.environ.get("BLSSTORY_ROOT"):
        return Path(os.environ["BLSSTORY_ROOT"]).resolve()
    here = Path(__file__).resolve().parents[2]
    if (here / "data").is_dir():
        return here
    for cand in (Path.cwd(), *Path.cwd().parents):
        if (cand / "data" / "processed").is_dir():
            return cand
    return here


PROJECT_ROOT = _find_root()
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_EXTERNAL = PROJECT_ROOT / "data" / "external"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RAW_FILES = {
    "timeseries": DATA_RAW / "bls_timeseries.csv",
    "qcew": DATA_RAW / "bls_qcew_county.csv",
    "qcew_official": DATA_RAW / "bls_qcew_official_totals.csv",
    "oews_msa": DATA_RAW / "bls_oews_msa.csv",
    "oews_nat": DATA_RAW / "bls_oews_national.csv",
    "oews_nonmetro": DATA_RAW / "bls_oews_nonmetro.csv",  # nonmetropolitan areas (BOS workbook)
}
COUNTY_SHAPEFILE = DATA_EXTERNAL / "cb_2024_us_county_20m.zip"

SOURCE_CAPTION = "Source: U.S. Bureau of Labor Statistics"
QCEW_YEAR = 2024
OEWS_YEAR = 2024  # May 2024 estimates

# ----------------------------------------------------------------------------- sources
# Monthly series: BLS series id -> column name (all seasonally adjusted).
BLS_SERIES: dict[str, str] = {
    # consumer prices (CPI-U)
    "CUSR0000SA0": "CPI_All_Items",
    "CUSR0000SA0L1E": "CPI_Core_Ex_Food_Energy",
    "CUSR0000SAF1": "CPI_Food",
    "CUSR0000SAH1": "CPI_Shelter",
    "CUSR0000SA0E": "CPI_Energy",
    # average hourly earnings (CES): all private, production and nonsupervisory, five supersectors
    "CES0500000003": "Avg_Hourly_Earnings_Private",
    "CES0500000008": "AHE_Nonsupervisory_Private",
    "CES1000000003": "AHE_Mining_Logging",
    "CES3000000003": "AHE_Manufacturing",
    "CES5000000003": "AHE_Information",
    "CES5500000003": "AHE_Financial_Activities",
    "CES7000000003": "AHE_Leisure_Hospitality",
    # jobs, unemployment, turnover (CES, CPS, JOLTS)
    "CES0000000001": "Total_Nonfarm_Payrolls_k",
    "LNS14000000": "Unemployment_Rate_Pct",
    "JTS000000000000000JOL": "JOLTS_Job_Openings_k",
    "JTS000000000000000HIL": "JOLTS_Hires_k",
    "JTS000000000000000QUL": "JOLTS_Quits_k",
    "JTS000000000000000LDL": "JOLTS_Layoffs_Discharges_k",
}

# QCEW industry code -> label. "10" is the all-industry total; the others are the 19 private NAICS sectors.
QCEW_INDUSTRIES: dict[str, str] = {
    "10": "Total_All_Industries",
    "11": "Agriculture_Forestry_Fishing",
    "21": "Mining_Oil_Gas",
    "22": "Utilities",
    "23": "Construction",
    "31_33": "Manufacturing",
    "42": "Wholesale_Trade",
    "44_45": "Retail_Trade",
    "48_49": "Transportation_Warehousing",
    "51": "Information_Tech_Media",
    "52": "Finance_Insurance",
    "53": "Real_Estate_Rental_Leasing",
    "54": "Professional_Scientific_Technical",
    "55": "Management_of_Companies",
    "56": "Administrative_Waste_Services",
    "61": "Educational_Services_Private",
    "62": "Healthcare_Social_Assistance",
    "71": "Arts_Entertainment_Recreation",
    "72": "Accommodation_Food_Services",
    "81": "Other_Services",
}

# ----------------------------------------------------------------------------- sectors
# Clean display names for the 19 private 2-digit NAICS sectors (+ the all-industry total).
SECTOR_NAMES: dict[str, str] = {
    "Total_All_Industries": "All industries",
    "Agriculture_Forestry_Fishing": "Agriculture & Forestry",
    "Mining_Oil_Gas": "Mining, Oil & Gas",
    "Utilities": "Utilities",
    "Construction": "Construction",
    "Manufacturing": "Manufacturing",
    "Wholesale_Trade": "Wholesale Trade",
    "Retail_Trade": "Retail Trade",
    "Transportation_Warehousing": "Transportation & Warehousing",
    "Information_Tech_Media": "Information (Tech & Media)",
    "Finance_Insurance": "Finance & Insurance",
    "Real_Estate_Rental_Leasing": "Real Estate",
    "Professional_Scientific_Technical": "Professional & Technical Services",
    "Management_of_Companies": "Management of Companies",
    "Administrative_Waste_Services": "Administrative & Support",
    "Educational_Services_Private": "Education (Private)",
    "Healthcare_Social_Assistance": "Healthcare & Social Assistance",
    "Arts_Entertainment_Recreation": "Arts & Recreation",
    "Accommodation_Food_Services": "Accommodation & Food",
    "Other_Services": "Other Services",
}

# The five "hero" sectors the story follows across all three datasets. Each one is
# linked to (a) a CES hourly-earnings series and (b) an OEWS SOC major group, so the
# same sector can be traced through time, place, and occupation.
FOCUS_SECTORS: dict[str, dict[str, str]] = {
    "Information_Tech_Media": {
        "short": "Tech",
        "naics": "51",
        "ces_metric": "AHE_Information",
        "soc_major": "15",  # Computer & Mathematical
        "role": "metro-concentrated, high pay",
    },
    "Finance_Insurance": {
        "short": "Finance",
        "naics": "52",
        "ces_metric": "AHE_Financial_Activities",
        "soc_major": "13",  # Business & Financial Operations
        "role": "hub-concentrated, high pay",
    },
    "Mining_Oil_Gas": {
        "short": "Mining, Oil & Gas",
        "naics": "21",
        "ces_metric": "AHE_Mining_Logging",
        "soc_major": "47",  # Construction & Extraction
        "role": "rural, high pay (the reversal)",
    },
    "Manufacturing": {
        "short": "Manufacturing",
        "naics": "31_33",
        "ces_metric": "AHE_Manufacturing",
        "soc_major": "51",  # Production
        "role": "spread evenly (the benchmark)",
    },
    "Accommodation_Food_Services": {
        "short": "Hospitality & Food",
        "naics": "72",
        "ces_metric": "AHE_Leisure_Hospitality",
        "soc_major": "35",  # Food Preparation & Serving
        "role": "everywhere, low pay (the floor)",
    },
}

# OEWS SOC major groups (2-digit prefix of occ_code) -> display name.
SOC_MAJOR_NAMES: dict[str, str] = {
    "11": "Management",
    "13": "Business & Financial",
    "15": "Computer & Mathematical",
    "17": "Architecture & Engineering",
    "19": "Life, Physical & Social Science",
    "21": "Community & Social Service",
    "23": "Legal",
    "25": "Educational Instruction",
    "27": "Arts, Design & Media",
    "29": "Healthcare Practitioners",
    "31": "Healthcare Support",
    "33": "Protective Service",
    "35": "Food Preparation & Serving",
    "37": "Building & Grounds Maintenance",
    "39": "Personal Care & Service",
    "41": "Sales",
    "43": "Office & Administrative Support",
    "45": "Farming, Fishing & Forestry",
    "47": "Construction & Extraction",
    "49": "Installation & Repair",
    "51": "Production",
    "53": "Transportation & Material Moving",
}

# ----------------------------------------------------------------------------- geography
# 50 states + DC: FIPS -> (USPS abbreviation, name, Census region)
STATES: dict[str, tuple[str, str, str]] = {
    "01": ("AL", "Alabama", "South"), "02": ("AK", "Alaska", "West"),
    "04": ("AZ", "Arizona", "West"), "05": ("AR", "Arkansas", "South"),
    "06": ("CA", "California", "West"), "08": ("CO", "Colorado", "West"),
    "09": ("CT", "Connecticut", "Northeast"), "10": ("DE", "Delaware", "South"),
    "11": ("DC", "District of Columbia", "South"), "12": ("FL", "Florida", "South"),
    "13": ("GA", "Georgia", "South"), "15": ("HI", "Hawaii", "West"),
    "16": ("ID", "Idaho", "West"), "17": ("IL", "Illinois", "Midwest"),
    "18": ("IN", "Indiana", "Midwest"), "19": ("IA", "Iowa", "Midwest"),
    "20": ("KS", "Kansas", "Midwest"), "21": ("KY", "Kentucky", "South"),
    "22": ("LA", "Louisiana", "South"), "23": ("ME", "Maine", "Northeast"),
    "24": ("MD", "Maryland", "South"), "25": ("MA", "Massachusetts", "Northeast"),
    "26": ("MI", "Michigan", "Midwest"), "27": ("MN", "Minnesota", "Midwest"),
    "28": ("MS", "Mississippi", "South"), "29": ("MO", "Missouri", "Midwest"),
    "30": ("MT", "Montana", "West"), "31": ("NE", "Nebraska", "Midwest"),
    "32": ("NV", "Nevada", "West"), "33": ("NH", "New Hampshire", "Northeast"),
    "34": ("NJ", "New Jersey", "Northeast"), "35": ("NM", "New Mexico", "West"),
    "36": ("NY", "New York", "Northeast"), "37": ("NC", "North Carolina", "South"),
    "38": ("ND", "North Dakota", "Midwest"), "39": ("OH", "Ohio", "Midwest"),
    "40": ("OK", "Oklahoma", "South"), "41": ("OR", "Oregon", "West"),
    "42": ("PA", "Pennsylvania", "Northeast"), "44": ("RI", "Rhode Island", "Northeast"),
    "45": ("SC", "South Carolina", "South"), "46": ("SD", "South Dakota", "Midwest"),
    "47": ("TN", "Tennessee", "South"), "48": ("TX", "Texas", "South"),
    "49": ("UT", "Utah", "West"), "50": ("VT", "Vermont", "Northeast"),
    "51": ("VA", "Virginia", "South"), "53": ("WA", "Washington", "West"),
    "54": ("WV", "West Virginia", "South"), "55": ("WI", "Wisconsin", "Midwest"),
    "56": ("WY", "Wyoming", "West"),
}
STATE_ABBR = {fips: v[0] for fips, v in STATES.items()}
STATE_NAME = {fips: v[1] for fips, v in STATES.items()}
STATE_REGION = {fips: v[2] for fips, v in STATES.items()}
DEFAULT_STATE = "26"  # Michigan, the default selection

# ----------------------------------------------------------------------------- time
BASE_MONTH = "2019-01-01"  # shared pre-pandemic index base (= 100)
SHUTDOWN_GAP_MONTH = "2025-10-01"  # Oct 2025 CPI & CPS not collected (appropriations lapse)
REGIMES: list[tuple[str, str, str]] = [
    ("Pre-pandemic", "2015-01-01", "2019-12-01"),
    ("Pandemic shock", "2020-01-01", "2020-12-01"),
    ("Inflation surge", "2021-01-01", "2023-12-01"),
    ("Normalization", "2024-01-01", "2025-12-01"),
]

# ----------------------------------------------------------------------------- cleaning
MIN_MSA_EMP = 1_000  # employment floor for MSA scatter plots (small-area LQ noise)
