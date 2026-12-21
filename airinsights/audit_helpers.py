# Copyright 2026 Environmental Defense Fund, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pandas as pd

from airinsights.helpers import STANDARD_UNITS, _validate_hourly

# -- Default QC thresholds for audit_data_flagging()
# Range - invalid
default_range_thresholds = {
    "BC": {"min": -400, "max": 500000},
    "CO": {"min": 0, "max": 15},
    "NO2": {"min": -1, "max": 500},
    "NO": {"min": -1, "max": 3000},
    "O3": {"min": -5, "max": 250},
    "PM2_5": {"min": -5, "max": 1000},
    "PM10": {"min": -5, "max": 10000},
    "SO2": {"min": -5, "max": 300},
    "VOC": {"min": -1, "max": 300},
}
# Common error codes - suspect
common_error_codes = [
    -9999,
    865,
    895,
    985,
    995,
    999,
    999.9,
    9999,
    99999,
    1000,
    2000,
    3000,
    4000,
    5000,
    6000,
    7000,
    8000,
    9000,
]
# Rate of change - suspect
default_roc_thresholds = {"NO2": 50, "O3": 60, "PM2_5": 150, "PM10": 300}
# Sticking - suspect
default_sticking_hrs_thresholds = {
    "NO2": {"stck_hr_count": 10, "min_val": 5},
    "O3": {"stck_hr_count": 12, "min_val": 10},
    "PM2_5": {"stck_hr_count": 6, "min_val": 5},
    "PM10": {"stck_hr_count": 6, "min_val": 10},
    "Generic": {"stck_hr_count": 12, "min_val": 0},
}
# Unrealistic pollutant comparisons, unr_ps: list of [x,y]  where unrealistic pollutant check is for x > y, 
# and Flagging_Reason code needs to match order of [x,y]}
# Note: this does not include unrealistic pollutant behavior for O3 which is defined separately 
# in the audit_data_flagging code documentation
unrealistic_pollutant_comparisons = {
    "unr_ps": [["PM2_5", "PM10"], ["NO2", "NOx"], ["NO", "NOx"]],
    "flagging_reason": ["UP", "U2", "UN"],
}

# -- Standard units for default thresholds
default_threshold_units = {
    "BC": "ng/m3",
    "CO": "ppm",
    "NO2": "ppb",
    "NO": "ppb",
    "O3": "ppb",
    "PM2_5": "ug/m3",
    "PM10": "ug/m3",
    "SO2": "ppb",
    "VOC": "ppm",
}

# -- Min,max criteria per performance metric (for audit_performance_evaluation.py)
performance_metric_criteria = {
    "R-squared": [0.7, 1],
    "Slope": [0.65, 1.35],
    "Intercept": [-5, 5],
    "COD": [0, 0.45],
}


# -- Converting units
def _unit_conversions(
    x: float, unit: str, convert_unit: str, standard_pollutant: str = None
):
    """
    Converts a unit to another unit (convert_unit).

    standard_pollutant is optional and should only be provided if ppb/ppm is being converted to ug/m3 or mg/m3

    Available options are based on plausible pollutant concentration units and defaults:

    ppm --> ug/m3 (CO ppm default) - standard_pollutant field is required

    ppm --> mg/m3 (CO ppm default) - standard_pollutant field is required

    ppm --> ppb (CO, VOC ppm default)

    ppb --> ug/m3 (NO, NO2, SO2 ppb default) - standard_pollutant field is required

    ppb --> mg/m3 (NO, NO2, SO2 ppb default) - standard_pollutant field is required

    ppb --> ppm (NO, NO2, SO2 ppb default)

    ug/m3 --> ng/m3 (PM2.5 and PM10 ug/m3 default)

    ng/m3 --> ug/m3 (BC ng/m3 default)

    Assumptions: gas-phase data is in ppb, ppm, ug/m3, or mg/m3 and BC and PM are in ug/m3 or ng/m3.

    """

    non_standard_unit = {unit, convert_unit} - STANDARD_UNITS
    if non_standard_unit:
        raise ValueError(
            f"{', '.join(sorted(map(str, non_standard_unit)))} not in STANDARD_UNITS list. "
            f"Standard units are {', '.join(sorted(STANDARD_UNITS))}."
        )

    # -- Molecular weights (g/mol) for mass/volume concentration conversions 
    # (assumes volume of a mole of gas is 24.45 based on 25C and 1atm, also assumes NO2 mw for NOx)
    mws = {"CO": 28.01, "NO2": 46.01, "NO": 30.01, "NOx": 46.01, "O3": 48, "SO2": 64.06}
    non_mws = ["BC", "PM1", "PM2_5", "PM10"]
    if (standard_pollutant is None) | (standard_pollutant in non_mws):
        mw = np.nan
    elif standard_pollutant not in mws:
        raise ValueError(
            f"{standard_pollutant} is not in list of standard gas-phase molecular weights."
        )
    else:
        mw = mws[standard_pollutant]

    conversion_dict = {
        "ppb": {"ppm": 0.001, "ug/m3": (mw / 24.45), "mg/m3": (mw / 24.45) / 1000},
        "ppm": {"ppb": 1000, "ug/m3": (mw / 24.45) * 1000, "mg/m3": (mw / 24.45)},
        "ug/m3": {"ng/m3": 1000},
        "ng/m3": {"ug/m3": 0.001},
    }

    # -- Perform unit conversions
    if unit in conversion_dict and convert_unit in conversion_dict[unit]:
        result = x * conversion_dict[unit][convert_unit]
        if pd.isna(result):
            raise ValueError(
                "A standard_pollutant needs to be provided for this unit conversion."
            )
        else:
            return result
    elif unit == convert_unit:
        return x
    else:
        raise ValueError(
            f"Conversion between {unit} and {convert_unit} is not available. See function description."
        )


# -- Convert default flagging thresholds to user-provided units
def _convert_thresholds(config_dict):
    """
    This function converts all default flagging thresholds from default units to the units provided in the 
    config_dict pollutant_map.

    Converted default range, roc, and sticking thresholds are returned (in that order).

    Note: this function only converts threshold values for pollutants that exist in the default threshold 
    dictionaries AND config_dict pollutant_map.
    All other default thresholds remain unconverted.

    """

    # -- Initiate converted threshold dictionaries
    cnv_default_range_thresholds = {}
    cnv_default_roc_thresholds = {}
    cnv_default_sticking_hrs_thresholds = {}

    # -- Loop through standard pollutants in config and each default threshold dictionary, 
    # building them back up with the conversions

    for sp in config_dict["pollutant_map"]:
        if sp in default_range_thresholds:
            # Default and converted min and max values
            rng_min = default_range_thresholds[sp]["min"]
            rng_max = default_range_thresholds[sp]["max"]
            cnv_min = _unit_conversions(
                rng_min,
                default_threshold_units[sp],
                config_dict["pollutant_map"][sp]["unit"],
                sp,
            )
            cnv_max = _unit_conversions(
                rng_max,
                default_threshold_units[sp],
                config_dict["pollutant_map"][sp]["unit"],
                sp,
            )

            cnv_default_range_thresholds.update(
                {sp: {"min": round(cnv_min, 3), "max": round(cnv_max, 3)}}
            )

        if sp in default_roc_thresholds:
            # Default and converted ROC values
            roc_val = default_roc_thresholds[sp]
            cnv_roc_val = _unit_conversions(
                roc_val,
                default_threshold_units[sp],
                config_dict["pollutant_map"][sp]["unit"],
                sp,
            )

            cnv_default_roc_thresholds.update({sp: round(cnv_roc_val, 3)})

        if sp in default_sticking_hrs_thresholds:
            # Default and converted min_val for sticking check (stck_hr_count gets pulled in too)
            sticking_val = default_sticking_hrs_thresholds[sp]["min_val"]
            hr_val = default_sticking_hrs_thresholds[sp]["stck_hr_count"]
            cnv_sticking_val = _unit_conversions(
                sticking_val,
                default_threshold_units[sp],
                config_dict["pollutant_map"][sp]["unit"],
                sp,
            )

            cnv_default_sticking_hrs_thresholds.update(
                {sp: {"stck_hr_count": hr_val, "min_val": round(cnv_sticking_val, 3)}}
            )

    # -- Combine converted thresholds with rest of default thresholds (if none of the pollutants 
    # in the config have default thresholds, the full default thresholds are returned unconverted)
    range_thresholds = default_range_thresholds | cnv_default_range_thresholds
    roc_thresholds = default_roc_thresholds | cnv_default_roc_thresholds
    sticking_hrs_thresholds = (
        default_sticking_hrs_thresholds | cnv_default_sticking_hrs_thresholds
    )

    return range_thresholds, roc_thresholds, sticking_hrs_thresholds


# -- Data completeness sub functions to reference throughout other data audit functions and methods


# -- Hourly to complete daily averages
def _daily_comp(
    input_data: pd.DataFrame, config_dict: dict, comp_threshold: float
) -> pd.DataFrame:
    """
    Average hourly data to complete daily data.

    Daily completeness requirement: meets % completeness threshold per day (i.e., # of complete hours per month meet %)

    Assumption: input hourly data represents complete hours.

    """

    hr_count_thresh = round((comp_threshold / 100) * 24)

    # Average hourly data by day and count valid # of hours - by site and pollutant
    day_df = (
        input_data.set_index(config_dict["timestamp_col"])
        .groupby([config_dict["site_col"], config_dict["pollutant_col"]])
        .resample("D")[config_dict["value_col"]]
        .agg(["mean", "count"])
        .rename(columns={"mean": config_dict["value_col"]})
        .reset_index()
    )

    day_df[config_dict["value_col"]] = np.where(
        day_df["count"] < hr_count_thresh, np.nan, day_df[config_dict["value_col"]]
    )

    day_df = day_df.drop("count", axis=1).sort_values(
        by=[
            config_dict["site_col"],
            config_dict["pollutant_col"],
            config_dict["timestamp_col"],
        ]
    )

    return day_df


# -- Daily to complete monthly averages
def _month_comp(
    day_df: pd.DataFrame, config_dict: dict, comp_threshold: float
) -> pd.DataFrame:
    """
    Average daily data to complete monthly data.

    Monthly completeness requirement: meets % completeness threshold per month (i.e., # of complete days per month meet %)

    """
    # Check that input data has daily resolution and throw error otherwise 
    # (use median, to not throw error if data contains shift between DST to Standard Time)
    freq_check = (
        day_df.groupby([config_dict["site_col"], config_dict["pollutant_col"]])[
            config_dict["timestamp_col"]
        ]
        .diff()
        .median()
        .days
    )
    if freq_check != 1:
        raise ValueError("Input data for _month_comp must have daily resolution.")

    # Calculate the total number of days per month for each month in data range
    # Retain year to consider changes in month length during leap years
    date_min = day_df[config_dict["timestamp_col"]].min()
    date_max = day_df[config_dict["timestamp_col"]].max()

    months_lst = pd.date_range(
        date_min.replace(day=1), date_max.replace(day=1), freq="MS"
    ).tolist()
    month_ref = pd.DataFrame(months_lst, columns=[config_dict["timestamp_col"]])
    month_ref["days_per_month"] = month_ref[
        config_dict["timestamp_col"]
    ].dt.days_in_month

    # Average daily data by month and count valid # of days - 
    # by site,pollutant,lat,lon and any other extra identifying columns
    month_df = (
        day_df.set_index(config_dict["timestamp_col"])
        .groupby([config_dict["site_col"], config_dict["pollutant_col"]])
        .resample("MS")[config_dict["value_col"]]
        .agg(["mean", "count"])
        .rename(columns={"mean": config_dict["value_col"]})
        .reset_index()
        .merge(month_ref, on=config_dict["timestamp_col"], how="right")
    )  # how=right to ensure that any months missing from the dataset get put back in as nan

    # Assign NaN to any monthly averages that do not meet completeness threshold
    month_df[config_dict["value_col"]] = np.where(
        month_df["count"] < round((comp_threshold / 100) * month_df["days_per_month"]),
        np.nan,
        month_df[config_dict["value_col"]],
    )
    
    # Remove temporary columns and sort dataframe
    month_df = (
        month_df.drop(["count", "days_per_month"], axis=1)
        .sort_values(
            by=[
                config_dict["site_col"],
                config_dict["pollutant_col"],
                config_dict["timestamp_col"],
            ]
        )
        .reset_index(drop=True)
    )

    return month_df


# -- Monthly to complete 12-month averages
def _annual_comp(
    month_df: pd.DataFrame,
    config_dict: dict,
    comp_threshold: float,
    gap_test: bool = True,
) -> pd.DataFrame:
    """
    Average monthly data to complete annual data.

    Annual = consecutive 12-month groups

    Annual completeness requirement: meets % completeness threshold AND if gap_test True, 
    must not have more than two consecutive months of incomplete data (proxy for seasonal completeness)

    """

    # Check that input data has monthly resolution and throw error otherwise
    freq_check = (
        month_df.groupby([config_dict["site_col"], config_dict["pollutant_col"]])[
            config_dict["timestamp_col"]
        ]
        .diff()
        .min()
        .days
    )
    if (freq_check < 28) | (freq_check > 31) | (np.isnan(freq_check)):
        raise ValueError("Input data for _annual_comp must have monthly resolution.")

    # Calculate number of months needed in an annual period to meet completeness threshold
    month_count_thresh = round((comp_threshold / 100) * 12)

    # Define dataset's monthly range and make adjustments to ensure it is uniform across 
    # sites,pollutants and contains full 12-month groups
    full_month_range = pd.date_range(
        start=month_df[config_dict["timestamp_col"]].min(),
        end=month_df[config_dict["timestamp_col"]].max(),
        freq="MS"
    )

    # Check whether df, as is, spans full groups of 12 months (i.e., is divisible by 12 without a remainder)
    grp_check_remainder = len(full_month_range) % 12

    # Supplement full_month_range with any missing tail months
    if grp_check_remainder != 0:
        full_month_range = pd.date_range(
            full_month_range[0],
            periods=len(full_month_range) + (12 - grp_check_remainder),
            freq="MS",
        )

    # Build an that includes all site and pollutant combinations and months in the full range
    index_cols = [config_dict["site_col"], config_dict["pollutant_col"]]
    site_pollutant_pairs = month_df[index_cols].drop_duplicates()
    full_index = pd.MultiIndex.from_frame(
        site_pollutant_pairs.merge(
            pd.DataFrame({config_dict["timestamp_col"]: full_month_range}), how="cross"
        )
    )
    
    # Reindex month_df to ensure that each site,pollutant has a record for each month in the full range
    month_df_reindexed = (
        month_df.set_index(index_cols + [config_dict["timestamp_col"]])[
            config_dict["value_col"]
        ]
        .reindex(full_index)
        .reset_index()
    )

    # Add integer/boolean column indicating whether month is incomplete (i.e., incomplete == 1)
    month_df_reindexed["incomplete"] = month_df_reindexed[config_dict["value_col"]].isna().astype(int)

    # Add integer column with 3-month rolling sum of incomplete months
    month_df_reindexed["incomplete_3mo_rolling_sum"] = (
        month_df_reindexed.groupby(index_cols)
        .rolling(window=3, min_periods=3)["incomplete"]
        .sum()
        .reset_index(drop=True)
    )

    # Add boolean column indicating whether 3 or more consecutive months are incomplete
    month_df_reindexed["three_months_incomplete"] = month_df_reindexed["incomplete_3mo_rolling_sum"] >= 3

    # For each site and pollutant, average monthly data to 12-month groups, 
    # count number of valid months per group, and count number of consecutive 3-month gaps per group
    annual_df = (
        month_df_reindexed.set_index(config_dict["timestamp_col"])
        .groupby([config_dict["site_col"], config_dict["pollutant_col"]])
        .resample("12MS")
        .agg(
            mean=(config_dict["value_col"], "mean"),
            month_count=(config_dict["value_col"], "count"),
            gap_count=("three_months_incomplete", "sum"),
        )
        .rename(columns={"mean": config_dict["value_col"]})
        .reset_index()
    )
    
    # Identify site, pollutant, year combinations that meet the completeness threshold
    annual_comp_cond = annual_df["month_count"] >= month_count_thresh

    # If testing for gaps, identify records without gaps that are 3+ months long
    if gap_test:
        annual_comp_cond = (
            annual_comp_cond & (annual_df["gap_count"] == 0)
        )  

    # NaN any annual averages that are incomplete
    annual_df[config_dict["value_col"]] = np.where(
        annual_comp_cond, annual_df[config_dict["value_col"]], np.nan
    )

    # Remove temporary completeness-related columns
    annual_df = (
        annual_df.drop(["month_count", "gap_count"], axis=1)
        .sort_values(
            by=[
                config_dict["site_col"],
                config_dict["pollutant_col"],
                config_dict["timestamp_col"],
            ]
        )
        .reset_index(drop=True)
    )

    return annual_df
