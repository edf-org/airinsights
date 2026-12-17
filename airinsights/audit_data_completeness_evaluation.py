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

import datetime
import os
import textwrap
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import patches, transforms
from matplotlib.dates import DateFormatter

from airinsights.audit_helpers import _annual_comp, _daily_comp, _month_comp
from airinsights.helpers import _validate_hourly


def audit_data_completeness_evaluation(
    input_data: pd.DataFrame,
    config_dict: dict,
    comp_threshold: float = 75,
    month_gap_test: bool = True,
    output_file_path: str = None,
):
    """Performs comprehensive data completeness evaluation per pollutant on a monthly and annual basis.


    Parameters
    ----------
    input_data : pd.DataFrame
        A pandas DataFrame containing hourly AQ data that was read using one of the 
        helpers.read_aqdata_[x] routines.

    config_dict : dict
        A dictionary containing input_data parameters that was read using one of the 
        helpers.read_aqdata_[x] routines.

    comp_threshold : int, optional
        Data completeness threshold (%) to use for daily, monthly, and annual completeness calculations. 
        Default is 75%, comp_threshold = 75.
        The associated threshold for minimum complete number of hours, days, and months is rounded.

     month_gap_test : bool, default True
         Adds a condition to the annual completeness requirement that no more than 2 consecutive months 
         can be missing per year (as a proxy for seasonal completeness).
         If False, does not include this condition.

    output_file_path : str, optional
        The file path where output .txt files and figures should be saved. 
        If None provided, current working directory will be used.


    Returns
    -------
    pd.DataFrame
        A pandas DataFrame of complete annual data per site,pollutant.
        DataFrame has input site, pollutant, lat, and lon columns, and the following annual 
        completeness-related columns:

            **Annual_Period**: 12-month period (format: start_month_year - end_month_year)

            **Complete_Annual_Average**: average value for annual period (nan if incomplete)

    Site-specific monthly and annual data completeness heatmap per pollutant 
    (.jpg's saved to output_file_path)
        Heatmap visualizes site data completeness with rows represent sites and columns represent 
        time periods (months, years)
        Heatmaps are output in groups of 12 (months or years) to help with readability.

    Network-wide data completeness heatmap per pollutant - ONLY if more than one site in DataFrame 
    (.jpg's saved to output_file_path)
        Heatmap visualizes network-wide data completeness with rows represent pollutants, 
        columns represent time periods (months, years), and cells contain % of network with complete data
        Heatmaps are output in groups of 12 (months or years) to help with readability.

    Data Completness Evaluation Summary (.txt file saved to output_file_path)
        Text file containing data use guidance based on annual network completeness and 
        summary of any daily network-wide completeness issues found.

    Daily Network Completeness Time Series (.jpg saved to output_file_path)
        Time series of network-wide daily completeness per pollutant to review finer scale 
        changes over time.


    """

    # Status statement
    print("Data are undergoing data completeness review....")

    # Make a copy of the user input data and check that it's hourly 
    # (will raise an error if data only contains non-hourly frequency or 
    # will print out how much data needed to be excluded)
    hr_df = input_data.copy()
    hr_df = _validate_hourly(hr_df, config_dict)

    # Validate all function inputs (and set output_file_path as current working directory if not specified)
    if output_file_path is None:
        output_file_path = os.getcwd()
    _validate_inputs(hr_df, config_dict, comp_threshold, output_file_path)

    # Extract geographic coordinates for all sites (to join back in later with returned df)
    coords = hr_df[
        [config_dict["site_col"], config_dict["lat_col"], config_dict["lon_col"]]
    ].drop_duplicates()

    # Use completeness averaging functions from audit_helpers to create daily, monthly, and annual dfs
    print("Data are undergoing daily, monthly, and annual averaging...", end="\n\n")
    day_df = _daily_comp(hr_df, config_dict, comp_threshold)
    month_df = _month_comp(day_df, config_dict, comp_threshold)
    annual_df = _annual_comp(month_df, config_dict, comp_threshold, month_gap_test)

    # Create a readable "formatted name" for annual periods and months for plot labeling 
    # (especially helpful when annual periods do not follow the calendar year)
    annual_period_starts = annual_df[config_dict["timestamp_col"]].drop_duplicates()
    annual_groups = dict(
        zip(
            annual_period_starts,
            annual_period_starts.dt.strftime("%m/%Y")
            + "-"
            + (annual_period_starts + pd.DateOffset(months=11)).dt.strftime("%m/%Y"),
        )
    )
    annual_df["Formatted_Name"] = annual_df[config_dict["timestamp_col"]].map(
        annual_groups
    )
    month_df["Formatted_Name"] = month_df[config_dict["timestamp_col"]].dt.strftime(
        "%m/%Y"
    )

    # Create network size (site count) per pollutant to reference later for network %s
    network_size = (
        day_df.groupby(config_dict["pollutant_col"])[config_dict["site_col"]]
        .nunique()
        .to_dict()
    )

    # Create site-specific data completeness heatmaps and get data use guidance messaging per pollutant
    guidance_msg_list = []
    for p in hr_df[config_dict["pollutant_col"]].unique():
        # Subset month_df to pollutant
        month_dfp = month_df[month_df[config_dict["pollutant_col"]] == p].reset_index(
            drop=True
        )

        # Subset annual_df to pollutant
        annual_dfp = annual_df[
            annual_df[config_dict["pollutant_col"]] == p
        ].reset_index(drop=True)

        # Generate site-specific heatmaps
        __ = _generate_site_heatmap(
            p,
            month_dfp,
            config_dict,
            comp_threshold,
            avg_period="Monthly",
            output_file_path=output_file_path,
        )
        annual_pv = _generate_site_heatmap(
            p,
            annual_dfp,
            config_dict,
            comp_threshold,
            avg_period="Annual",
            output_file_path=output_file_path,
        )

        # Generate data analysis guidance based on annual completeness
        guidance_msg_list += _create_annual_data_completeness_msg(
            p, annual_pv, comp_threshold, network_size
        )

    # If more than one site in input data, also create network-wide completeness heatmaps
    if max(network_size.values()) > 1:
        # Generate network completeness heatmaps
        _generate_network_heatmap(
            month_df,
            config_dict,
            comp_threshold,
            network_size,
            avg_period="Monthly",
            output_file_path=output_file_path,
        )
        _generate_network_heatmap(
            annual_df,
            config_dict,
            comp_threshold,
            network_size,
            avg_period="Annual",
            output_file_path=output_file_path,
        )

    # -- Review daily data completeness, generating network-level time series, and additional guiding text
    # Aggregate day_df to daily network completeness to use for further guidance messaging and plotting
    day_network = (
        day_df.groupby([config_dict["timestamp_col"], config_dict["pollutant_col"]])
        .agg(Complete_Site_Count=(config_dict["value_col"], "count"))
        .reset_index()
        .assign(
            Total_Site_Count=lambda d: d[config_dict["pollutant_col"]].map(
                network_size
            ),
            Network_Perct=lambda d: round(
                (d["Complete_Site_Count"] / d["Total_Site_Count"]) * 100
            ),
        )
    )

    # Make daily network completeness visual
    _generate_daily_comp_visual(
        day_network, config_dict, output_file_path, avg_period="Daily"
    )

    # Review daily network completeness for any major issues and add to output guidance text
    day_comp_issues_msg_list = _review_daily_comp_for_issues(day_network, config_dict)

    # Save out combined output message list
    intro_attention_msg_list = [
        textwrap.fill(
            "IMPORTANT: Before proceeding with analysis, also review data use guidance from the audit_performance_evaluation() tool for bias and precision information.",
            width=100,
        )
    ]
    annual_summary_msg_intro = ["Data completeness by pollutant and year:"]

    # If completeness threshold is less than default (75%), let user know that results 
    # should be reviewed with caution
    if comp_threshold < 75:
        intro_attention_msg_list += [
            "Warning: Chosen completeness threshold is less than default (75%) - review results with caution."
        ]
        intro_attention_msg_list = ["\n\n".join(intro_attention_msg_list)]

    _output_msg(
        [
            *intro_attention_msg_list,
            *annual_summary_msg_intro,
            *guidance_msg_list,
            *day_comp_issues_msg_list,
        ],
        output_file_path,
    )

    # Let user know where output plots and txt file was saved
    print(
        f'All completeness plots and the "Data Completeness Evaluation Summary.txt" have been saved to {output_file_path}.',
        end="\n\n",
    )
    # Status statement
    print("Data have undergone data completeness review.")

    # Prepare annual_df for output (add, reorganize, rename columns)
    annual_df = annual_df.drop(config_dict["timestamp_col"], axis=1).rename(
        columns={
            "Formatted_Name": "Annual_Period",
            config_dict["value_col"]: "Complete_Annual_Average",
        }
    )
    annual_df = annual_df[
        [
            config_dict["site_col"],
            config_dict["pollutant_col"],
            "Annual_Period",
            "Complete_Annual_Average",
        ]
    ]
    # Add site lat,lon information back in
    annual_df = annual_df.merge(coords, on=config_dict["site_col"], how="left")

    return annual_df


# --Internal functions used by audit_data_completeness_evaluation


# -- Check format of input fields
def _validate_inputs(df, config_dict, comp_threshold, output_file_path):

    # Check that completeness threshold is within accepted 60-100% range and correct format
    if comp_threshold < 60 or comp_threshold > 100:
        raise ValueError("comp_threshold can only be set between 60-100%.")

    elif not isinstance(comp_threshold, int) | isinstance(comp_threshold, float):
        raise TypeError(
            f"integer or float expected for comp_threshold, got {type(comp_threshold).__name__}"
        )

    # Output_file_path
    if not Path(output_file_path).exists():
        raise ValueError("Provided output_file_path does not exist.")

    # Check number of days in input dataset (assumed from date range)
    total_day_count = (
        df[config_dict["timestamp_col"]].max() - df[config_dict["timestamp_col"]].min()
    ).days
    # If less than half a year of data, warn user about usefulness of some outputs.
    if (total_day_count < 365 / 2) and (total_day_count >= 28):
        warnings.warn(
            "Dataset contains less than half a year of data. " \
            "Annual completeness evaulations may not be informative."
        )
    # If less than a month of data, stop code with ValueError
    elif total_day_count < 28:
        raise ValueError(
            "Dataset contains insufficient data for data completeness evaluation (less than 1 month)."
        )

    # Let user know that output figures may be hard to read if very large # of sites or large # of years
    if df[config_dict["site_col"]].nunique() > 100:
        print(
            "Output figure(s) may be hard to read due to large # of sites in input dataset.",
            end="\n\n",
        )


def _generate_site_heatmap(
    title_p, df, config_dict, comp_threshold, avg_period, output_file_path
):
    """
    df should be the output from _daily_comp, _month_comp, _annual_comp WITH a 'Formatted_Name'
    avg_period = Monthly, Annual, etc. string (for plot titles and file names)
    """

    # Pivot df, retaining same column order as in long format, and replace 
    # non NA values with 1 (Complete) and NaN with 0 (Incomplete) for easier heatmap plotting
    col_order = df.sort_values(
        by=config_dict["timestamp_col"]
    )[
        "Formatted_Name"
    ].unique()  
    # need to sort values, because df is grouped by site,date which 
    # can cause order issues if certain sites came online later
    df_pv = df.pivot(
        index=config_dict["site_col"],
        columns="Formatted_Name",
        values=config_dict["value_col"],
    )[col_order]
    df_pv[~df_pv.isna()] = 1
    df_pv = df_pv.fillna(0)

    # -- Generate site completeness heatmaps per groups of 12 
    # (to improve plot readability for large dataframes)

    # Set up heatmap legend and colors for plotting
    site_heatmap_colors = {0: "white", 1: "forestgreen"}
    site_heatmap_legend = [
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label="Complete",
            facecolor="forestgreen",
            edgecolor="black",
            linewidth=0.5,
        ),
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label="Incomplete",
            facecolor="white",
            edgecolor="black",
            linewidth=0.5,
        ),
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label=f"Data completeness\nthreshold: {comp_threshold}%",
            facecolor="white",
            edgecolor="white",
            linewidth=0.5,
        ),
    ]

    # Generate grouped plots
    _grouped_plotting(
        df_pv,
        group_size=12,
        comp_type="Site",
        avg_period=avg_period,
        heatmap_colors=site_heatmap_colors,
        legend=site_heatmap_legend,
        output_file_path=output_file_path,
        title_p=title_p,
    )

    return df_pv


def _generate_network_heatmap(
    df, config_dict, comp_threshold, network_size_dict, avg_period, output_file_path
):
    """
    df should be the output from _daily_comp, _month_comp, _annual_comp WITH a 'Formatted_Name'
    network_size_dict is a dictionary
    avg_period = Monthly, Annual, etc. string (for plot titles and file names)
    """

    # Compute network-level completeness per pollutant
    col_order = df.sort_values(
        by=config_dict["timestamp_col"]
    )[
        "Formatted_Name"
    ].unique()  
    # need to sort values, because df is grouped by 
    #site,date which can cause order issues if certain sites came online later
    df_network = (
        df.groupby(["Formatted_Name", config_dict["pollutant_col"]])
        .agg(Complete_Site_Count=(config_dict["value_col"], "count"))
        .reset_index()
        .assign(
            Total_Site_Count=lambda d: d[config_dict["pollutant_col"]].map(
                network_size_dict
            ),
            Network_Fraction=lambda d: d["Complete_Site_Count"] / d["Total_Site_Count"],
            Network_Category=lambda d: d["Network_Fraction"].apply(
                _assign_network_category
            ),
            Pollutant_Site_Count=lambda d: (
                d[config_dict["pollutant_col"]]
                + " ("
                + d["Total_Site_Count"].astype(str)
                + " sites)"
            ),
        )
    )  # used for network heatmap y axis label
    # Pivot dataframe for heatmap (retain same column order as in long format)
    df_network_pv = df_network.pivot(
        index="Pollutant_Site_Count",
        columns="Formatted_Name",
        values="Network_Category",
    )[col_order].fillna(0)
    # Create pivoted dataframe to annotate heatmap cells with actual network %s
    df_network_annot = df_network.pivot(
        index="Pollutant_Site_Count",
        columns="Formatted_Name",
        values="Network_Fraction",
    )[col_order].fillna(0)

    # Set up heatmap legend and colors for plotting
    network_heatmap_colors = {
        0: "white",
        1: "lightsteelblue",
        2: "royalblue",
        3: "navy",
    }
    network_heatmap_legend = [
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label="≥75%",
            facecolor="navy",
            edgecolor="black",
            linewidth=0.5,
        ),
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label="50-74%",
            facecolor="royalblue",
            edgecolor="black",
            linewidth=0.5,
        ),
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label="25-49%",
            facecolor="lightsteelblue",
            edgecolor="black",
            linewidth=0.5,
        ),
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label="<25%",
            facecolor="white",
            edgecolor="black",
            linewidth=0.5,
        ),
        patches.Rectangle(
            (0, 0),
            1,
            1,
            label=f"Data completeness\nthreshold: {comp_threshold}%",
            facecolor="white",
            edgecolor="white",
            linewidth=0.5,
        ),
    ]

    # Generate grouped plots
    _grouped_plotting(
        df_network_pv,
        group_size=12,
        comp_type="Network",
        avg_period=avg_period,
        heatmap_colors=network_heatmap_colors,
        legend=network_heatmap_legend,
        output_file_path=output_file_path,
        annot=df_network_annot,
        fmt=".0%",
    )


def _grouped_plotting(
    df,
    group_size,
    comp_type,
    avg_period,
    heatmap_colors,
    legend,
    output_file_path,
    annot=None,
    fmt=None,
    title_p="",
):
    """
    df should be pivoted (wide) dataframe
    comp_type = Network or Site string(for plot titles and file names)
    avg_period = Monthly, Annual, etc. string (for plot titles and file names)
    """

    i = 0
    while i < len(df.columns):
        c_start = df.columns[i]
        c_end = df.columns[min(len(df.columns) - 1, i + (group_size - 1))]
        df_grp = df.loc[:, c_start:c_end]
        if annot is not None:
            annot_grp = annot.loc[:, c_start:c_end]
        else:
            annot_grp = None

        # Get unique completeness values present in dataframe to correctly assign heatmap colors
        heatmap_values = pd.unique(df_grp.values.flatten()).astype(int)
        heatmap_values.sort()

        # Create title period based on group start and end
        if c_start != c_end:
            title_period = f"{c_start.split('-')[0]} to {c_end.split('-')[-1]}"  
            # split won't impact monthly c_start, c_end
        else:
            title_period = c_start
        title = f"{avg_period} {title_p} {comp_type} Completeness".replace(
            "  ", " "
        )  # remove any double spaces from blank title_p

        # -- Create heatmap
        fig, _ax = plt.subplots(figsize=(_get_figsize(df_grp)))
        plt.rcParams.update({"font.family": "serif", "font.serif": ["Arial"]})
        fontsize = _get_fontsize(df_grp)
        sns.heatmap(
            df_grp,
            cmap=[heatmap_colors[c] for c in heatmap_values],
            cbar=False,
            linewidths=0.25,
            linecolor="black",
            yticklabels=1,
            annot=annot_grp,
            annot_kws={"size": (fontsize - 2)},
            fmt=fmt,
        )
        plt.ylabel("")
        plt.xlabel("")
        plt.xticks(rotation=45, ha="center")
        plt.yticks(rotation=0)
        # Create site completeness legend with comp_threshold
        plt.legend(handles=legend, loc="center left", bbox_to_anchor=(1, 0.5))
        plt.title(title + f"\n{title_period}", fontsize=16)
        plt.tight_layout()
        plt.savefig(
            Path(output_file_path, title + f" {title_period.replace('/', '_')}.png"),
            dpi=300,
        )
        plt.close(fig)

        # Move on to next group for plotting
        i += group_size


# Set figure size and font size based on the number of rows and columns in dataframe
def _get_figsize(
    df, cell_width=0.8, cell_height=0.6, min_size=(6, 4), max_size=(30, 20)
):
    n_rows, n_cols = df.shape
    width = max(min_size[0], min(max_size[0], n_cols * cell_width))
    height = max(min_size[1], min(max_size[1], n_rows * cell_height))
    return (width, height)


def _get_fontsize(df, base_fontsize=12, min_fontsize=6, max_fontsize=12):
    n_rows, n_cols = df.shape
    scale_factor = max(n_rows, n_cols)
    fontsize = base_fontsize * (10 / scale_factor)  # 10 = "reference" grid size
    fontsize = max(min_fontsize, min(max_fontsize, fontsize))
    return fontsize


# Assign network completeness category based on a range of %s
def _assign_network_category(d):

    if (d >= 0) & (d < 0.25):
        cat = 0
    elif (d >= 0.25) & (d < 0.50):
        cat = 1
    elif (d >= 0.50) & (d < 0.75):
        cat = 2
    elif d >= 0.75:
        cat = 3
    else:
        cat = np.nan

    return cat


# -- Provide data use guidance based on annual data completeness per annual_period
def _create_annual_data_completeness_msg(p, df, comp_threshold, network_size_dict):
    """
    df should be pivoted annual_df output from _generate_site_heatmap() for 
    accurate data completeness guidance
    """
    # Start guidance message list
    msg_list = [f"{p} annual data completeness summary:"]

    # Loop through annual period completeness and provide data use guidance for seasonal analysis
    years = df.columns
    for year in years:
        # Provide both the # and list of complete sites per period in text
        comp_p_sites = df[df[year] == 1].index.tolist()
        total_p_sites = network_size_dict[p]

        if len(comp_p_sites) >= 1:
            msg_list += [
                f"- {year}: {len(comp_p_sites)} out of {total_p_sites} site(s) in your network have complete {p} data for this year"
            ]
            msg_list += [f"Complete sites: {', '.join(comp_p_sites)}"]
        else:
            msg_list += [
                f"- {year} - no sites meet the data completeness threshold ({comp_threshold}%)."
            ]

        # If end of annual period is in the future, add note to end of guidance.
        if pd.to_datetime(year.split("-")[-1]) > datetime.datetime.now():
            msg_list += ["Note: the end of this period is in the future."]

    return ["\n".join([textwrap.fill(msg, width=100) for msg in msg_list])]


# -- Create time series of daily network completeness across all pollutants
def _generate_daily_comp_visual(df, config_dict, output_file_path, avg_period):

    # Set up figure
    fig, ax = plt.subplots(figsize=(10, 7))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Arial"]})

    dfn = df.copy().pivot(
        index=config_dict["timestamp_col"],
        columns=config_dict["pollutant_col"],
        values="Network_Perct",
    )

    # If more than one pollutant and all pivoted data columns are equal 
    # (i.e., completeness across pollutants doesn't vary), show just one line; 
    # otherwise outputs are all overlaid
    if (len(dfn.columns) > 1) & (dfn.eq(dfn.iloc[:, 0], axis=0).all().all()):
        dfn = dfn.iloc[:, [0]].rename(
            columns={dfn.columns[0]: "All Pollutants"}
        )  # Take first column and rename to "All Pollutants"

    # Loop through pollutants and add to plot
    for p in dfn.columns:
        plt.plot(dfn.index, dfn[p], label=p, linestyle="-", linewidth=2)

    # Add shaded green area from 75% - 100% to show ideal threshold for 
    # network data completeness (not based on comp_threshold)
    transf = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    comp_patch = patches.Rectangle(
        (0, 75), 1, 25, facecolor="forestgreen", alpha=0.2, transform=transf
    )
    ax.add_patch(comp_patch)
    # Add other plotting elements
    plt.ylabel("Network Completeness (%)", fontsize=14)
    plt.yticks(fontsize=12)
    plt.ylim(
        [-5, 105]
    )  # leave some room below and above realistic y% limits for better readability
    plt.xticks(fontsize=10, rotation=45)
    # Number of days (n) to space x-axis tick marks by to consistently have 10 tick marks
    n = ((dfn.index.max() - dfn.index.min()).days) / 10
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=round(n)))
    ax.xaxis.set_major_formatter(DateFormatter("%Y-%m-%d"))
    # Add annotation explaining "network %" concept
    ax.annotate(
        "Network % based on number of unique sites per pollutant in input dataframe.",
        (0.3, 0.5),
        fontsize=8,
        xycoords="axes points",
    )
    # Add completeness patch to legend handles and labels
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        patches.Rectangle(
            (0, 0), 1, 1, facecolor="forestgreen", linewidth=0.5, alpha=0.4
        )
    )
    labels.append("Ideal Network\nCompleteness Zone\n(>=75%)")
    plt.legend(handles=handles, labels=labels, fontsize=12, ncol=2)
    # Add title and save out plot
    title = f"{avg_period} Network Completeness"
    plt.suptitle(title, fontsize=16, y=0.98)
    plt.title("(% of sites with complete data)", fontsize=12)
    plt.tight_layout()
    plt.savefig(Path(output_file_path, title + " Time Series.png"), dpi=300)
    plt.close(fig)


# -- Review daily completeness for issues of high variability and large network-wide data gaps
def _review_daily_comp_for_issues(df, config_dict):
    # TODO: pass daily means by pollutant and move data aggregation and summary here
    """
    df is a summary of daily data completness (total number of sites, number of complete sites, and %)
    """

    min_date = df[config_dict["timestamp_col"]].min().strftime("%Y-%m-%d")
    max_date = df[config_dict["timestamp_col"]].max().strftime("%Y-%m-%d")
    print(
        textwrap.fill(
            f"Reviewing daily data for data completeness issues across dataset range ({min_date} - {max_date})...",
            width=100,
        ),
        end="\n\n",
    )

    msg_list = []
    # -- Issue Check #1 - Check for pollutants with high data completeness variability (CV >= 30%)
    cv = round(
        df.groupby(config_dict["pollutant_col"])["Network_Perct"].std()
        / df.groupby(config_dict["pollutant_col"])["Network_Perct"].mean(),
        2,
    )
    cv_check = (
        cv[cv >= 0.30].reset_index().rename(columns={"Network_Perct": "Network_CV"})
    )
    # Add any pollutants with high completeness variability to msg_list with data review guidance
    if not cv_check.empty:
        msg_list += [
            "Daily network data completeness is noticeably variable for the following pollutants:"
        ]
        for __, row in cv_check.iterrows():
            msg_list += [
                f"- {row[config_dict['pollutant_col']]} (CV : {round(row['Network_CV'] * 100)}%)"
            ]
        msg_list += [(
                "Recommend reviewing this data for issues in device powering, data communication, "
                "or data processing to determine cause of data completeness variability."
        )]
        msg_list += [
            "Variability may also be due to natural changes in network size (e.g., adding more sites)."
        ]

    # -- Issue Check #2a - For each pollutant, check for days where no sites in the network were complete
    zero_check = df[df["Network_Perct"] == 0]
    # Add pollutants that had network-wide incomplete data and cumulative # of days when 
    # this occurred to msg_list with data review guidance
    if not zero_check.empty:
        msg_list += [
            "There were network-wide data completeness issues (i.e., all sites incomplete) for the following pollutants:"
        ]
        zero_count = (
            zero_check.groupby(config_dict["pollutant_col"])
            .agg(Day_Count=("Network_Perct", "count"))
            .reset_index()
        )
        for __, row in zero_count.iterrows():
            pz = row[config_dict["pollutant_col"]]
            n_z_days = row["Day_Count"]
            msg_list += [f"- {pz} ({n_z_days} day(s))"]

        # -- Issue Check #2b - If there are multiple pollutants in dataset, 
        # check for days when all pollutants and all sites were incomplete
        n_pol = df[config_dict["pollutant_col"]].nunique()
        if n_pol > 1:
            zero_all_check = zero_check.groupby(config_dict["timestamp_col"])[
                "Network_Perct"
            ].count()
            zero_all_count = zero_all_check[zero_all_check == n_pol].reset_index()

            # List the days where these network & pollutant-wide completeness issues occurred
            if not zero_all_count.empty:
                msg_list += [
                    "There were also network-wide data completeness issues across all pollutants on the following days:"
                ]
                msg_list += [
                    f"{', '.join(zero_all_count[config_dict['timestamp_col']].dt.strftime('%Y-%m-%d').tolist())}"
                ]

        msg_list += [(
            "Recommend reviewing this data for issues in device powering, data communication, "
            "or data processing to determine cause of network-wide data incompleteness."
        )]

    # If no issues found in these checks, add this to msg_list
    if msg_list:
        msg_list.insert(
            0,
            f"Network-wide data completeness issues across dataset range ({min_date} - {max_date}):",
        )
    else:
        msg_list += ["No network-wide data completeness issues found."]

    return ["\n".join([textwrap.fill(msg, width=100) for msg in msg_list])]


# -- Combine a list of messages (data use guidance) for output to text file
def _output_msg(msg_list, output):
    """
    msgs_list should be a list of messages in the order that they should appear in an output txt file

    """

    combined_msg = "\n\n".join(msg_list)

    # Save combined output messages to a text file
    summary_text_file = Path(output, "Data Completeness Evaluation Summary.txt")
    with open(summary_text_file, "w") as f:
        print(combined_msg, file=f)
