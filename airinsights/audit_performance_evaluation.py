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

import pandas as pd
import numpy as np
from pyproj import Geod
from scipy import stats
import warnings
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns
from pathlib import Path
from airinsights.helpers import _validate_hourly
from matplotlib.lines import Line2D
import matplotlib.patches as patches
from airinsights.audit_helpers import _daily_comp, performance_metric_criteria


def audit_performance_evaluation(input_data : pd.DataFrame,
                    config_dict : dict,
                    eval_comp_dist_km : int | float = 1.5,
                    regulatory_sites : list = [],
                    output_file_path :  str = None
                    ):
    """Comprehensive data quality evaluation based on 1) major data distribution review (hourly) and 
        2) site comparisons to inform bias and precision (daily).


    Parameters
    ----------
    input_data : pd.DataFrame
        A pandas DataFrame containing hourly AQ data that was read using one of the helpers.read_aqdata_[x] routines.
    
    config_dict : dict
         A dictionary containing input_data parameters that was read using one of the helpers.read_aqdata_[x] routines.
    
    eval_comp_dist_km : int | float, optional
        max evaluation distance for nearest neighbor comparisons(km). Default or user-defined. int or float
        Note: All possible site comparisons will be performed, but final network-level bias and precision guidance ('evaluation') will be based on data from comparisons within the provided or default comparison distance.
        If no site comparisons within the evaluation comparison distance are available, all comparison data will be used to inform bias and precision guidance with a warning to evaluate results with caution.
    
    regulatory_sites : list, optional
        List of regulatory sites to compare against other sites for bias calculations. If empty (default), bias cannot be estimated.
        Regulatory data should be present alongside sensor data in input_data.
    
    output_file_path : str, optional
        The file path where output .csv and .txt files should be saved. If None (default), nothing is saved.
    

    Returns
    -------

    network_performance : pd.DataFrame
        A pandas dataframe containing median network performance evaluation results per pollutant:
            
            **Pollutant**: Pollutant evaluated
            
            **Evaluation**: Bias or precision evaluation category (metric grouping)
            
            **Metric**: Metric calculated (R-squared, slope, intercept, or COD)
            
            **Median Result**: median result per metric across all evaluation site comparisons in network
            
            **Site Pair Count**: Number of unique evaluation site comparisons that went into the network median result
            
            **Comparison Days**: # of comparison days that went into the metric calculation for the network median result
            
            **Median Comparison Distance (km)**: median evaluation site comparison distance across data that informed the network median result
            
            **Min Comparison Distance (km)**: minimum evaluation site comparison distance across data that informed the network median result

            **Max Comparison Distance (km)**: maximum evaluation site comparison distance across data that informed the network median result
            
            **Meets Criteria**: Whether the network median result meets performance metric criteria. For contextualized bias and precision evaluation results, see Performance Evaluation Summary.txt

            **Start Date**: first date of data evaluated for the pollutant

            **End Date**: last date of data evaluated for the pollutant

    site_performance : pd.DataFrame
        A pandas dataframe containing median evaluation results per site and pollutant. 
        Also saves as Site Median Evaluation Results.csv to output_file_path if provided. 
        Contains the following columns:
       
            **Pollutant**: Pollutant evaluated
           
            **Site**: site in input_data
            
            **Evaluation**: Bias or precision evaluation category (metric grouping)
            
            **Metric**: Metric calculated (R-squared, slope, intercept, or COD) 
            
            **Median Result**: Median result per metric across all evaluation site comparisons per site
            
            **Site Pair Count**: Number of unique evaluation site comparisons that went into the site median result
            
            **Comparison Days**: # of comparison days that went into the metric calculation for the site median result
            
            **Median Comparison Distance (km)**: median evaluation site comparison distance across data that informed the site median result

    pairwise_performance : pd.DataFrame
        A pandas DataFrame of bias and precision results per site comparison (all comparison distances). 
        Also saves to All Site Comparison Results.csv to output_file_path if provided. 
        Contains the following columns:
            
            **Pollutant**: Pollutant evaluated
           
            **Site**: site in input_data (will not include regulatory, if present in function input)
            
            **Comparison Site**: site compared to (will include regulatory, if present in function input)
            
            **Evaluation**: Bias or precision evaluation category (metric grouping)
            
            **Metric**: Metric calculated (R-squared, slope, intercept, or COD) 
         
            **Result**: Result of metric calculation for site comparison
            
            **Comparison Days**: # of comparison days that went into the metric calculation for the site pair comparison
            
            **Distance (km)**: Distance between the site pair

            **Included in Summary**: Whether the site pair comparison included in the site and network median results and guidance summary.
    
    Notes
    -----
    
    Both Site Median Evaluation and All Site Comparison Results tables are helpful for investigating 
    any sites with issues highlighted in Performance Evaluation Summary.

    Performance Evaluation Summary is printed (also saved as Performance Evaluation Summary.txt to output_file_path if specified).
    It includes text summarizing bias and precision results with data use guidance.
    It will also highlight any issue sites that were flagged during data distribution review or median site performance review.
    
    To plot performance evaluation results use plot_performance(network_performance,pairwise_performance) on function outputs.

    """
    
    # Copy input data and exclude non-hourly data (if any)
    hr_df = _validate_hourly(input_data, config_dict)
    
    # Unique sites
    sites = hr_df[config_dict['site_col']].unique()
    
    # Validate function inputs and check if can do either of the performance evaluations (and output updated eval site lists)
    do_bias_eval, do_prec_eval, regulatory_sites, prec_sites = _validate_inputs(config_dict, eval_comp_dist_km, 
                                                                                sites, regulatory_sites, output_file_path)
    # Proceed if any of the performance evaluations are possible
    if do_bias_eval | do_prec_eval:
        
        # Average hr_df to daily
        day_df = _daily_comp(hr_df, config_dict,comp_threshold=75)
        
        # Create table of site pair distances (use input data since it has lat,lon columns)
        site_distance_lookup = _create_site_distance_lookup(hr_df,config_dict)
        
        #--Step 1) - Perform bias and precision calculations
        bias_df = _calculate_bias_metrics(do_bias_eval,day_df, sites, regulatory_sites, config_dict)
        prec_df = _calculate_precision_metrics(do_prec_eval,day_df, config_dict,prec_sites)
        
        #--Step 2) - Organize outputs of bias and precision evaluation into full_result_df
        id_cols = ['Pollutant','Site','Comparison Site','Evaluation','Comparison Days']
        full_result_df = (pd.concat([bias_df,prec_df],axis=0)
                           .melt(id_vars = id_cols,var_name = 'Metric',value_name='Result')
                           .dropna(subset='Result') # remove any rows where the result is NA (metric wasn't calculated for this pair, no data, or data was all negative for COD)
                           .merge(site_distance_lookup,on=['Site','Comparison Site']) # merge with site pair distances
                           .sort_values(by = ['Pollutant','Site','Comparison Site','Evaluation'])
                           [['Pollutant','Site','Comparison Site','Evaluation','Metric','Result', # reorder columns to match standard format
                             'Comparison Days','Distance (km)']]
                           .reset_index(drop=True)
                           .pipe(_evaluate_distance,eval_comp_dist_km)) # Check site pairs against evaluation distance and add Eval Bool column
        full_result_df['Result'] = round(full_result_df['Result'],2) # Round results to two decimal places
        
        #--Step 3) - Summarize results into site and network medians
        eval_to_metric_dict = (full_result_df[['Evaluation','Metric']].drop_duplicates()
                               .set_index('Metric').to_dict()['Evaluation'])
        # Create site_median from full_result_df
        site_median_df = _create_site_summary(full_result_df,config_dict,eval_to_metric_dict)
        # Subset full_results_df to just unique site comparisons for remainder of dfs (i.e., not keeping both site a vs. site b AND site b vs. site a)
        unique_result_df = full_result_df.copy()
        unique_result_df['Site Pair'] = unique_result_df[['Site','Comparison Site']].values.tolist()
        unique_result_df['Site Pair'] = unique_result_df['Site Pair'].apply(lambda x: tuple(sorted(x))) # unique key per pair
        unique_result_df = unique_result_df.drop_duplicates(subset = ['Pollutant','Metric','Site Pair'])
        # Creates network-median df from unique_result_df
        network_median_df = _create_network_summary(unique_result_df,config_dict,eval_to_metric_dict,performance_metric_criteria)
        
        #-- Step 4) Evaluate results against performance criteria and build data use guidance
        all_p = hr_df[config_dict['pollutant_col']].unique() #list of all pollutants, used in messaging
        # Creates data use guidance msg from network median bias results (and summary_df for _site_median_issues)
        bias_msg, bias_summary_df = _create_bias_guidance(network_median_df,eval_comp_dist_km,all_p)
        # Creates data use guidance msg from site median precision results (and summary_df for _site_median_issues)
        prec_msg, prec_summary_df = _create_precision_guidance(network_median_df,eval_comp_dist_km,all_p,performance_metric_criteria)
        # Create msg describing any issue sites from review of individual site median results
        performance_summary_df = pd.concat([bias_summary_df,prec_summary_df],axis=0)
        problem_sites_msg = _site_median_issues(site_median_df,performance_metric_criteria,performance_summary_df)

        #--Step 5) - Merge all bias and precision messages
        # Add msg reminding user what evaluation comparison distance was used before showing the bias and precision guiding text
        eval_comp_dist_msg = [f"Evaluation comparison distance set at {eval_comp_dist_km}km.\n"
        "Note: Evaluations are based on available data, and actual evaluation comparison distances may be greater (these are listed below, where relevant)."]
        # Add msg letting user know where to find all comparison results
        note_msg = ["Note: Site-specific bias and precision results (regardless of site comparison distance) can be "
                        "reviewed in the All Site Comparison Results table"]
        # Create full_msg list and join msgs with line breaks for readability
        eval_msg = ['\n\n'.join(eval_comp_dist_msg + bias_msg + prec_msg + note_msg + problem_sites_msg)]
        
        #--Step 6) - Add date range to network_median_df (used in plotting)
        date_range = (day_df.groupby(config_dict['pollutant_col'])[config_dict['timestamp_col']]
                           .agg(['min', 'max']).rename(columns={'min':'Start Date','max':'End Date'}))
        network_median_df = network_median_df.merge(date_range,left_on='Pollutant',right_index=True)

        # format columns in output
        full_result_df['Distance (km)'] = full_result_df['Distance (km)'].map(lambda x: f"{x:.{2}f}")
        full_result_df = full_result_df.rename(columns={'Eval Bool':'Included in Summary'}) # keep column for output (needed in plotting)
        
    # Return empty dfs and eval_msg if could not perform bias and precision evaluation
    else:
        network_median_df = (pd.DataFrame(columns = ['Pollutant', 'Evaluation', 'Metric', 'Median Result', 'Site Pair Count',
           'Comparison Days', 'Median Comparison Distance (km)',
           'Min Comparison Distance (km)', 'Max Comparison Distance (km)',
           'Meets Criteria', 'Start Date', 'End Date']))
        site_median_df = pd.DataFrame(columns = ['Pollutant','Site','Evaluation','Metric','Median Result','Site Pair Count',
                                                 'Comparison Days','Median Comparison Distance (km)'])
        full_result_df = pd.DataFrame(columns = ['Pollutant','Site','Comparison Site','Evaluation','Metric','Result',
                                                 'Comparison Days','Distance (km)','Included in Summary'])
        eval_msg = []
    
    #--Step 7) - Review hourly data distribution for any individual site issues and create guiding msg 
    dist_msg = _distribution_msg(hr_df,config_dict)
    
    #--Step 8) Print full guidance text (distribution msg and any performance eval msgs) 
    for msg in eval_msg + dist_msg:
        print(msg, end='\n\n')

    #--Step 9) Save out results tables and guidance text if output_file_path is provided
    if output_file_path is not None:
        if not site_median_df.empty:
            site_median_df.to_csv(Path(output_file_path,'Site Median Evaluation Results.csv'),index=False)
        if not full_result_df.empty:
            full_result_df.drop('Included in Summary',axis=1).to_csv(Path(output_file_path,'All Site Comparison Results.csv'),index=False)
        _write_audit_output_msg_file([eval_msg,dist_msg], output_file_path)
        print(f'The "Performance Evaluation Summary.txt" and any results tables have been saved to {output_file_path}.',end='\n\n')

    # Status statement
    print('Data have undergone performance evaluation. Plot results with plot_performance().')
    
    return network_median_df, site_median_df, full_result_df

def plot_performance(network_performance : pd.DataFrame,
                     pairwise_performance : pd.DataFrame,
                     output_file_path : str = None):
    """Plots performance evaluation results per pollutant as strip plots (one subplot per metric), using the
    network_performance and pairwise_performance returned from audit_performance_evaluation().
    
    Parameters
    ----------
    network_performance : pd.DataFrame
        The network_performance returned by audit_performance_evaluation().
    
    pairwise_performance : pd.DataFrame
        The pairwise_performance returned by audit_performance_evaluation().
    
    output_file_path : str, optional
        Folder where plots should be saved. If None (default), plots are not saved.
    
    Returns
    -------
    dict
        Matplotlib figures keyed by pollutant.
    """

    if output_file_path is not None and not Path(output_file_path).exists():
        raise ValueError('Provided output_file_path does not exist.')
    
    # Define upfront what metrics have a set 0-1 possible range for y-axis range (i.e., should not consider data's range)
    static_y_range_metrics = ['R-squared','COD']

    # Subset pairwise_performance to just unique site comparisons for remainder of dfs (i.e., not keeping both site a vs. site b AND site b vs. site a)
    df = pairwise_performance.copy()
    df['Site Pair'] = df[['Site','Comparison Site']].values.tolist()
    df['Site Pair'] = df['Site Pair'].apply(lambda x: tuple(sorted(x))) # unique key per pair
    df = df.drop_duplicates(subset = ['Pollutant','Metric','Site Pair'])
    
    figs = {}
    for p in df['Pollutant'].unique():
        
        # Subset to pollutant
        pdf = df[df['Pollutant'] == p]
        ndf = network_performance[network_performance['Pollutant']==p]
    
        # Get list of evaluation categories and metrics calculated per pollutant
        evaluation_categories = pdf['Evaluation'].unique()
        metrics = pdf['Metric'].unique()
        date_min = ndf['Start Date'].min().strftime('%Y-%m-%d')
        date_max = ndf['End Date'].max().strftime('%Y-%m-%d')
    
        #-- Set up figure dimensions and font (dependent on number of subplots)
        plt.rcParams.update({"font.family" : "serif",'font.serif':['Arial']})
        plot_count = len(metrics) # Number of metrics = number of subplots
        plot_w = 3 # Fixed subplot width (inches)
        left_in, right_in = 1.0, 2.0 # Fixed margins for legend (inches)
        fig_w = (plot_count * plot_w) + left_in + right_in # Figure width based on plot size and margins (inches)
        fig_h = 7
        fig = plt.figure(figsize=(fig_w,fig_h),layout='constrained')
        
        # Loop through metrics and add strip plot to figure
        for i in range(0,len(metrics)):
            
            # Set up subplots based on number of metrics
            ax = plt.subplot(1,plot_count,i+1)
            
            # Subset data to metric
            m = metrics[i]
            df_plot = pdf[pdf['Metric'] == m]
            n_plot = ndf[ndf['Metric'] == m]
            
            # Map eval bool column to categories that will be plotted
            df_plot['Included in Summary'] = np.where(df_plot['Included in Summary'],'Eval','Other')
            
            # Define x-axis and y-axis range
            min_x, max_x = -1,1
            m_min, m_max = performance_metric_criteria[m]
            if m in static_y_range_metrics:
                min_y,max_y = 0,1
            # Slope and intercept have an undefined range, so min,max based on mix of data and metric range
            else:
                min_y = min(m_min,min(df_plot['Result'])) - 0.5
                max_y = max(m_max,max(df_plot['Result'])) + 0.5
            
            # Plot data and configure subplots
            sns.stripplot(df_plot,hue='Included in Summary',y='Result',size=10,palette = {'Eval':'cornflowerblue','Other':'grey'},edgecolor='white',linewidth=1,legend=False,dodge=True)
            plt.ylabel(m,fontsize=16,weight='bold')
            plt.yticks(fontsize=15)
            plt.ylim([min_y,max_y])
            ax.set_xlim([min_x,max_x])
            plt.legend([]) # leave legends per plot
            plt.xticks([]) # leave x ticks blank
            # Add green shading to indicate metric criteria range
            rect = Rectangle((-1,m_min), 2, (m_max-m_min), color='forestgreen',alpha=0.1)
            ax.add_patch(rect)
            # Include network median results on plot as a horizontal line and comparison distance median and range
            for _,row in n_plot.iterrows():
                ax.hlines(row['Median Result'],color='cornflowerblue',linestyle='dashed',linewidth=2,xmin=min_x,xmax=max_x)

        # Create a custom legend describing each plot element
        custom_legend = [patches.Rectangle((0,0),1,1,facecolor='forestgreen',linewidth=0.5,alpha=0.4,label = 'Ideal Result Range' ),
                         Line2D([0], [0],color='cornflowerblue', lw=3,linestyle='dashed',label = 'Network Median'),
                         Line2D([0], [0], marker='o', color='cornflowerblue',linestyle='', markersize=10, label = 'Site Comparisons\n(in network eval)')]
        # Include legend marker for other site comparisons if present in data
        if df_plot['Included in Summary'].nunique()>1:
            custom_legend.append(Line2D([0], [0], marker='o', color='grey',linestyle='', markersize=10, label = 'Site Comparisons\n(outside network eval)'))
        fig.legend(handles=custom_legend,fontsize=12,loc='outside right upper')
        sns.move_legend(ax,"upper left",bbox_to_anchor=(1,1))
        # Add additional information in plot subtext
        sub_text = [f'Date range: {date_min} - {date_max}']
        if 'Bias' in evaluation_categories:
            med_dist = ndf[ndf['Evaluation']=='Bias']['Median Comparison Distance (km)'].unique()[0]
            sub_text += [f"Bias: R-squared, slope, and intercept results from comparison to regulatory sites ({med_dist}km median eval distance)."]
        if 'Precision' in evaluation_categories:
            med_dist = ndf[ndf['Evaluation']=='Precision']['Median Comparison Distance (km)'].unique()[0]
            sub_text += [f'Precision: COD results from comparison to other sites ({med_dist}km median eval distance).']
        fig.supxlabel('\n'.join(sub_text),x = 0.01,ha='left',fontsize=10) 
        # Set up figure title and layout depending on the number of plots
        if plot_count>1:
            title = f'Performance Evaluation Results for {p}'
            fig.suptitle(title,fontsize=16)
        else:
            title = f'Performance Evaluation Results\nfor {p}' #break into two lines to save plot room
            plt.title(title,fontsize=16) # suptitle doesn't work well with just one plot

        # Save out figure if output_file_path is provided
        if output_file_path is not None:
            plt.savefig(Path(output_file_path,f'Daily Performance Evaluation Results for {p}.png'),dpi=300)

        # Compile figs dictionary for return
        figs[p] = fig
        plt.close(fig)

    if output_file_path is not None:
        print(f'{len(figs)} performance evaluation plots have been saved to {output_file_path}.')

    return figs

# Future work: consider showing median network R-squared and COD per month to detect any seasonal variability


#-- Internal functions used by audit_performance_evaluation()

def _validate_inputs(config_dict,eval_comp_dist_km,sites,regulatory_sites,output_file_path):
    
    # Validate format and value of eval_comp_dist_km
    _validate_distance(eval_comp_dist_km)
    
    # Check that output_file_path exists (if specified)
    if output_file_path is not None and not Path(output_file_path).exists():
        raise ValueError('Provided output_file_path does not exist.')
    
    # Validate whether bias or precision evaluations can be performed (will also update regulatory_sites list based on available data and rules)
    do_bias_eval, reg_sites = _validate_bias_inputs(sites, regulatory_sites, config_dict['site_col'])
    do_prec_eval, prec_sites = _validate_precision_inputs(sites,reg_sites)
        
    return do_bias_eval, do_prec_eval, reg_sites, prec_sites

#-- Validate distance format and value
def _validate_distance(dist):
    #1. check data type of distance
    if not isinstance(dist, (int,float)): 
        raise TypeError(f"integer or float expected for comparison distance, got {type(dist).__name__}.")
    #2. check magnitude of distance
    if dist >= 1000:
        # Set warning if comparison distance is very high (user may want to compare across entire large network, so just throw warning)
        warnings.warn(f'Comparison distance is set very high ({dist}km), check whether set in correct units (kilometers).')


#-- Check that regulatory sites can be used for bias calculations
def _validate_bias_inputs(sites,regulatory_sites,site_col):
    
    #1. Check data type of regulatory_sites
    if not isinstance(regulatory_sites, list):
        raise TypeError(
            f"List expected for regulatory_sites, got {type(regulatory_sites).__name__}"
        )
    
    if len(regulatory_sites)>0:
        #2. Check that regulatory sites are in the provided dataset
        matched_sites = set(regulatory_sites) & set(sites)
        if not matched_sites:
            raise ValueError(
                f"None of the user-specified regulatory_sites are present in input data "
                f"{site_col} column."
            )
        #3. Check if any regulatory sites are missing from the dataset but were present in the input
        elif len(matched_sites) < len(regulatory_sites):
            missing_sites = set(regulatory_sites) - matched_sites
            warnings.warn(
                "The following regulatory sites are not present in the data but were provided: "
                f"{', '.join(missing_sites)}")
        
        regulatory_sites = list(matched_sites) # update regulatory site list to only include available ones
        
        #4. Check for only regulatory sites in input
        bias_evaluation = True
        if len(matched_sites) == len(sites):
            warnings.warn(
                'Cannot complete bias evaluation. Data has regulatory sites but no non-regulatory sites. '
                'Both are required for comparison in bias calculation.'  
            )
            bias_evaluation = False
            regulatory_sites = [] # leave regulatory_sites list empty since this distinction is not relevant for rest of analysis

    else:
        bias_evaluation = False
        warnings.warn(
            'Cannot complete bias evaluation. No regulatory sites provided.')
        
    return bias_evaluation, regulatory_sites

#-- Check that there is at least one site pair for precision comparison (excluding regulatory sites)
def _validate_precision_inputs(sites,regulatory_sites):
    
    prec_sites = list(set(sites) - set(regulatory_sites))

    prec_evaluation = True
    if len(prec_sites)<=1:
        warnings.warn('Cannot complete precision evaluation. At least one valid site pair is required (not including reg to non-reg site pairs)')
        prec_evaluation = False
        
    return prec_evaluation, prec_sites

# Create lookup table with site pairs and associated km distances
def _create_site_distance_lookup(df,config_dict):
    '''
    df should be input_data (i.e., contain lat,lon columns)
    
    '''
    # Create df of all possible site pairs and calculate distance between each pair in kilometers using geopy
    lat = config_dict['lat_col']
    lon = config_dict['lon_col']
    site_col = config_dict['site_col']
    site_latlon = df[[site_col,lat,lon]].drop_duplicates().reset_index(drop=True)
    site_pair_lookup = site_latlon.join(site_latlon,how="cross",lsuffix='',rsuffix='_Comparison')
    wsg84 = Geod(ellps='WGS84')
    site_pair_lookup['Distance (km)'] = (wsg84.inv(site_pair_lookup[lon].to_numpy(),site_pair_lookup[lat].to_numpy(),
                                                 site_pair_lookup[lon + '_Comparison'].to_numpy(),site_pair_lookup[lat + '_Comparison'].to_numpy())
                                       [-1]/1000) # take distance output (last output of inv) and convert to km

    # Drop lat lon columns and rename columns to match standard naming across other dataframes
    site_pair_lookup = (site_pair_lookup.rename(columns = {site_col:'Site',site_col + '_Comparison' : 'Comparison Site'})
                        [['Site','Comparison Site','Distance (km)']])
    
    return site_pair_lookup

   
#-- Identify sites with major hourly data distribution issues, where 15th percentile is less than or equal to zero (no units)
def _distribution_msg(df,config_dict):
    '''
    df should be input_data (i.e., contain hourly data)
    
    '''
    # Calculate .15 quantiles (15th percentile)
    quantiles = df.groupby([config_dict['site_col'],config_dict['pollutant_col']])[config_dict['value_col']].quantile(.15).reset_index()
    quantiles = quantiles[quantiles[config_dict['value_col']]<=0]
    
    # Create associated guiding text
    if not quantiles.empty:
        msg_list = ['The following sites and pollutants were flagged during data distribution evaluation '
                    '(15th percentile ≤ 0):']
        for _,row in quantiles.iterrows():
            site = row[config_dict["site_col"]]
            pollutant = row[config_dict["pollutant_col"]]
            percentile_15 = row[config_dict["value_col"]]
            msg_list+=[f" - Site {site} - {pollutant} (15th percentile = {percentile_15:.4f})"]
        msg_list+=["This could be caused by a couple of issues: calibration data included in dataset, data below minimum detection limit (MDL) is being set to zero, baseline data issues, etc."]
        msg_list+=["Recommend reviewing these sites and pollutants for these issues."]
    else:
        msg_list = ['No sites with issues were detected during the review of hourly distribution data for a 15th percentile ≤ 0.']
    
    return ["\n".join(msg_list)]


def _calculate_bias_metrics(do_eval,df,sites,regulatory_sites,config_dict):
    '''
    df should contain daily data
    '''
    # Only proceed with bias calculations if do_eval is True, else return empty dataframe
    if do_eval:
    
        # To reference
        pollutant_col = config_dict['pollutant_col']
        timestamp_col = config_dict['timestamp_col']
        site_col = config_dict['site_col']
        value_col = config_dict['value_col']
        # Get list of non reference sites
        nonreg_sites = set(sites) - set(regulatory_sites)
    
        results = []
        for p in df[pollutant_col].unique():

            #create pollutant-specific matrix and pivot
            dfp = df[df[pollutant_col]==p].pivot(index=timestamp_col,columns=site_col,values=value_col)
            
            # Subset site lists based on what's available per pollutant
            p_nonreg_sites = [nr for nr in nonreg_sites if nr in dfp.columns]
            p_reg_sites = [r for r in regulatory_sites if r in dfp.columns]

            #for each reference site column
            for reg in p_reg_sites:         
                
                #for each non-reference site column
                for nonreg in p_nonreg_sites:
                    
                    #do the linear regression and save statistics
                    res = stats.linregress(dfp[reg], dfp[nonreg],nan_policy='omit')
                    results.append({
                        "Pollutant": p,
                        "Site": nonreg,
                        "Comparison Site": reg,
                        "Comparison Days": len(dfp[[reg,nonreg]].dropna()),
                        "Slope": res.slope,
                        "Intercept": res.intercept,
                        "R-squared": res.rvalue**2,
                    })
        summary_df = pd.DataFrame(results)
        
        # Add Evaluation = Bias column in dataframe and pivot to long format
        summary_df['Evaluation'] = 'Bias'

    else:
        summary_df = pd.DataFrame()

    return summary_df


def _calculate_precision_metrics(do_eval,df,config_dict,non_reg_sites):
    '''
    df should contain daily data 
    
    '''
    # Only proceed with precision calculations if do_eval is True, else return empty dataframe
    if do_eval:
    
        # To reference
        pollutant_col = config_dict['pollutant_col']
        timestamp_col = config_dict['timestamp_col']
        site_col = config_dict['site_col']
        value_col = config_dict['value_col']
        
        # NaN negative data from comparison (breaks COD calculation)
        df_prec = df.copy()
        df_prec[df_prec[value_col]<0] = np.nan
        
        # Perform precision calculations on only non-regulatory sites (if mix of reg and non reg present)
        df_prec = df_prec[df_prec[site_col].isin(non_reg_sites)]
        
        summary_df = pd.DataFrame()
        
        for p in df[pollutant_col].unique():
            
            # Subset to pollutant and pivot
            dfp = df_prec[df_prec[pollutant_col]==p].pivot(index=timestamp_col,columns=site_col,values=value_col)
            
            # Get number of valid comparison days per pair (used in COD calculation below)
            valid_days = dfp.notna().astype(int) # mask version of pivoted daily data (0 = not valid, 1 = valid)
            comparison_days = valid_days.T @ valid_days # matrix multiplication of valid_days to get correct sum of valid comparison days per site pair
            
            for col in dfp.columns:
                
                # Setup COD calculation
                numerator = dfp.sub(dfp[col],axis=0)
                denominator = dfp.add(dfp[col],axis=0)
                ratio = (numerator / denominator)**2
                comparison_days_c = comparison_days[col]
                cod = np.sqrt(ratio.sum() / comparison_days_c)
                
                # Organize results and add to summary_df
                results = (pd.DataFrame(cod,columns=['COD']).reset_index()
                           .merge(comparison_days_c.reset_index().rename(columns = {col : 'Comparison Days'}),on = site_col)
                           .rename(columns = {site_col:'Comparison Site'}))
                results['Site'] = col
                results['Pollutant'] = p
                summary_df = pd.concat([summary_df,results],axis=0)
    
        # Remove rows where COD is nan (will happen if input data is all negative data) and where Site = Comparison Site
        summary_df = summary_df[summary_df['Site'] != summary_df['Comparison Site']]
        # Add Evaluation = Bias column in dataframe and pivot to long format
        summary_df['Evaluation'] = 'Precision'
        
    else:
        summary_df = pd.DataFrame()
        
    # Future work: explore adding site-specific variance calcs at low pollution levels (e.g., at/below 1% percentile per pollutant)
    
    return summary_df

#-- Determines whether a site pair should be used for aggregated dfs and guidance text (in new column Eval Bool)
def _evaluate_distance(df,eval_comp_dist_km):
    '''
    df should be full_result_df
    
    '''
    # Compare to eval_comp_dist_km (with 5% buffer)
    buffered_eval_comp_dist = eval_comp_dist_km + (eval_comp_dist_km * 0.05)
    df['Eval Bool'] = df['Distance (km)'] <= buffered_eval_comp_dist
    # Per pollutant, evaluation category:
        # If any site pairs meet eval_comp_dist, only use these site pairs
        # If no site pairs meet eval_comp_dist, all site pair data should be used regardless of distance (guidance will have warning)
    # Check if any site pairs per pollutant and evaluation meet eval_comp_dist
    eval_dist_check = df.groupby(['Pollutant','Evaluation'])['Eval Bool'].any().reset_index()
    # Update Eval Bool column for pollutant,evaluation categories where site pair distances are all outside of eval_comp_dist
    for _, row in eval_dist_check[~eval_dist_check['Eval Bool']].iterrows():
        
        df['Eval Bool'] = np.where((df['Pollutant']==row['Pollutant']) 
                          & (df['Evaluation']==row['Evaluation']),True,df['Eval Bool'])
        
    return df

#-- Calculates site median results
def _create_site_summary(df,config_dict,eval_to_metric_dict):
    '''
    df should be full_result_df
    
    '''
    # Create site median results (for evaluation subset - Eval Bool)
    site_summary = (df[df['Eval Bool']]
                     .groupby(['Pollutant','Site','Metric'])
                     .agg(**{'Median Result': ('Result', 'median'),
                             'Site Pair Count': ('Result', 'count'),
                             'Comparison Days': ('Comparison Days', 'sum'),
                             'Median Comparison Distance (km)': ('Distance (km)','median')})
                     .reset_index())
    site_summary['Median Result'] = round(site_summary['Median Result'],2)
    site_summary.insert(2,'Evaluation',site_summary['Metric'].map(eval_to_metric_dict))

    # Format distance to 2 decimal places with string formatting
    site_summary['Median Comparison Distance (km)'] = site_summary['Median Comparison Distance (km)'].map(lambda x: f"{x:.{2}f}")
    
    return site_summary

#-- Calculates network median results
def _create_network_summary(df,config_dict,eval_to_metric_dict,metric_criteria):
    '''
    df should be unique_result_df
    
    '''
    #-- Calculate network median metric per pollutant and compare against metric criteria thresholds (include comparison distance ranges in df) (subset to evaluation comparison distance, Eval_Type = True)
    network_summary = (df[df['Eval Bool']]
                         .groupby(['Pollutant','Metric'])
                         .agg(**{'Median Result': ('Result', 'median'),
                                  'Site Pair Count': ('Result', 'count'),
                                  'Comparison Days': ('Comparison Days', 'sum'),
                                  'Median Comparison Distance (km)': ('Distance (km)','median'),
                                  'Min Comparison Distance (km)': ('Distance (km)','min'),
                                  'Max Comparison Distance (km)': ('Distance (km)','max')})
                          .reset_index()
                          .pipe(_compare_to_metrics,metric_criteria,'Median Result'))
    network_summary['Median Result'] = round(network_summary['Median Result'],2)
    network_summary.insert(1,'Evaluation',network_summary['Metric'].map(eval_to_metric_dict))

    # Format distance to 2 decimal places with string formatting
    dist_cols = ['Median Comparison Distance (km)','Min Comparison Distance (km)','Max Comparison Distance (km)']
    for dc in dist_cols:
        network_summary[dc] = network_summary[dc].map(lambda x: f"{x:.{2}f}")
    
    return network_summary
    
#-- Simple function for comparing dataframe results to performance metric criteria min, max
def _compare_to_metrics(df,metric_criteria,result_col):
    '''
    df needs to have a Metric and some kind of result column (long data format)
    
    '''
    df[['Min','Max']] = df['Metric'].map(metric_criteria).tolist()
    df['Meets Criteria'] = np.where((df[result_col]>= df['Min']) & (df[result_col]<= df['Max']),True,False)
    df = df.drop(['Min','Max'],axis=1)
    
    return df
    
def _create_bias_guidance(df,eval_comp_dist_km,all_p):
    '''
    df should be the output from _create_network_summary()
    
    '''
    # Start bias msg with main question evaluation helps answer
    bias_msg = ["Bias evaluation, answering 'Can the data be used to compare against regulatory health-based thresholds?'"]
    bias_summary_df = []
    
    # Subset df to bias-related data
    network_bias = df[df['Evaluation'] == 'Bias']
    
    if not network_bias.empty:
    
        # Get list of bias-related metrics for message output
        bias_metrics = network_bias['Metric'].unique()
        bias_p = network_bias['Pollutant'].unique()
        
        #-- Setup and add warnings to message
        # Identify any pollutants that are not in this eval category but are in the input data
        missing_polls = [p for p in all_p if p not in bias_p]
        # Identify any pollutants where minimum comparisons distance is greater than evaluation comparison distance (for later warning)
        warning_dist_polls = network_bias[network_bias['Min Comparison Distance (km)'].astype(float) > eval_comp_dist_km]['Pollutant'].unique()
        # Identify any pollutants where the # of comparison days is less than 2 weeks (for later warning)
        warning_time_polls = network_bias[network_bias['Comparison Days'] < 14]['Pollutant'].unique()
        # Print warning text if any warning_polls
        if len(warning_dist_polls)>0:
            bias_msg += [f"WARNING: Review bias guidance for {', '.join(warning_dist_polls)} with caution. No site comparisons "
                         f"are within evaluation comparison distance ({eval_comp_dist_km} km)."]
        if len(warning_time_polls)>0:
            bias_msg += [f"WARNING: Review bias guidance for {', '.join(warning_time_polls)} with caution. "
                         "Network evaluation based on less than 2 weeks of data."]
        
        # Loop through pollutants and add network bias guidance
        for p in bias_p:
            
            pdf = network_bias[network_bias['Pollutant']==p]
            med_dist = pdf['Median Comparison Distance (km)'].unique()[0]
            min_dist = pdf['Min Comparison Distance (km)'].unique()[0]
            max_dist = pdf['Max Comparison Distance (km)'].unique()[0]
            pdf = pdf.pivot(index='Pollutant',columns='Metric',values='Meets Criteria')
    
            if pdf['R-squared'].item():
                
                # option 1) R-squared and all other criteria met
                if (pdf[['Slope','Intercept']]).all().all():
                    bias_msg += [f"  {p} - Yes, data are accurate (all criteria met ({', '.join(bias_metrics)}))."]
                    bias_summary_df.append({'Pollutant':p,'Evaluation':'Bias','Pass':True})
                
                # option 2) R-squared met but slope and/or intercept not met
                else:
                    bias_msg += [f'  {p} - Maybe, but data correction may be needed (R-squared criteria met, but intercept and/or slope criteria outside of ideal range.)']
                    bias_summary_df.append({'Pollutant':p,'Evaluation':'Bias','Pass':True})
    
            # option 3) R-squared not met
            else:
                bias_msg += [f"  {p} - No, data are not accurate (most important criteria, R-squared, was not met.)"]
                bias_summary_df.append({'Pollutant':p,'Evaluation':'Bias','Pass':False})
            
            # Add median and range of eval comparison distances for pollutants that were outside of set eval_comp_dist
            if p in warning_dist_polls:
                bias_msg += [f"    (median {med_dist}km eval comparison distance with {min_dist} - {max_dist}km range)."]
        
        # Add text about any pollutants missing data for these evaluations
        if len(missing_polls)>0:
            bias_msg += [f"  {', '.join(missing_polls)} - Could not perform bias evaluation (no site comparisons or data available)."]

    # Let user know, if no data in this evaluation category
    else:
        bias_msg += ['  Bias evaluation could not be performed (no site comparisons or data available).']
        
        
    return ['\n'.join(bias_msg)], pd.DataFrame(bias_summary_df)


def _create_precision_guidance(df,eval_comp_dist_km,all_p,metric_criteria):
    '''
    df should be the output from _create_network_summary()
    
    '''
    # Start precision msg with main question evaluation helps answer
    prec_msg = ["Precision evaluation, answering 'Can data be compared across sites (e.g., spatial analysis)?'"]
    prec_summary_df = []
    
    # Subset df to precision-related data
    network_prec = df[df['Evaluation'] == 'Precision']
    
    if not network_prec.empty:
    
        # Get list of pollutants with precision results
        prec_p = network_prec['Pollutant'].unique()
        
        #-- Setup and add warnings to message
        # Identify any pollutants that are not in this eval category but in the input data
        missing_polls = [p for p in all_p if p not in prec_p]
        # Identify any pollutants where minimum comparisons distance is greater than evaluation comparison distance (for later warning)
        warning_dist_polls = network_prec[network_prec['Min Comparison Distance (km)'].astype(float) > eval_comp_dist_km]['Pollutant'].unique()
        # Identify any pollutants where the # of comparison days is less than 2 weeks (for later warning)
        warning_time_polls = network_prec[network_prec['Comparison Days'] < 14]['Pollutant'].unique()
        # Identify any pollutants where there are fewer than 3 site comparisons
        warning_pair_polls = network_prec[(network_prec['Site Pair Count'] < 3)]['Pollutant'].unique()
        
        # Print warning text if any warning_polls
        if len(warning_dist_polls)>0:
            prec_msg += [f"WARNING: Review precision guidance for {', '.join(warning_dist_polls)} with caution. No site comparisons "
                         f"are within evaluation comparison distance ({eval_comp_dist_km} km)."]
        if len(warning_time_polls)>0:
            prec_msg += [f"WARNING: Review precision guidance for {', '.join(warning_time_polls)} with caution. "
                         "Network evaluation based on less than 2 weeks of data."]
        if len(warning_pair_polls)>0:   
            prec_msg += [f"WARNING: Review precision guidance for {', '.join(warning_pair_polls)} with caution. "
                         "Network evaluation based on less than 3 site comparisons."]

        # Loop through pollutants and add network precision guidance
        for p in prec_p:
            
            pdf = network_prec[network_prec['Pollutant']==p]
            med_dist = pdf['Median Comparison Distance (km)'].unique()[0]
            min_dist = pdf['Min Comparison Distance (km)'].unique()[0]
            max_dist = pdf['Max Comparison Distance (km)'].unique()[0]

            if pdf['Meets Criteria'].item():
                
                # option 1) COD criteria is met and divergence is low
                if (pdf['Median Result'] <= 0.3).item():
                    prec_msg += [f"  {p} - Yes, data are precise/comparable (COD<=0.3)."]
                    prec_summary_df.append({'Pollutant':p,'Evaluation':'Precision','Pass':True})

                # option 2) COD criteria is met but there is some divergence 
                else:
                    prec_msg += [f"  {p} - Maybe, but some divergence found on median across sites (0.3  < COD <= 0.45). "
                                 "Could be real or a sign of imprecise data."]
                    
                    prec_summary_df.append({'Pollutant':p,'Evaluation':'Precision','Pass':True})

            # option 3) COD criteria is not met
            else:
                prec_msg += [f"  {p} - No, data are not precise (COD>={metric_criteria['COD'][1]})."]
                
                prec_summary_df.append({'Pollutant':p,'Evaluation':'Precision','Pass':False})
            
            # Add median and range of eval comparison distances for pollutants that were outside of set eval_comp_dist
            if p in warning_dist_polls:
                prec_msg += [f"    (median {med_dist}km eval comparison distance with {min_dist} - {max_dist}km range)."]
        
        # Add text about any pollutants missing data for these evaluations
        if len(missing_polls)>0:
            prec_msg += [f"  {', '.join(missing_polls)} - Could not perform precision evaluation (no appropriate site comparisons or data available)."]

    # Let user know, if no data in this evaluation category
    else:
        prec_msg += ['  Precision evaluation could not be performed (no site comparisons or data available).']
    
    return ['\n'.join(prec_msg)], pd.DataFrame(prec_summary_df)

def _site_median_issues(df,metric_criteria,performance_summary):
    '''
    df should be the output of create_site_summary()
    performance_summary should be the combined summary_df ouputs from _calculate_bias_metrics() and _calculate_precision_metrics()
    
    '''
    # Identify any sites per pollutant where network-level evaluation passed but site-median levels don't meet criteria (focused on R-squared and COD)
    issue_sites = (df.pipe(_compare_to_metrics,metric_criteria,'Median Result')
                   .merge(pd.DataFrame(performance_summary),on=['Pollutant','Evaluation'])
                   .loc[lambda x: x['Metric'].isin(['R-squared','COD']) & ~x['Meets Criteria'] & x['Pass']]
                   .groupby(['Site','Pollutant'])['Metric'].apply(list)
                   .reset_index())
    # List out issue sites in summary text file
    if not issue_sites.empty:
        issue_msg = ['The following sites do not meet correlation and/or precision criteria (R-squared and COD) while '
                     'network-level criteria are met. Recommend review - there may be issues with siting, instrumentation, '
                     'data processing, or influence from real local sources.']
        for _,row in issue_sites.iterrows():
            issue_pollutant = row['Pollutant']
            issue_site = row['Site']
            issue_metrics = ', '.join(row['Metric'])
            issue_msg += [f"  {issue_pollutant} at {issue_site} ({issue_metrics})"]
        issue_msg += ['Review further detail in Site Median Evaluation Results table']
    else:
        issue_msg = ['No sites with individual issues found while reviewing correlation and precision criteria (R-squared and COD) '
              'for pollutants that meet network-level criteria.']
        
    return ['\n'.join(issue_msg)]
    

def _write_audit_output_msg_file(msg_lists,output_file_path):
    '''
    msgs_lists should be a list of msg_lists in the order that they should appear in an output txt file
    
    '''
    combined_msg = []
    for msg in msg_lists:
        combined_msg += msg
    combined_msg = '\n\n'.join(combined_msg)
    
    summary_text_file = Path(output_file_path,'Performance Evaluation Summary.txt')
    with open(summary_text_file, 'w', encoding='utf-8') as f:
        print(combined_msg,file=f) # write msg file
        
    return summary_text_file
        
         
        
    


