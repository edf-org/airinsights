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
import re
import os
import plotly.graph_objects as go
import sys
import warnings
from pathlib import Path
from airinsights.helpers import _validate_hourly
from airinsights.audit_helpers import common_error_codes, unrealistic_pollutant_comparisons,_unit_conversions,_convert_thresholds

def audit_data_flagging(input_data : pd.DataFrame,
                    config_dict : dict,
                    range_thresholds : dict = {}, 
                    roc_thresholds : dict = {},
                    sticking_hrs_thresholds : dict = {},
                    remove_invalid: bool = True,
                    remove_suspect: bool = False,
                    output_file_path : str = None
                    ):
    """This function flags data as suspect or invalid based on pollutant-specific thresholds for range checks, rate of change (rolling 2hr centered), 
        sticking data, and unrealistic pollutant relationships. User has option to flag and remove data or just flag.
            Unrealistic pollutant relationships:    
                O3: high value (70 ppb) or absolute rate of change (40 ppb) in overnight and early morning hours (11PM - 6AM Local Time)
                PM: PM2_5>PM10
                NO,NO2: NO>NOx or NO2>NOx
    
    Parameters
    ----------
    input_data : pd.DataFrame
        A pandas DataFrame containing hourly AQ data that was read using one of the helpers.read_aqdata_[x] routines.
    
    config_dict : dict
        A dictionary containing input_data parameters that was read using one of the helpers.read_aqdata_[x] routines.
    
    range_thresholds : dict, optional
        min,max ranges per pollutant to use for range check. Default or user-defined. {str:{'min':int or float,'min':int or float}}
       
    roc_thresholds : dict, optional
        Absolute rate of change thresholds per pollutant to use for rate of change check. Default or user-defined. {str:int or float}

    sticking_hrs_thresholds : dict, optional
        # of sticking hours and associated minimum value  per pollutant for sticking hour check. Default or user-defined. {str:{'stck_hr_count':int,'min_val':int or float}}

    remove_invalid : bool, default True
        Invalid data is automatically removed from DataFrame. If False, invalid data is kept in DataFrame.
    
    remove_suspect : bool, default False
        Suspect data is initally kept in the DataFrame, prompting user review and decision (to keep or remove). If True, suspect data is automatically removed (set to nan) from DataFrame.
    
    output_file_path : str, optional
        The file path where output .txt files and figures should be saved. If None provided, current working directory will be used.
    
    Returns
    -------
    pd.DataFrame 
        A pandas DataFrame containing quality-controlled data with timestamp_col, site_col, pollutant_col, value_col, and the following appended columns:
                
            **QC_Flag**: quality control flags - Invalid(I) and Suspect(S) 
            
            **Flagging_Reason**: the check(s) or reason(s) that resulted in a QC_Flag
            
            Note: other non-config columns in the input_data will not be present in this output dataframe.

    Data Flagging Thresholds (.csv saved to output_file_path)
        A pandas DataFrame describing the flagging checks performed per pollutant and their respective thresholds and associated QC_Flag. Contains the following columns:
            
            **pollutant_col**: pollutant in input_data (column name provided by user in config)
           
            **Flagging_Check**: name of flagging check (e.g., range)
            
            **QC_Flag**: data action associated from flagging check (I or S)
            
            **Threshold(s)**: thresholds used for specific flagging_check for associated pollutant 
            
            **Unit**: unit associated with threshold data values
            
    Notes
    -----
    
    Thresholds rules:
        User-defined thresholds should be provided in the same units as data (and config).
        If only some pollutants specified in user-defined thresholds, program will try to fill in with defaults.
        All default thresholds are converted to the units provided in the config pollutant map.
        See audit_helpers for default thresholds.
    
    If ``remove_suspect`` is ``False`` and Suspect data is found, 
        also outputs interactive plotly time series of Suspect (and Invalid) data for review (.html's saved to new "Suspect Data for Review" folder in output_file_path).
    
    If Suspect or Invalid data makes up 1% or more of all input data for any site,pollutant pair, 
        also outputs Data Flagging Highlights (.csv saved to output_file_path), highlighting site,pollutant pairs with 1% or more of their data flagged.
        
        **site_col**: site of site,pollutant pair that was flagged (column name provided by user in config)
        
        **pollutant_col**: pollutant of site,pollutant pair that was flagged (column name provided by user in config)
        
        **QC_Flag**: quality control flag that makes up 1% or more of data  - Invalid(I) and Suspect(S) 
        
        **Flag_Percent**: percentage of all input data that was flagged with this QC_Flag
        
        **Flagging_Reasons**: list of unique Flagging Reasons that resulted in the associated QC_Flag


    """

    #-- Copy input data
    df = input_data.copy()
    
    #-- Validate inputs (excluding thresholds)
    df = _validate_hourly(df,config_dict)
    if output_file_path is None:
        output_file_path = os.getcwd()
    elif not Path(output_file_path).exists():
        raise ValueError('Provided output_file_path does not exist.')

    #-- Prepare dataframe
    
    # Resample data by 1hr to add in nans for any missing records (needed for accurate ROC calculations)
    df = (df.set_index(config_dict['timestamp_col'])
            .groupby([config_dict['site_col'],config_dict['pollutant_col']])
            .resample('h')[config_dict['value_col']].mean().reset_index())
    # Add empty flagging-related columns - these will be added to over the course of data flagging
    df['QC_Flag'] = '' 
    df['Flagging_Reason'] = ''
    # Count number of non-NaN entries per site,pollutant pair before any QC (used later on to calculate % of flagged data) 
    full_count = (df.groupby([config_dict['site_col'],config_dict['pollutant_col']])[config_dict['value_col']]
                  .count().reset_index().rename(columns = {config_dict['value_col'] :'Full_Count'}))
    # Inverse pollutant map (just names, to use for easier data mapping later in code)
    inverse_pollutant_map = {config_dict['pollutant_map'][k]['name']: k for k in config_dict['pollutant_map'].keys()}
    # Add Standard Pollutant column to dataframe
    df['Standard_Pollutant'] = df[config_dict['pollutant_col']].map(inverse_pollutant_map)
    # Define list of standard pollutants that are actually in input data
    p_in_df = df['Standard_Pollutant'].unique()
    
    #-- Validate and prepare thresholds
    
    # Convert default thresholds to units provided in config_dict pollutant_map
    cnv_default_range_thresholds, cnv_default_roc_thresholds, cnv_default_sticking_hrs_thresholds = _convert_thresholds(config_dict)
    # Define generic thresholds for ROC and sticking to reference in dictionary merges below (Note: this generic roc threshold is based on unQCed data)
    generic_roc = abs(round((df.groupby('Standard_Pollutant')[config_dict['value_col']].mean() * 10),3)).to_dict()
    generic_sticking = {p : cnv_default_sticking_hrs_thresholds.get('Generic') for p in p_in_df}
    
    # Map threshold variable names to default and input variables
    thresholds_default_map = {'range_thresholds':{'Default':cnv_default_range_thresholds,'Input':range_thresholds},
                       'roc_thresholds':{'Default':cnv_default_roc_thresholds,'Input':roc_thresholds},
                       'sticking_hrs_thresholds':{'Default':cnv_default_sticking_hrs_thresholds,'Input':sticking_hrs_thresholds}}  
    # Check that input thresholds are correct type and aren't missing any required values or nested keys
    _validate_thresholds(thresholds_default_map,config_dict)
    # Set default or generic thresholds where not defined (for duplicate keys, righthand dict values trump lefthand side in each union pair)
    range_thresholds = cnv_default_range_thresholds | range_thresholds
    roc_thresholds = generic_roc | (cnv_default_roc_thresholds | roc_thresholds)
    sticking_hrs_thresholds = generic_sticking | (cnv_default_sticking_hrs_thresholds | sticking_hrs_thresholds)
    # Start populating threshold table for output
    threshold_tbl = _build_threshold_tbl(p_in_df,range_thresholds,roc_thresholds,sticking_hrs_thresholds)

    print('Data are undergoing invalid flagging review....',end='\n\n')
    
    #-- Perform all INVALID data checks
    
    # Perform Range Check
    df[['Range_Min','Range_Max']] = pd.json_normalize(df['Standard_Pollutant'].map(range_thresholds))
    df.loc[
        ((df[config_dict['value_col']]<df['Range_Min']) | (df[config_dict['value_col']]>df['Range_Max'])),
        ['QC_Flag', 'Flagging_Reason']] = ['I','RG']
    # Keep dataframe with all data (for plotting later)
    df['Raw'] = df[config_dict['value_col']]
    # By default, remove (nan) invalid data. If False, keep.
    if remove_invalid:
        print('Any invalid data removed based on user input.',end='\n\n')
        df.loc[df['QC_Flag']=='I',config_dict['value_col']] = np.nan
    else:
        print('Any invalid data flagged but kept as is in dataset based on user input.',end='\n\n')
    
    #-- Perform all SUSPECT data checks (note: specifically doesn't review data already flagged as Invalid, this may be retained depending on remove_invalid bool)
    
    print('Data are undergoing suspect flagging review...',end='\n\n')
    
    # Perform common error code checks on all data (regardless of pollutant) 
    common_error_code_check = df[config_dict['value_col']].isin(common_error_codes) & (df['QC_Flag'] != 'I')
    df.loc[common_error_code_check,['QC_Flag', 'Flagging_Reason']] = ['S','CE'] #Ok to use .loc here, since first time adding suspect flagging reason

    # Perform Rate of Change check
    
    # Calculate rate of change (ROC) and rolling ROC (after invalid data checks) to use across suspect checks
    df['ROC'] = abs(df.groupby([config_dict['site_col'],config_dict['pollutant_col']])[config_dict['value_col']].diff().reset_index(drop=True))    
    df['ROC_roll'] = df.groupby([config_dict['site_col'],config_dict['pollutant_col']])['ROC'].transform(lambda r: r.rolling(window=2, min_periods=1).mean().shift(-1))
    
    # Apply roc_thresholds to data
    df['ROC_Check'] = df['Standard_Pollutant'].map(roc_thresholds)
    # Review data and add qc flag and flagging reason
    roc_check = ((df['ROC_roll']>df['ROC_Check']) & (df['QC_Flag'] != 'I'))
    df.loc[roc_check, ['QC_Flag']] = 'S'
    df['Flagging_Reason'] = np.where(roc_check, df['Flagging_Reason'] + 'RC', df['Flagging_Reason'])
    
    #-- Perform Sticking check

    # Note: don't need to group by site,pollutant again, since ROC is calculated based on that earlier
    df['Sticking_Count'] = df.groupby((df['ROC']!=0).cumsum()).transform('size')
    # Apply sticking_hrs_thresholds to data
    df[['Sticking_Count_Min','Sticking_Val_Min']] = pd.json_normalize(df['Standard_Pollutant'].map(sticking_hrs_thresholds))
    # Review data and add qc flag and flagging reason
    sticking_check =  (df['Sticking_Count']>=df['Sticking_Count_Min']) & (df[config_dict['value_col']]>=df['Sticking_Val_Min']) & (df['QC_Flag'] != 'I')
    df.loc[sticking_check,'QC_Flag'] = 'S'
    df['Flagging_Reason'] = np.where(sticking_check, df['Flagging_Reason'] + 'ST', df['Flagging_Reason'])
    
    #-- Perform "Unrealistic Pollutant Behavior" checks for relevant pollutants
    
    # Perform Unrealistic Pollutant Behavior check for O3 (different format than other unr checks)
    if 'O3' in p_in_df:
        df = _flag_ozone_behavior(df,config_dict)
        # Add this threshold check to the threshold tbl
        threshold_tbl.append({'Standard_Pollutant':'O3','Flagging_Check':'Unrealistic Pollutant Behavior','QC_Flag':'S','Threshold(s)':'See Documentation...'})
        
    # Perform remaining "Unrealistic Pollutant Behavior" checks - defined in unr_pollutant_comparisons
    for (p1, p2), unr_flagging_reason in zip(unrealistic_pollutant_comparisons['unr_ps'],unrealistic_pollutant_comparisons['flagging_reason']):
        # Review data for unr checks if all pollutants per comparison pair are present
        if set([p1,p2]).issubset(set(p_in_df)):
            df = _flag_unrealistic_pollutant_behavior(df,p1,p2,unr_flagging_reason,config_dict)
            # Add these unrealistic pollutant checks to the threshold tbl
            threshold_tbl.append({'Standard_Pollutant':p1,'Flagging_Check':'Unrealistic Pollutant Behavior','QC_Flag':'S','Threshold(s)':f"{p1}>{p2}"})
            threshold_tbl.append({'Standard_Pollutant':p2,'Flagging_Check':'Unrealistic Pollutant Behavior','QC_Flag':'S','Threshold(s)':f"{p1}>{p2}"})
    
    #-- Process Suspect Data
    
    # Separate Flagging Reason by space (all flagging codes are two letters long)
    df['Flagging_Reason'] = df['Flagging_Reason'].apply(lambda x: ' '.join(re.findall('..',x)))
    
    # Remove (nan) suspect data if remove_suspect = True.
    if remove_suspect:
        print('Suspect data removed based on user input.',end='\n\n')
        df.loc[df['QC_Flag']=='S',config_dict['value_col']] = np.nan
        suspect_action = 'y'
    
    # Otherwise, if any Suspect data in dataframes and remove_suspect=False, create suspect data plots for user to review and ask for concurrence on removing/keeping
    elif 'S' in df['QC_Flag'].unique() and not remove_suspect:
        
        # Subset dataframe to just suspect data to loop through for plotting
        sus_df = df[df['QC_Flag']=='S']
        # Print interactive plots for all sites/pollutants with Suspect data (will include Invalid data where also present)
        suspect_folder = Path(output_file_path,'Suspect Data for Review/') # create folder for storing plots
        os.makedirs(suspect_folder,exist_ok=True) # ok to use existing folder
        print('Plotting suspect data for review...')
        plot_count = _generate_suspect_plots(sus_df, df, inverse_pollutant_map, config_dict, suspect_folder)
        print(f'{plot_count} plots of suspect data have been saved to subfolder Suspect Data for Review in {output_file_path}.',end='\n\n')
        
        #-- Ask user whether suspect data should be kept as is or removed from dataset
        # Future work: allow user to concur per Flagging Reason for suspect data
        print("Please review data flagged as 'S' (Suspect) in these plots before proceeding...")
        # Convert answer to lower case and remove any spaces for standardized formatting
        suspect_action = input("Should suspect data be removed? (Y, N, X for yes, no, exit)").lower().replace(' ','') 
        # Keep asking user if answer is not an expected response
        while not suspect_action in ['y','n','x']:
            print('Answer is not recognized. Please answer with the letter Y or N and press enter. Or enter X to exit program.')
            suspect_action = input("Should suspect data be removed? (Y/N/X)")
        if suspect_action == 'y': 
            df.loc[df['QC_Flag']=='S',config_dict['value_col']] = np.nan
            print('All Suspect data removed from dataset. Suspect QC_Flags retained.',end='\n\n')
        elif suspect_action == 'n': 
            print('Suspect data kept as is in dataset. Suspect QC_Flags retained. Reminder: You can set your own thresholds for data flagging checks if default settings are unideal.',end='\n\n')
        elif suspect_action == 'x':
            print('Exiting program. Quality-controlled df will not be saved out. Reminder: You can set your own thresholds for data flagging checks if default settings are unideal.')
            sys.exit()

    print('Data have undergone data flagging review.',end='\n\n')
    
    #-- Summarize any major data flagging issues (if I or S over 1% for site,pollutant pair)
    
    qc_tbl = _generate_data_flagging_highlights(df,full_count,config_dict)
    # Save out qc_tbl if not empty and print statement letting user know
    if not qc_tbl.empty:
        qc_tbl.to_csv(Path(output_file_path,'Data Flagging Highlights.csv'),index=False)
        print(f'Major data flagging issues (flags >= 1%) have been highlighted in Data Flagging Highlights.csv and saved to {output_file_path}. '
              'Recommend reviewing these site(s), pollutant(s) to diagnose cause of recurring data flags.',end='\n\n')

    #-- Prepare output
        
    # Organize and save out threshold table (convert Standard Pollutant column to config pollutant_col and add unit info)
    threshold_tbl = pd.DataFrame(threshold_tbl).loc[lambda x: x['Standard_Pollutant'].isin(p_in_df)]
    threshold_tbl['Unit'] = threshold_tbl['Standard_Pollutant'].map(lambda pn: config_dict['pollutant_map'][pn]['unit'])
    threshold_tbl.insert(0,config_dict['pollutant_col'],threshold_tbl['Standard_Pollutant']
            .map(lambda pn: config_dict['pollutant_map'][pn]['name']))
    threshold_tbl = (threshold_tbl.sort_values(by=config_dict['pollutant_col']).drop('Standard_Pollutant',axis=1)
                     .to_csv(Path(output_file_path,'Data Flagging Thresholds.csv'),index=False))
    print(f"Thresholds for data flagging have been saved to {output_file_path}.")
    
    # Drop temporary columns from df
    df = df.drop(['Range_Min','Range_Max','Raw','ROC','ROC_Check','ROC_roll','Sticking_Count',
                  'Sticking_Count_Min','Sticking_Val_Min','Standard_Pollutant'],axis=1)
      
    return df

#-- Internal functions used by audit_data_flagging()

def _validate_thresholds(thresholds_default_map,config_dict):
    
    for threshold in thresholds_default_map.keys():
        threshold_map = thresholds_default_map[threshold]
        input_threshold = threshold_map['Input']
        #1 - Check that input_threshold is actually a dictionary
        if not isinstance(input_threshold, dict): 
            raise TypeError(f"Thresholds should be structured as dictionaries, got {type(input_threshold).__name__} for {threshold}.")
        # If there are thresholds provided
        if input_threshold:
            #2 - Check threshold contents against default structure per key
            default_threshold = threshold_map['Default']
            default_value_example = list(default_threshold.values())[0]
            datatype = type(default_value_example) # get datatype from first value in default_threshold (same across)
            #2a - Check structure of main dict values
            for k,v in input_threshold.items():
                if not isinstance(v, datatype): 
                    raise TypeError(f"{datatype.__name__} expected per pollutant in {threshold}, got {type(v).__name__} for {k}.")
                #2b - Check for any missing nested keys
                elif datatype is dict:
                    missing_nested_keys = set(default_value_example.keys()) - set(v.keys())
                    if missing_nested_keys:
                        raise KeyError(f"Missing required keys for {k} {threshold}. {','.join(list(default_value_example.keys()))} keys "
                                       "required per pollutant.")
                #3 - Check nested values for range and roc thresholds
                if (threshold == 'range_thresholds'):
                    if v['min'] >= v['max']:
                        raise ValueError(f"Issue with user-provided range threshold for {k}. Min is greater than or equal to max.")
                if (threshold == 'roc_thresholds'):
                    if v<0:
                        raise ValueError(f"Absolute rate of change value cannot be negative. Fix roc_threshold for {k}.")
            #4 - Check if none of the pollutant keys in the threshold are present in the data and provide warning
            matched_pollutant_keys = set(input_threshold.keys()) & set(config_dict['pollutant_map'].keys())
            if not matched_pollutant_keys:
                warnings.warn(f'None of the pollutants in {threshold} are listed in the config pollutant_map. Default thresholds will be used, where appropriate.'
                              ' Use standard pollutant names when defining thresholds.')

def _build_threshold_tbl(p_in_df,range_thresholds,roc_thresholds,sticking_hrs_thresholds):
    
    thresholds_info_dict = {'range_thresholds':{'Threshold':range_thresholds,'Flagging_Check':'Range','QC_Flag':'I'},
                       'roc_thresholds':{'Threshold':roc_thresholds,'Flagging_Check':'ROC','QC_Flag':'S'},
                       'sticking_hrs_thresholds':{'Threshold':sticking_hrs_thresholds,'Flagging_Check':'Sticking','QC_Flag':'S'}}
    threshold_tbl = []
    for t in thresholds_info_dict:
        t_info = thresholds_info_dict[t]
        flagging_check = t_info['Flagging_Check']
        qc_flag = t_info['QC_Flag']
        threshold = t_info['Threshold']
        for k,v in threshold.items():
            threshold_tbl.append({'Standard_Pollutant':k,'Flagging_Check':flagging_check,'QC_Flag':qc_flag,'Threshold(s)':v})
    # Add in common error codes for every pollutant in dataframe
    for p in p_in_df:
        threshold_tbl.append({'Standard_Pollutant':p,'Flagging_Check':'Common Error Codes','QC_Flag':'S','Threshold(s)':common_error_codes})
            
    return threshold_tbl


def _flag_ozone_behavior(df,config_dict):
    
    # Set suspect check condition for O3
    unr_o3_condition = ((df['Standard_Pollutant']=='O3') 
                        & ((df[config_dict['timestamp_col']].dt.hour >= 23) | (df[config_dict['timestamp_col']].dt.hour <= 6)) 
                        & ((df[config_dict['value_col']]>70) | (df['ROC']>40)))
    
    # Review data and add qc flag and flagging reason
    df.loc[unr_o3_condition & (df['QC_Flag'] != 'I'),'QC_Flag'] = 'S'
    df['Flagging_Reason'] = np.where(unr_o3_condition & (df['QC_Flag'] != 'I'), df['Flagging_Reason'] + 'UO', df['Flagging_Reason'])
    
    return df

def _flag_unrealistic_pollutant_behavior(df,p1,p2,unr_flagging_reason,config_dict):
    
    # Pivot df wider to find site + timestamp pairs where certain pollutants are showing unrealistic pollutant behavior (just for indexes, not melting back)
    index_cols = [config_dict['timestamp_col'],config_dict['site_col']]
    df_pivot = df.pivot(index=index_cols,columns='Standard_Pollutant',values = config_dict['value_col']).reset_index()
    # Apply unit conversion where p1 and p2 do not have same concentration units - convert to unit of first pollutant in list (data remains the same in df)
    if config_dict['pollutant_map'][p1]['unit'] != config_dict['pollutant_map'][p2]['unit']:
        df_pivot[p2] = (df_pivot[p2]
                                .apply(lambda x: _unit_conversions(x,config_dict['pollutant_map'][p2]['unit'],config_dict['pollutant_map'][p1]['unit'])))
    # Get site + timestamp pair where any unrealistic pollutant comparison (p1>p2)
    unr_sites_dates = pd.MultiIndex.from_frame(df_pivot[(df_pivot[p1] > df_pivot[p2])][[config_dict['site_col'],config_dict['timestamp_col']]])
    # Find rows in df where site and datetime pair equal those identified in unr_sites_dates AND pollutants match
    unr_idx = pd.MultiIndex.from_frame(df[[config_dict['site_col'],config_dict['timestamp_col']]]).isin(unr_sites_dates) & df['Standard_Pollutant'].isin([p1,p2])
    # Add qc flag and flagging reason 
    df.loc[unr_idx & (df['QC_Flag'] != 'I'),'QC_Flag'] = 'S'  
    df['Flagging_Reason'] = np.where(unr_idx & (df['QC_Flag'] != 'I'), df['Flagging_Reason'] + unr_flagging_reason, df['Flagging_Reason'])
    
    return df
    
def _generate_suspect_plots(sus_df,df,inverse_pollutant_map,config_dict,suspect_folder):
    
    plot_count = 0
    #-- Loop through each suspect site and pollutant and plot valid, suspect, and invalid data
    for (sus_site, sus_p), p_sus_df in sus_df.groupby([config_dict['site_col'], config_dict['pollutant_col']]):
        
        # Define unit of pollutant to add to plot labels
        sus_u = config_dict['pollutant_map'][inverse_pollutant_map[sus_p]]['unit']
        # All data for sus_site
        p_df = df[(df[config_dict['site_col']]==sus_site) & (df[config_dict['pollutant_col']]==sus_p)]
        # Invalid data for sus_site
        p_inv_df = p_df[p_df['QC_Flag']=='I']
        
        fig = go.Figure()
        # All data (shown as Valid)
        fig.add_trace(go.Scatter(x=list(p_df[config_dict['timestamp_col']]), y=list(p_df['Raw']), 
                                 name='Valid',mode='lines+markers',marker_color='dimgrey',
                                 hovertemplate=("%{x}<br>" f"{sus_p}: " + "%{y}<extra></extra>"))) # <extra></extra> in hovertext removes the extra default text
        # Overlay Suspect data
        fig.add_trace(go.Scatter(x=list(p_sus_df[config_dict['timestamp_col']]), y=list(p_sus_df['Raw']), 
                                 name='Suspect',mode='markers',marker_color='orange',customdata=p_sus_df['Flagging_Reason'],# Need to specify customdata here to use Flagging Reason in hover text
                                 hovertemplate=("%{x}<br>" f"{sus_p}: " + "%{y}<br>" "Flagging Reason Code: %{customdata}<extra></extra>")))
        # Overlay Invalid data
        fig.add_trace(go.Scatter(x=list(p_inv_df[config_dict['timestamp_col']]), y=list(p_inv_df['Raw']), 
                                 name='Invalid',mode='markers',marker_color='red',customdata=p_inv_df['Flagging_Reason'],
                                 hovertemplate=("%{x}<br>" f"{sus_p}: " + "%{y}<br>" "Flagging Reason Code: %{customdata}<extra></extra>")))
        # Add title and axes labels
        title = f'Suspect {sus_p} at {sus_site}'
        n = ((p_df[config_dict['timestamp_col']].max() - p_df[config_dict['timestamp_col']].min()).days*24)/10 # number of hours to space x-axis tick marks by
        fig.update_layout(title=title,
                           xaxis_title=config_dict['timestamp_col'],
                           yaxis_title=f'Hourly {sus_p} ({sus_u})',
                           legend=dict(title='Legend', orientation='v', y=1.1, x=1))
        fig.update_xaxes(
            tick0 = p_df.index[0],
            dtick=round(n*60*60*1000),
            tickformat="%Y-%m-%d %H",
            tickangle = 45)
        filename= title + '.html'
        fig.write_html(suspect_folder / filename)
        plot_count += 1
        
    return plot_count
    
def _generate_data_flagging_highlights(df,full_count,config_dict):
    
    # Summarize flagged data if flags make up at least 1% of input data
    qc_tbl = (df[df['QC_Flag'].isin(['I','S'])]
                .groupby([config_dict['site_col'],config_dict['pollutant_col'],'QC_Flag'])
                .agg(Flag_Count = (config_dict['value_col'], 'size'),
                        Flagging_Reasons = ('Flagging_Reason',lambda x: ' '.join(x.unique())))
                .reset_index()
                .merge(full_count,on=[config_dict['site_col'],config_dict['pollutant_col']])
                .assign(Flag_Percent = lambda x : round(x['Flag_Count']/x['Full_Count'] * 100,1))
                .drop(['Flag_Count','Full_Count'],axis=1)
                .sort_values(by='Flag_Percent',ascending=False)
                .loc[lambda x: x['Flag_Percent']>=1])
    re_org_col = qc_tbl.pop('Flag_Percent') # Move Flag_Percent to the 4th column
    qc_tbl.insert(3,'Flag_Percent',re_org_col)

    return qc_tbl
            