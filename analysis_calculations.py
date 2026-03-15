# -*- coding: utf-8 -*-
"""
Calculation Module for HYDRUS Analysis.

This module contains all functions for:
1.  Preparing static geometric data (e.g., element volumes, regions).
2.  Running time-step calculations in parallel using multiprocessing.
3.  Post-processing results (e.g., calculating cumulative sums).
4.  Saving numerical results to CSV or TXT files.

It is called by 'analysis_runner.py'.
"""

import os
import numpy as np
import pandas as pd
import multiprocessing
from datetime import datetime
from collections import OrderedDict

# --- Constants ---
# Seasons order for seasonal averaging (Task 5-7)
SEASON_KEYS = ["winter", "spring", "summer", "autumn"]
MONTH_TO_SEASON = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn"
}

def _calculate_seasonal_node_means(time_series_data, dates):
    """
    Calculates node-wise seasonal averages given a full time-series array.

    Args:
        time_series_data (np.ndarray): Shape (n_timesteps, n_nodes)
        dates (list-like): Sequence of date strings/datetime objects aligned with timesteps

    Returns:
        OrderedDict: season_key -> seasonal average array (n_nodes,)
    """
    seasonal_avgs = OrderedDict()
    if dates is None or len(dates) == 0:
        return seasonal_avgs

    if len(dates) != time_series_data.shape[0]:
        print("Warning: Unable to compute seasonal averages (date count mismatch).")
        return seasonal_avgs

    datetime_index = pd.to_datetime(dates, errors='coerce')
    season_indices = {key: [] for key in SEASON_KEYS}

    for idx, dt in enumerate(datetime_index):
        if pd.isna(dt):
            continue
        season_key = MONTH_TO_SEASON.get(dt.month)
        if season_key:
            season_indices[season_key].append(idx)

    for season_key in SEASON_KEYS:
        indices = season_indices.get(season_key, [])
        if indices:
            seasonal_avgs[season_key] = np.mean(time_series_data[indices, :], axis=0)

    return seasonal_avgs


def _season_indices(dates):
    """
    Returns a mapping of season_key -> list of timestep indices for that season.
    """
    indices = {key: [] for key in SEASON_KEYS}
    if dates is None or len(dates) == 0:
        return indices
    datetime_index = pd.to_datetime(dates, errors='coerce')
    for idx, dt in enumerate(datetime_index):
        if pd.isna(dt):
            continue
        season_key = MONTH_TO_SEASON.get(dt.month)
        if season_key:
            indices[season_key].append(idx)
    return indices
# (None defined, tasks are self-contained)

# --- I/O Helper Functions ---

def log_save_message(action, filepath):
# ... existing code ...
    """
    Logs a standardized save message to the console.
    """
    try:
        abs_path = os.path.abspath(filepath)
        print(f"{action}: {abs_path}")
    except Exception:
        print(f"{action}: {filepath}")

def save_results_csv(output_dir, base_filename, dates, results_data, column_name, is_multi_region=False):
# ... existing code ...
    """
    Saves the analysis results to a CSV file.
    """
    try:
        if not base_filename.endswith(".csv"):
            base_filename += ".csv"
            
        filepath = os.path.join(output_dir, base_filename)
        
        if is_multi_region:
            df = pd.DataFrame(results_data, index=dates, columns=column_name)
        else:
            df = pd.DataFrame(results_data, index=dates, columns=[column_name])
            
        df.index.name = "Date"
        df.to_csv(filepath)
        log_save_message("Data saved", filepath)
        
    except Exception as e:
        print(f"Error: Failed to save CSV to {base_filename}. Reason: {e}")

def save_task_3_txt(output_filepath, times, dates, results_positive_deltas):
# ... existing code ...
    """
    Saves the results of Task 3 to a HYDRUS-compatible TXT file.
    """
    try:
        with open(output_filepath, 'w') as f:
            for i, date in enumerate(dates):
                time_val = times[i]
                f.write(f"   Time =   {time_val}\n")
                data_slice = results_positive_deltas[i]
                for value in data_slice:
                    f.write(f"  {value:.8E}\n")
        
        print(f"\n--- Task 3 Complete ---")
        log_save_message("Successfully saved", output_filepath)
        print("To view this, re-run 'main_viewer.py' and select this folder.")

    except Exception as e:
        print(f"An error occurred during file writing: {e}")


# --- Task 1: Low Moisture Volume ---

def _setup_task_1_static_data(mesh):
# ... existing code ...
    """
    Pre-calculates static data for Task 1 (on flattened mesh).
    """
    print("Pre-calculating static data for Task 1 (on flattened mesh)...")
    
    points = mesh.points
    z_max = np.max(points[:, 2])
    print(f"Flattened top surface detected at Z={z_max:.2f}m.")
    
    interface_z_level = z_max - 1.0
    print(f"Interface level defined at Z={interface_z_level:.2f}m.")
    
    print("Calculating element centroids...")
    element_centroids = mesh.cell_centers().points
    element_z_coords = element_centroids[:, 2]
    
    elements_below_interface_mask = (element_z_coords < interface_z_level)
    print(f"Found {np.sum(elements_below_interface_mask)} elements below the 1.0m interface.")
    
    print("Calculating element volumes...")
    element_volumes = mesh.compute_cell_sizes().cell_data['Volume']
    
    print("Mapping elements to nodes...")
    try:
        node_indices_for_cells = mesh.cells.reshape(-1, 5)[:, 1:5]
    except AttributeError:
        print("Error: Mesh object has no 'cells' attribute. Mesh parsing may have failed.")
        return None
    
    return node_indices_for_cells, elements_below_interface_mask, element_volumes

def _task_1_calculate_volume_for_timestep(th_data_slice, node_indices_for_cells, elements_below_interface_mask, element_volumes):
# ... existing code ...
    """
    Parallel worker function for Task 1.
    """
    try:
        # 1. Get TH value for each node
        node_th = th_data_slice
        
        # 2. Calculate average TH for each element (avg of its 4 nodes)
        element_th = np.mean(node_th[node_indices_for_cells], axis=1)
        
        # 3. Find elements that meet *both* criteria:
        #    a) Centroid is below the 1m interface (pre-calculated)
        #    b) Average TH is less than 0.12
        is_low_moisture = (element_th < 0.12)
        target_elements_mask = elements_below_interface_mask & is_low_moisture
        
        # 4. Get the volumes of these target elements
        target_volumes = element_volumes[target_elements_mask]
        
        # 5. Sum the volumes
        total_volume = np.sum(target_volumes)
        return total_volume
        
    except Exception as e:
        print(f"Error in Task 1 worker: {e}")
        return 0.0 # Return 0.0 on failure

def run_task_1_calculations(mesh, th_data, dates):
# ... existing code ...
    """
    Main orchestrator for Task 1 calculations.
    """
    task1_statics = _setup_task_1_static_data(mesh)
    if task1_statics is None:
        return np.zeros(len(dates)) # Return empty results if setup failed

    node_indices, interface_mask, volumes = task1_statics

    tasks = []
    for i in range(len(dates)):
        tasks.append((
            th_data[i, :],
            node_indices,
            interface_mask,
            volumes
        ))

    print(f"\nStarting parallel processing of {len(tasks)} time steps for Task 1...")
    start_time = datetime.now()
    
    results_volumes = []
    try:
        with multiprocessing.Pool() as pool:
            results_volumes = pool.starmap(
                _task_1_calculate_volume_for_timestep, 
                tasks
            )
        end_time = datetime.now()
        print(f"Processing complete. Time taken: {end_time - start_time}")
    except Exception as e:
        print(f"An error occurred during parallel processing: {e}")
        return np.zeros(len(dates))

    return np.array(results_volumes)


# --- Task 2: Total Moisture Deficit ---

def _setup_task_2_static_data(mesh):
# ... existing code ...
    """
    Pre-calculates static data for Task 4 (regional flux).
    """
    print("Pre-calculating static data for Task 4 (regional flux)...")
    
    points = mesh.points
    y_max = np.max(points[:, 1])
    y_min = np.min(points[:, 1])
    print(f"Mesh Y-axis bounds detected: Max={y_max:.2f}m, Min={y_min:.2f}m")
    
    print("Partitioning Y-axis into 5 equal segments.")
    region_boundaries = np.linspace(y_max, y_min, 6)
    
    print("Calculating element centroids...")
    element_centroids = mesh.cell_centers().points
    element_y_coords = element_centroids[:, 1]
    
    print("Calculating element volumes...")
    element_volumes = mesh.compute_cell_sizes().cell_data['Volume']
    
    print("Mapping elements to nodes...")
    try:
        node_indices_for_cells = mesh.cells.reshape(-1, 5)[:, 1:5]
    except AttributeError:
        print("Error: Mesh object has no 'cells' attribute. Mesh parsing may have failed.")
        return None
    
    bins = np.flip(region_boundaries) 
    bin_indices = np.digitize(element_y_coords, bins)
    remap = np.array([0, 5, 4, 3, 2, 1, 0])
    element_region_map = remap[bin_indices]

    print("Element region mapping complete:")
    for i in range(1, 6):
        count = np.sum(element_region_map == i)
        print(f"  Region {i} (Y: {region_boundaries[i]:.2f}m to {region_boundaries[i-1]:.2f}m): {count} elements")

    return node_indices_for_cells, element_volumes, element_region_map

TARGET_DEPTH_M = 3.0
DEPTH_TOL_M = 0.05


def _fit_surface_plane_coeffs(points):
    try:
        pts = np.asarray(points)
        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2]
        n_nodes = z.size
        top_frac = 0.05
        k = max(int(n_nodes * top_frac), 20)
        idx_top = np.argsort(z)[-k:]
        A = np.column_stack([x[idx_top], y[idx_top], np.ones_like(idx_top, dtype=float)])
        coeffs, *_ = np.linalg.lstsq(A, z[idx_top], rcond=None)
        return coeffs
    except Exception as e:
        print(f"Warning: Surface plane fit failed: {e}. Falling back to max(z).")
        return None


def _build_element_depth_slice_mask(element_centroids, surface_coeffs, target_depth_m, depth_tol_m):
    x = element_centroids[:, 0]
    y = element_centroids[:, 1]
    z = element_centroids[:, 2]
    if surface_coeffs is None:
        surface_z = np.full_like(z, np.nanmax(z), dtype=float)
    else:
        a, b, c = surface_coeffs
        surface_z = a * x + b * y + c
    depth = surface_z - z
    depth[~np.isfinite(depth)] = 0.0
    depth[depth < 0.0] = 0.0
    diff = np.abs(depth - target_depth_m)
    mask = diff <= depth_tol_m
    if np.any(mask):
        return mask, None
    if diff.size == 0:
        return mask, None
    min_diff = float(np.nanmin(diff))
    if not np.isfinite(min_diff):
        return mask, None
    mask = diff <= (min_diff + 1e-12)
    return mask, min_diff


def _setup_task_2_deficit_static_data(mesh):
    """
    Pre-calculates static data for Task 2 (total moisture deficit).
    """
    print("Pre-calculating static data for Task 2 (total moisture deficit)...")
    try:
        element_volumes = mesh.compute_cell_sizes().cell_data['Volume']
    except Exception as e:
        print(f"Error: Failed to compute element volumes for Task 2: {e}")
        return None

    try:
        node_indices_for_cells = mesh.cells.reshape(-1, 5)[:, 1:5]
    except AttributeError:
        print("Error: Mesh object has no 'cells' attribute. Mesh parsing may have failed.")
        return None

    try:
        element_centroids = mesh.cell_centers().points
    except Exception as e:
        print(f"Error: Failed to compute element centroids for Task 2: {e}")
        return None

    surface_coeffs = _fit_surface_plane_coeffs(mesh.points)
    element_slice_mask, fallback_diff = _build_element_depth_slice_mask(
        element_centroids,
        surface_coeffs,
        TARGET_DEPTH_M,
        DEPTH_TOL_M,
    )
    if not np.any(element_slice_mask):
        print(f"Warning: No elements found near depth {TARGET_DEPTH_M}m for Task 2.")
        return None
    if fallback_diff is not None:
        print(
            "Warning: No elements within "
            f"±{DEPTH_TOL_M}m of {TARGET_DEPTH_M}m for Task 2. "
            f"Using nearest depth (min diff={fallback_diff:.3f}m)."
        )

    return node_indices_for_cells, element_volumes, element_slice_mask

def _task_2_calculate_deficit_for_timestep(
    th_data_slice,
    node_indices_for_cells,
    element_volumes,
    element_slice_mask,
    theta_fc,
    theta_dsl,
):
    """
    Parallel worker function for Task 2.
    """
    try:
        node_th = th_data_slice
        element_th = np.mean(node_th[node_indices_for_cells], axis=1)

        # Only count deficit in dry layer (theta < theta_dsl)
        deficit = np.where(
            element_th < theta_dsl,
            np.maximum(theta_fc - element_th, 0.0),
            0.0
        )

        if element_slice_mask is not None:
            total_deficit = float(np.sum(element_volumes[element_slice_mask] * deficit[element_slice_mask]))
        else:
            total_deficit = float(np.sum(element_volumes * deficit))
        return total_deficit
    except Exception as e:
        print(f"Error in Task 2 worker: {e}")
        return 0.0

def run_task_2_calculations(mesh, th_data, dates, theta_fc=0.20, theta_dsl=0.12):
    """
    Main orchestrator for Task 2 calculations.
    """
    task2_statics = _setup_task_2_deficit_static_data(mesh)
    if task2_statics is None:
        return {} # Return empty results if setup failed

    node_indices, volumes, element_slice_mask = task2_statics

    tasks = []
    for i in range(len(dates)):
        tasks.append((
            th_data[i, :],
            node_indices,
            volumes,
            element_slice_mask,
            theta_fc,
            theta_dsl
        ))
        
    print(f"\nStarting parallel processing of {len(tasks)} time steps for Task 2...")
    start_time = datetime.now()

    results_deficit = []
    try:
        with multiprocessing.Pool() as pool:
            results_deficit = pool.starmap(
                _task_2_calculate_deficit_for_timestep,
                tasks
            )
        end_time = datetime.now()
        print(f"Processing complete. Time taken: {end_time - start_time}")
    except Exception as e:
        print(f"An error occurred during parallel processing: {e}")
        return {}
        
    print("Post-processing results for Task 2...")
    try:
        deficit_timeseries = np.array(results_deficit, dtype=float)
        n_steps = deficit_timeseries.size

        if dates is None or len(dates) != n_steps:
            dt_days = np.ones(max(n_steps - 1, 0), dtype=float)
            years = np.array(["all"] * n_steps, dtype=object)
        else:
            date_index = pd.to_datetime(dates, errors='coerce')
            if date_index.isna().any():
                dt_days = np.ones(max(n_steps - 1, 0), dtype=float)
                years = np.array(["all"] * n_steps, dtype=object)
            else:
                deltas = date_index[1:].to_numpy() - date_index[:-1].to_numpy()
                dt_days = (deltas / np.timedelta64(1, 'D')).astype(float)
                dt_days = np.where(np.isfinite(dt_days) & (dt_days > 0), dt_days, 0.0)
                years = date_index.year.to_numpy()

        intervals = np.zeros(n_steps, dtype=float)
        for i in range(1, n_steps):
            dt = dt_days[i - 1] if dt_days.size else 0.0
            intervals[i] = 0.5 * (deficit_timeseries[i - 1] + deficit_timeseries[i]) * dt

        yearly_cumulative_deficit = np.zeros(n_steps, dtype=float)
        for i in range(1, n_steps):
            if years[i] == years[i - 1]:
                yearly_cumulative_deficit[i] = yearly_cumulative_deficit[i - 1] + intervals[i]
            else:
                yearly_cumulative_deficit[i] = intervals[i]

        year_totals = OrderedDict()
        for year in years:
            if year not in year_totals:
                year_totals[year] = 0.0
        for i in range(1, n_steps):
            year_totals[years[i]] += intervals[i]

        return {
            "deficit_timeseries": deficit_timeseries,
            "yearly_cumulative_deficit": yearly_cumulative_deficit,
            "annual_deficit_years": list(year_totals.keys()),
            "annual_deficit_values": list(year_totals.values()),
            "theta_fc": theta_fc,
            "theta_dsl": theta_dsl
        }

    except Exception as e:
        print(f"An error occurred during post-processing: {e}")
        return {}


# --- Task 3: Positive TH Delta ---

def _task_3_calculate_positive_th_delta_for_nodes(th_data_slice, th_data_previous_slice):
# ... existing code ...
    """
    Parallel worker function for Task 3.
    """
    try:
        delta_th = th_data_slice - th_data_previous_slice
        positive_delta_th = np.maximum(0, delta_th)
        return positive_delta_th
    except Exception as e:
        print(f"Error in Task 3 worker: {e}")
        # Return zeros matching node count of input
        return np.zeros_like(th_data_slice)

def run_task_3_calculations(th_data):
# ... existing code ...
    """
    Main orchestrator for Task 3 calculations.
    """
    tasks = []
    tasks.append((th_data[0, :], th_data[0, :])) # First time step has 0 delta
    for i in range(1, len(th_data)):
        tasks.append((th_data[i, :], th_data[i-1, :]))
        
    print(f"\nStarting parallel processing of {len(tasks)} time steps for Task 3...")
    start_time = datetime.now()

    results_positive_deltas = []
    try:
        with multiprocessing.Pool() as pool:
            results_positive_deltas = pool.starmap(
                _task_3_calculate_positive_th_delta_for_nodes, 
                tasks
            )
        end_time = datetime.now()
        print(f"Processing complete. Time taken: {end_time - start_time}")
    except Exception as e:
        print(f"An error occurred during parallel processing: {e}")
        return None

    return results_positive_deltas


# --- Task 4: Regional Y-Flux ---

def _task_4_calculate_y_flux_for_timestep(th_data_slice, vy_data_slice, node_indices_for_cells, element_volumes, element_region_map):
# ... existing code ...
    """
    Parallel worker function for Task 4.
    """
    try:
        # 1. Get TH and Vy for each node
        node_th = th_data_slice
        node_vy = vy_data_slice
        
        # 2. Calculate average TH and Vy for each element
        element_th = np.mean(node_th[node_indices_for_cells], axis=1)
        element_vy = np.mean(node_vy[node_indices_for_cells], axis=1)
        
        # 3. Calculate Y-Flux (Water Volume * Vy) for *each* element
        # (element_volumes * element_th) = Water Volume in the element
        # This is (m^3 * m/day) = m^4/day, which represents a flux volume
        element_y_flux_volume = (element_volumes * element_th) * element_vy
        
        # 4. Sum flux volumes by region
        regional_sums = np.zeros(5)
        for i in range(1, 6):
            region_mask = (element_region_map == i)
            regional_sums[i-1] = np.sum(element_y_flux_volume[region_mask])
            
        return regional_sums # Return array [sum_R1, sum_R2, ..., sum_R5]
        
    except Exception as e:
        print(f"Error in Task 4 worker: {e}")
        return np.zeros(5)

def run_task_4_calculations(mesh, th_data, vy_data, dates):
# ... existing code ...
    """
    Main orchestrator for Task 4 calculations.
    """
    # Reuse Task 2's geometric setup
    task4_statics = _setup_task_2_static_data(mesh)
    if task4_statics is None:
        return {} # Return empty results if setup failed

    node_indices, volumes, region_map = task4_statics
    
    tasks = []
    for i in range(len(dates)):
        tasks.append((
            th_data[i, :],
            vy_data[i, :],
            node_indices,
            volumes,
            region_map
        ))
        
    print(f"\nStarting parallel processing of {len(tasks)} time steps for Task 4...")
    start_time = datetime.now()

    results_y_flux = []
    try:
        with multiprocessing.Pool() as pool:
            results_y_flux = pool.starmap(
                _task_4_calculate_y_flux_for_timestep, 
                tasks
            )
        end_time = datetime.now()
        print(f"Processing complete. Time taken: {end_time - start_time}")
    except Exception as e:
        print(f"An error occurred during parallel processing: {e}")
        return {}
        
    print("Post-processing results for Task 4...")
    try:
        y_flux_timeseries = np.array(results_y_flux)
        cumulative_y_flux = np.cumsum(y_flux_timeseries, axis=0)
        
        # NOTE: Unit conversion for 'exoticgrass' is now done in analysis_runner.py
        # *before* this function is called. No conversion is needed here.
        
        region_cols_flux = [f"Region_{i+1}_Y_Flux_Volume" for i in range(5)]
        
        return {
            "y_flux_timeseries": y_flux_timeseries,
            "cumulative_y_flux": cumulative_y_flux,
            "column_names": region_cols_flux
        }
    except Exception as e:
        print(f"An error occurred during post-processing: {e}")
        return {}


# --- Task 5: Vy Heatmap ---

def run_task_5_calculations(vy_data, dates=None):
    """
    Main orchestrator for Task 5 calculations (Vy).
    """
    print("Calculating time-average Vy for all nodes...")
    try:
        avg_vy_all_nodes = np.mean(vy_data, axis=0)
        vy_arr = np.asarray(vy_data)
        seasonal_indices = _season_indices(dates)
        seasonal_avgs = _calculate_seasonal_node_means(vy_arr, dates)

        seasonal_series = {}
        for season_key, idx_list in seasonal_indices.items():
            if idx_list:
                seasonal_series[season_key] = vy_arr[idx_list, :]

        return {
            "overall": avg_vy_all_nodes,
            "seasonal": seasonal_avgs,
            "season_order": SEASON_KEYS,
            "seasonal_series": seasonal_series
        }
    except Exception as e:
        print(f"Error calculating time-average Vy: {e}")
        return None

# --- Task 6: Vz Heatmap ---

def run_task_6_calculations(vz_data, dates=None):
    """
    Main orchestrator for Task 6 calculations (Vz).
    """
    print("Calculating time-average Vz for all nodes...")
    try:
        vz_arr = np.asarray(vz_data)
        avg_vz_all_nodes = np.mean(vz_arr, axis=0)
        seasonal_indices = _season_indices(dates)
        seasonal_avgs = _calculate_seasonal_node_means(vz_arr, dates)

        seasonal_series = {}
        for season_key, idx_list in seasonal_indices.items():
            if idx_list:
                seasonal_series[season_key] = vz_arr[idx_list, :]

        return {
            "overall": avg_vz_all_nodes,
            "seasonal": seasonal_avgs,
            "season_order": SEASON_KEYS,
            "seasonal_series": seasonal_series
        }
    except Exception as e:
        print(f"Error calculating time-average Vz: {e}")
        return None

# --- Task 7: TH Heatmap (NEW) ---

def run_task_7_calculations(th_data, dates=None):
    """
    Main orchestrator for Task 7 calculations (TH).
    """
    print("Calculating time-average TH for all nodes...")
    try:
        th_arr = np.asarray(th_data)
        avg_th_all_nodes = np.mean(th_arr, axis=0)
        seasonal_indices = _season_indices(dates)
        seasonal_avgs = _calculate_seasonal_node_means(th_arr, dates)

        seasonal_series = {}
        for season_key, idx_list in seasonal_indices.items():
            if idx_list:
                seasonal_series[season_key] = th_arr[idx_list, :]

        return {
            "overall": avg_th_all_nodes,
            "seasonal": seasonal_avgs,
            "season_order": SEASON_KEYS,
            "seasonal_series": seasonal_series
        }
    except Exception as e:
        print(f"Error calculating time-average TH: {e}")
        return None

