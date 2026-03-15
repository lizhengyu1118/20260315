# -*- coding: utf-8 -*-
"""
Main script (Orchestrator) to run modular data analysis tasks.

This script is responsible for the overall workflow:
1.  Finds all available simulation folders.
2.  Prompts the user to select which folder(s) to analyze.
3.  Prompts the user to select which task(s) to run.
4.  Loops through each selected folder.
5.  Inside each folder, it loads all data (Mesh, TH, V, etc.) using HydrusModel.
6.  Applies unit conversions (cm->m) and coordinate transformations (slope flattening).
7.  Loops through each selected task.
8.  For each task, it calls the corresponding functions from:
    - analysis_calculations.py (to get numerical results)
    - analysis_plotting.py (to generate plots)
9.  Handles email notifications on success or failure.
"""

import os
import sys
import numpy as np
import multiprocessing
from datetime import datetime
import pandas as pd

# Safe CSV writer: write to temp then replace, with fallback names if target locked.
def _safe_write_df_csv(df, target_path, index=True, max_attempts=5):
    """Attempt to write DataFrame to target_path. If target is locked, try
    alternate filenames with _v2, _v3 suffixes. Returns the actual path written.
    """
    directory = os.path.dirname(target_path)
    base = os.path.basename(target_path)
    name, ext = os.path.splitext(base)
    for attempt in range(0, max_attempts):
        try:
            if attempt == 0:
                out_path = target_path
            else:
                out_path = os.path.join(directory, f"{name}_v{attempt}{ext}")
            # write to temporary then move
            tmp_path = os.path.join(directory, f".{name}.tmp{attempt}{ext}")
            df.to_csv(tmp_path, index=index)
            try:
                os.replace(tmp_path, out_path)
            except Exception:
                # if replace fails, try to move to alternate name
                try:
                    os.replace(tmp_path, out_path)
                except Exception:
                    # cleanup tmp and continue
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
                    continue
            return out_path
        except PermissionError:
            # target locked; try next attempt
            continue
        except Exception:
            # try next attempt
            continue
    raise PermissionError(f"Failed to write CSV to {target_path} after {max_attempts} attempts")

# --- Module Imports ---

# 1. Data Loader
try:
    from hydrus_parser import HydrusModel
except ImportError:
    print("Error: Could not find 'hydrus_parser.py'.")
    print("Please ensure 'hydrus_parser.py' is in the same directory.")
    sys.exit(1)

# 2. Calculation Engine
try:
    import analysis_calculations as calc
except ImportError:
    print("Error: Could not find 'analysis_calculations.py'.")
    print("Please ensure 'analysis_calculations.py' is in the same directory.")
    sys.exit(1)

# 3. Plotting Engine
try:
    import analysis_plotting as plot
except ImportError:
    print("Error: Could not find 'analysis_plotting.py'.")
    print("Please ensure 'analysis_plotting.py' is in the same directory.")
    sys.exit(1)

# 4. Styling & Configuration
try:
    from plot_styles import set_scientific_style, SEASONAL_MASK_CONFIG
except ImportError:
    print("Warning: 'plot_styles.py' not found.")
    print("Plots will use default matplotlib styling.")
    def set_scientific_style(grid_alpha=0.5):
        print("Using default plot style (plot_styles.py not found).")
        pass
    SEASONAL_MASK_CONFIG = {"enabled": False}

# 5. Email Notifier
try:
    import notify_on_exit
except ImportError:
    print("Warning: 'notify_on_exit.py' not found.")
    print("Email notification on completion will be disabled.")
    notify_on_exit = None

# --- Email Configuration ---
# (This section is hard-coded as requested)

SMTP_CONFIG = {
    "server": "smtp.gmail.com",
    "port": 587,
    "sender_email": "lizhengyu1118@gmail.com",
    "sender_password": "zcup lvjb ayre pxpd" 
}
RECIPIENT_EMAIL = "lizhengyu1118@gmail.com"

# --- Optional fixed profile date for Task 7 per-folder visualization ---
# Set to a string like "2013-06-02" to enable; set to None to disable.
TASK7_PROFILE_DATE = '2013-06-02'

# --- Task 9 layering configuration ---
# Layer thickness in meters (20 cm)
LAYER_THICKNESS_M = 0.2
# Surface estimation mode for layering: 'global' | 'plane_fit' | 'interpolate' | 'auto'
# Default 'plane_fit' will fit a plane to top-most nodes and use it as local surface.
LAYER_SURFACE_MODE = 'plane_fit'

# --- Helper Functions ---

def find_simulation_folders(root_dir):
    """
    Finds all subfolders in root_dir that contain a MESHTRIA.TXT file.
    """
    folders = []
    for entry in os.scandir(root_dir):
        if entry.is_dir():
            mesh_file_found = False
            try:
                for file in os.listdir(entry.path):
                    if file.lower() == "meshtria.txt":
                        mesh_file_found = True
                        break
            except OSError:
                continue
            if mesh_file_found:
                 folders.append(entry.name)
    return sorted(folders)

def prompt_for_folder(folders):
    """
    Displays a menu and asks the user to select one or more folders.
    """
    print("\nFound the following simulation folders:")
    for i, folder in enumerate(folders, 1):
        print(f"  [{i}] {folder}")

    while True:
        try:
            choice_str = input(f"\nWhich simulation(s) do you want to load?\n(Enter numbers separated by commas, e.g., '1,2', or 'all'): ")
            choice_str = choice_str.strip().lower()

            if choice_str == 'all':
                return folders # Return all found folders
            
            selected_folders = []
            invalid_folders = []
            parts = choice_str.split(',')
            
            if not parts:
                raise ValueError("Input is empty.")

            for part in parts:
                part = part.strip()
                if not part: continue
                
                choice_index = int(part) - 1
                if 0 <= choice_index < len(folders):
                    folder_name = folders[choice_index]
                    if folder_name not in selected_folders:
                        selected_folders.append(folder_name)
                else:
                    invalid_folders.append(part)
            
            if invalid_folders:
                print(f"Error: Invalid folder number(s) provided: {', '.join(invalid_folders)}. Please try again.")
            elif not selected_folders:
                print("Error: No valid folders selected. Please try again.")
            else:
                return sorted(selected_folders) # Return the list of selected folder names

        except ValueError:
            print("Invalid input. Please enter numbers separated by commas (e.g., '1,2') or 'all'.")
            
def prompt_for_task():
    """
    Displays a menu and asks the user to select one or more analysis tasks.
    """
    print("\nSelect the analysis task(s) to run:")
    print("  [1] Task 1: Low Moisture Volume (TH < 0.12) Below 1m Interface (Plot)")
    print("  [2] Task 2: Annual Moisture Deficit (theta_fc=0.2, theta_dsl=0.12) (CSV)")
    print("  [3] Task 3: Dry-layer Volume CV (CSV) — 新功能，计算干层体积的 mean/std/cv")
    print("  [4] Task 4: (deprecated) Cumulative Y-Direction Flux by Y-Axis Region")
    print("  [5] Task 5: (deprecated) Y-Velocity (Vy) Average Heatmap — disabled")
    print("  [6] Task 6: Z-Velocity (Vz) Average Heatmap at Y-Z Profile (Plot)")
    print("  [7] Task 7: Soil Moisture (TH) Average Heatmap at Y-Z Profile (Plot)") # NEW
    print("  [8] Task 8: Combined Task 2 Bar Plot (exoticshrub, exoticgrass, arablecrop, naturalgrass)") # NEW
    print("  [9] Task 9: Mean TH time series per land-use (CSV and combined CSV)")
    
    while True:
        try:
            choice_str = input("\nWhich task(s) do you want to run?\n(Enter numbers separated by commas, e.g., '1,2,5', or 'all'): ")
            choice_str = choice_str.strip().lower()

            if choice_str == 'all':
                return [1, 2, 3, 4, 5, 6, 7, 8, 9]
            
            tasks = []
            invalid_tasks = []
            
            parts = choice_str.split(',')
            if not parts:
                raise ValueError("Input is empty.")

            for part in parts:
                part = part.strip()
                if not part: continue
                
                choice_int = int(part)
                if 1 <= choice_int <= 9:
                    if choice_int not in tasks:
                         tasks.append(choice_int)
                else:
                    invalid_tasks.append(part)
            
            if invalid_tasks:
                print(f"Error: Invalid task number(s) provided: {', '.join(invalid_tasks)}. Please only use numbers 1-9.") # NEW
            elif not tasks:
                 print("Error: No valid tasks entered. Please try again.")
            else:
                return sorted(tasks)
                
        except ValueError:
            print("Invalid input. Please enter numbers separated by commas (e.g., '1,3,4') or 'all'.")

# --- Main Orchestration Function ---

def run_analysis():
    """
    Main orchestration function.
    """
    
    # 1. Find simulation folders
    project_dir = os.path.dirname(os.path.abspath(__file__))
    sim_folders = find_simulation_folders(project_dir)
    
    if not sim_folders:
        print(f"Error: No simulation folders containing MESHTRIA.TXT found in {project_dir}")
        sys.exit(1)
    
    # 2. Create the central output directory
    output_dir = os.path.join(project_dir, "analysis_results")
    try:
        os.makedirs(output_dir, exist_ok=True)
        print(f"Ensured output directory exists: {os.path.abspath(output_dir)}")
    except Exception as e:
        print(f"Error: Could not create output directory at {output_dir}. Reason: {e}")
        sys.exit(1)
        
    # 3. Prompt user for tasks and folders
    tasks_to_run = prompt_for_task()
    selected_folder_names = prompt_for_folder(sim_folders)
    
    print(f"\n--- Preparing to run {len(tasks_to_run)} task(s) on {len(selected_folder_names)} folder(s) ---")
    
    # --- MODIFICATION: Add caches for cross-folder outputs ---
    global_results_cache = {}
    # Cache mean TH timeseries per folder for Task 9 combined output
    mean_th_cache = {}
    # Cache CV (std/mean) timeseries per folder for Task 9 combined output
    mean_cv_cache = {}
    # Cache dry-layer volume timeseries and stats per folder (for new Task 3)
    dry_vol_ts_cache = {}
    dry_vol_stats_cache = {}
    # Cache Task 7 (TH) results per folder to avoid cross-folder reuse
    task7_results_cache = {}
    task7_dsl_cache = {}
    # Cache meshes for cross-folder combined plots
    mesh_cache = {}
    # Cache date-specific TH slices for Task 7 when a fixed date is set
    task7_date_cache = {}
    task7_dsl_date_cache = {}
    # Cache Task 6 results for unified color scaling
    task6_cache = {}
    # --- End MODIFICATION ---

    # 4. === MAIN FOLDER LOOP ===
    for selected_folder_name in selected_folder_names:
        
        print(f"\n=======================================================")
        print(f"=== PROCESSING FOLDER: {selected_folder_name} ===")
        print(f"=======================================================\n")
        
        selected_folder_path = os.path.join(project_dir, selected_folder_name)

        # 5. Load all data into memory
        print(f"Loading data from: {selected_folder_path}")
        loader = HydrusModel(selected_folder_path)
        
        if not loader.load_all_data():
            print(f"Data loading failed for {selected_folder_name}. Skipping folder.")
            continue # Skip to the next folder
            
        mesh = loader.get_mesh()
        dates = loader.get_dates()
        
        if mesh is None or not dates:
            print(f"Error: Mesh or Dates were not loaded correctly for {selected_folder_name}. Skipping folder.")
            continue

        # 6. Apply Mesh Unit Conversion (cm -> m)
        print("Checking model coordinate units...")
        points = mesh.points
        y_coords = points[:, 1]
        
        if np.any(y_coords > 2.5) or np.any(y_coords < -2.5):
            print("Unit check: Centimeters detected (Y > 2.5 or < -2.5).")
            print("Converting all mesh coordinates (X, Y, Z) from CM to M...")
            mesh.points = points / 100.0
            print(f"Conversion complete. New Y-bounds: [{np.min(mesh.points[:,1]):.2f}m, {np.max(mesh.points[:,1]):.2f}m]")
        else:
            print("Unit check: Meters assumed.")

        # 7. Apply V.TXT Unit Conversion (cm/day -> m/day)
        # This modifies the data in the loader object *before* tasks are run.
        if selected_folder_name == "exoticgrass":
            print("Applying V.TXT unit conversion for 'exoticgrass' (dividing by 100)...")
            try:
                loader.data_in_memory['Vx'] = loader.data_in_memory['Vx'] / 100.0
                loader.data_in_memory['Vy'] = loader.data_in_memory['Vy'] / 100.0
                loader.data_in_memory['Vz'] = loader.data_in_memory['Vz'] / 100.0
                loader.data_in_memory['V_mag'] = loader.data_in_memory['V_mag'] / 100.0
                print("V.TXT (Vx, Vy, Vz, V_mag) conversion complete.")
            except KeyError:
                print("Warning: Could not apply V.TXT conversion, velocity data missing.")
            except Exception as e:
                print(f"Error during V.TXT conversion: {e}")
        
        # 8. Apply Coordinate Transformation (Slope Flattening)
        print("Applying 12-degree coordinate rotation to flatten geometry...")
        try:
            angle_rad = np.deg2rad(12.0)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            
            points = mesh.points
            x_coords = points[:, 0]
            z_coords = points[:, 2]
            
            top_nodes_mask = np.abs(x_coords) < 0.1
            z_hinge = 0.0
            
            if np.any(top_nodes_mask):
                z_hinge = np.max(z_coords[top_nodes_mask])
                print(f"Rotation hinge identified at (X~0, Z={z_hinge:.2f}m)")
            else:
                z_hinge = np.max(z_coords)
                print(f"Warning: No nodes found near X=0. Using max Z ({z_hinge:.2f}m) as rotation hinge.")
                
            x_orig = np.copy(x_coords)
            z_orig = np.copy(z_coords)
            z_translated = z_orig - z_hinge
            
            x_rotated = x_orig * cos_a - z_translated * sin_a
            z_rotated = x_orig * sin_a + z_translated * cos_a
            
            z_new = z_rotated + z_hinge
            
            mesh.points[:, 0] = x_rotated
            mesh.points[:, 2] = z_new
            
            print("Coordinate transformation complete.")
            points = mesh.points
            print(f"New X-Bounds: [{np.min(points[:,0]):.2f}m, {np.max(points[:,0]):.2f}m]")
            print(f"New Y-Bounds: [{np.min(points[:,1]):.2f}m, {np.max(points[:,1]):.2f}m]")
            print(f"New Z-Bounds: [{np.min(points[:,2]):.2f}m, {np.max(points[:,2]):.2f}m]")
            
        except Exception as e:
            print(f"Error during coordinate transformation: {e}")
            print("Continuing with original sloped geometry.")

        # Cache the transformed mesh for potential cross-folder plots
        mesh_cache[selected_folder_name] = mesh

        # 9. Get time-series data
        th_data = loader.get_data_by_name('TH')
        if th_data is None:
            print(f"Error: TH data was not loaded correctly for {selected_folder_name}. Skipping folder.")
            continue
            
        print(f"Successfully loaded {len(dates)} time steps.")

        # 10. === MAIN TASK LOOP ===
        print(f"--- Executing tasks for {selected_folder_name}: {tasks_to_run} ---")
        for task_to_run in tasks_to_run:
        
            # Generate standardized file prefix for this task
            run_date_str = datetime.now().strftime('%Y%m%d')
            base_filename_prefix = f"{run_date_str}_{selected_folder_name}_Task{task_to_run}"
            
            task_name_map = {
                1: "Task1_LowMoisture",
                2: "Task2_TotalDeficit",
                3: "Task3_DryLayerVolume",
                4: "Task4_Deprecated",
                5: "Task5_Deprecated",
                6: "Task6_VzHeatmap",
                7: "Task7_THHeatmap", # NEW
                8: "Task8_CombinedBar", # NEW
                9: "Task9_LayeredMean" # NEW
            }
            task_name = task_name_map.get(task_to_run, f"UnknownTask{task_to_run}")
            base_filename_prefix = f"{run_date_str}_{selected_folder_name}_{task_name}"
            
            # Apply global plot style
            if task_to_run in [1, 2, 4, 5, 6, 7, 8, 9]:
                set_scientific_style(grid_alpha=0.3)
            
            # --- Task 1 Execution ---
            if task_to_run == 1:
                print("\n--- Running Task 1 ---")
                results = calc.run_task_1_calculations(mesh, th_data, dates)
                calc.save_results_csv(
                    output_dir, 
                    f"{base_filename_prefix}_data", 
                    dates, 
                    results, 
                    "Volume_m3"
                )
                plot.plot_task_1(dates, results, output_dir, base_filename_prefix)

            # --- Task 2 Execution ---
            elif task_to_run == 2:
                print("\n--- Running Task 2 ---")
                results = calc.run_task_2_calculations(mesh, th_data, dates)
                
                # --- MODIFICATION: Store results if Task 8 is also selected ---
                if 8 in tasks_to_run:
                    print(f"Caching Task 2 results for {selected_folder_name} for use in Task 8.")
                    global_results_cache[selected_folder_name] = results
                # --- End MODIFICATION ---

                deficit_ts = results.get("deficit_timeseries") if results else None
                annual_years = results.get("annual_deficit_years") if results else None
                annual_values = results.get("annual_deficit_values") if results else None

                if deficit_ts is None or not annual_years or not annual_values:
                    print("Warning: Task 2 calculations returned no data. Skipping CSV and plotting.")
                    continue

                # Save CSVs
                calc.save_results_csv(
                    output_dir,
                    f"{base_filename_prefix}_deficit_timeseries_data",
                    dates,
                    deficit_ts,
                    "Deficit_m3"
                )
                calc.save_results_csv(
                    output_dir,
                    f"{base_filename_prefix}_deficit_annual_total_data",
                    annual_years,
                    annual_values,
                    "Annual_Deficit_m3_day"
                )
                
                # Generate plots
                plot.plot_task_2_charts(dates, results, output_dir, base_filename_prefix)
                    
            # --- Task 3 Execution (REPLACED) ---
            elif task_to_run == 3:
                print("\n--- Running Task 3 (Dry-layer volume CV per folder) ---")
                # Ensure TH as 2D array (T x N)
                try:
                    th_arr = np.asarray(th_data)
                    if th_arr.ndim != 2:
                        th_arr = np.vstack(list(th_data))
                except Exception:
                    try:
                        th_arr = np.vstack(list(th_data))
                    except Exception as e:
                        print(f"Error: Failed to assemble TH time series for {selected_folder_name}: {e}")
                        continue

                # Reuse Task 1 calculation which computes dry-layer volume per timestep
                try:
                    volumes = calc.run_task_1_calculations(mesh, th_arr, dates)
                    volumes = np.asarray(volumes)
                except Exception as e:
                    print(f"Error: Failed to compute dry-layer volumes for {selected_folder_name}: {e}")
                    continue

                # Compute stats (mean, std, cv) across time
                try:
                    mean_vol = float(np.nanmean(volumes))
                    std_vol = float(np.nanstd(volumes))
                    cv_vol = float(std_vol / mean_vol) if np.isfinite(mean_vol) and abs(mean_vol) > 1e-12 else np.nan
                except Exception:
                    mean_vol = np.nan
                    std_vol = np.nan
                    cv_vol = np.nan
                # Cache for combined outputs (no per-folder CSV written)
                try:
                    dry_vol_ts_cache[selected_folder_name] = (list(pd.to_datetime(dates).strftime('%Y-%m-%d')), list(volumes))
                    dry_vol_stats_cache[selected_folder_name] = {'mean': mean_vol, 'std': std_vol, 'cv': cv_vol}
                except Exception:
                    dry_vol_ts_cache[selected_folder_name] = (None, list(volumes))
                    dry_vol_stats_cache[selected_folder_name] = {'mean': mean_vol, 'std': std_vol, 'cv': cv_vol}

            # --- Task 4 Execution (COMMENTED OUT - replaced by new Task 3) ---
            # elif task_to_run == 4:
            #     print("\n--- Running Task 4 ---")
            #     vy_data = loader.get_data_by_name('Vy')
            #     if vy_data is None:
            #         print("Error: Task 4 requires 'Vy' data. Skipping task.")
            #         continue
            #     
            #     results = calc.run_task_4_calculations(mesh, th_data, vy_data, dates)
            #     
            #     # Save both CSVs
            #     calc.save_results_csv(output_dir, f"{base_filename_prefix}_daily_y_flux_data",
            #         dates, results["y_flux_timeseries"], results["column_names"], is_multi_region=True)
            #     calc.save_results_csv(output_dir, f"{base_filename_prefix}_cumulative_y_flux_data",
            #         dates, results["cumulative_y_flux"], results["column_names"], is_multi_region=True)
            #
            #     # Generate both plots
            #     plot.plot_task_4_charts(dates, results, output_dir, base_filename_prefix)

            # --- Task 5 Execution (COMMENTED OUT - replaced by new Task 3) ---
            # elif task_to_run == 5:
            #     print("\n--- Running Task 5 ---")
            #     vy_data = loader.get_data_by_name('Vy')
            #     if vy_data is None:
            #         print("Error: Task 5 requires 'Vy' data. Skipping task.")
            #         continue
            #     
            #     task5_results = calc.run_task_5_calculations(vy_data, dates)
            #     if task5_results is None or task5_results.get("overall") is None:
            #         print("Warning: Task 5 calculations returned no data. Skipping plotting.")
            #         continue
            #     th_mask_results = None
            #     if SEASONAL_MASK_CONFIG.get('enabled', False):
            #         th_mask_results = task7_results_cache.get(selected_folder_name)
            #         if th_mask_results is None:
            #             th_mask_results = calc.run_task_7_calculations(th_data, dates)
            #             task7_results_cache[selected_folder_name] = th_mask_results
            #     plot.plot_task_5_heatmaps(
            #         task5_results,
            #         mesh,
            #         output_dir,
            #         base_filename_prefix,
            #         th_mask_results
            #     )

            # --- Task 6 Execution ---
            elif task_to_run == 6:
                print("\n--- Running Task 6 ---")
                vz_data = loader.get_data_by_name('Vz')
                if vz_data is None:
                    print("Error: Task 6 requires 'Vz' data. Skipping task.")
                    continue
                
                task6_results = calc.run_task_6_calculations(vz_data, dates)
                if task6_results is None or task6_results.get("overall") is None:
                    print("Warning: Task 6 calculations returned no data. Skipping plotting.")
                    continue
                th_mask_results = None
                if SEASONAL_MASK_CONFIG.get('enabled', False):
                    th_mask_results = task7_results_cache.get(selected_folder_name)
                    if th_mask_results is None:
                        th_mask_results = calc.run_task_7_calculations(th_data, dates)
                        task7_results_cache[selected_folder_name] = th_mask_results
                # Cache for unified color limits; plot after loop
                task6_cache[selected_folder_name] = {
                    "results": task6_results,
                    "mesh": mesh,
                    "output_prefix": base_filename_prefix,
                    "th_mask_results": th_mask_results
                }

            # --- Task 9 Execution (Layered plane_fit -> per-layer time series and stats) ---
            elif task_to_run == 9:
                print("\n--- Running Task 9 (layered): plane_fit surface, 0.2m layers, output per-layer time series and stats ---")
                try:
                    pts = np.asarray(mesh.points)
                    x = pts[:, 0]
                    y = pts[:, 1]
                    z = pts[:, 2]
                    n_nodes = z.size
                except Exception as e:
                    print(f"Error: Failed to read mesh points for {selected_folder_name}: {e}")
                    continue

                # Plane fit to top-most nodes
                try:
                    surface_mode = LAYER_SURFACE_MODE
                    # choose top candidates (top 5% or at least 20 nodes)
                    top_frac = 0.05
                    k = max(int(n_nodes * top_frac), 20)
                    idx_top = np.argsort(z)[-k:]
                    A = np.column_stack([x[idx_top], y[idx_top], np.ones_like(idx_top, dtype=float)])
                    coeffs, *_ = np.linalg.lstsq(A, z[idx_top], rcond=None)
                    a, b, c = coeffs[0], coeffs[1], coeffs[2]
                    surface_z_node = a * x + b * y + c
                except Exception as e:
                    print(f"Warning: Plane fit failed for {selected_folder_name}: {e}. Falling back to global max(z) as surface.")
                    surface_z_node = np.full_like(z, np.nan, dtype=float)
                    surface_z_node[:] = float(np.nanmax(z))

                # Compute depth and layer indices
                depth = surface_z_node - z
                depth[~np.isfinite(depth)] = 0.0
                depth[depth < 0.0] = 0.0
                layer_idx = np.floor(depth / LAYER_THICKNESS_M).astype(int)
                if layer_idx.size == 0:
                    print(f"Warning: No depth values computed for {selected_folder_name}. Skipping Task 9.")
                    continue
                n_layers = int(np.nanmax(layer_idx)) + 1

                # Build node lists per layer
                layers_nodes = [np.where(layer_idx == i)[0] for i in range(n_layers)]

                # Ensure TH data as ndarray (T x N)
                try:
                    th_arr = np.asarray(th_data)
                    if th_arr.ndim != 2:
                        # try to stack list of arrays
                        th_arr = np.vstack(list(th_data))
                except Exception:
                    # fallback to iterative build
                    series_list = list(th_data)
                    try:
                        th_arr = np.vstack(series_list)
                    except Exception as e:
                        print(f"Error: Failed to assemble TH time series for {selected_folder_name}: {e}")
                        continue

                T = th_arr.shape[0]

                # Compute per-layer time series and stats
                layer_ts_matrix = np.full((T, n_layers), np.nan, dtype=float)
                stats_rows = []
                for i in range(n_layers):
                    nodes = layers_nodes[i]
                    depth_min = i * LAYER_THICKNESS_M
                    depth_max = depth_min + LAYER_THICKNESS_M
                    n_in_layer = nodes.size
                    if n_in_layer == 0:
                        layer_ts = np.full(T, np.nan)
                        mean_over_time = np.nan
                        std_over_time = np.nan
                        cv = np.nan
                    else:
                        try:
                            vals = th_arr[:, nodes]
                            layer_ts = np.nanmean(vals, axis=1)
                            mean_over_time = float(np.nanmean(layer_ts))
                            std_over_time = float(np.nanstd(layer_ts))
                            cv = float(std_over_time / mean_over_time) if np.isfinite(mean_over_time) and abs(mean_over_time) > 1e-12 else np.nan
                        except Exception:
                            layer_ts = np.full(T, np.nan)
                            mean_over_time = np.nan
                            std_over_time = np.nan
                            cv = np.nan
                    layer_ts_matrix[:, i] = layer_ts
                    stats_rows.append({
                        'layer_index': i,
                        'depth_min_m': depth_min,
                        'depth_max_m': depth_max,
                        'n_nodes': int(n_in_layer),
                        'mean_theta_all_times': mean_over_time,
                        'std_theta_all_times': std_over_time,
                        'cv': cv
                    })

                # Save per-folder layer stats CSV
                try:
                    df_stats = pd.DataFrame(stats_rows)
                    stats_csv = os.path.join(output_dir, f"{base_filename_prefix}_Layered_MeanCV.csv")
                    df_stats.to_csv(stats_csv, index=False)
                    print(f"Saved layered stats CSV for {selected_folder_name} to {stats_csv}")
                except Exception as e:
                    print(f"Warning: Failed to save layered stats CSV for {selected_folder_name}: {e}")

                # Save per-folder layer time series CSV (rows=time, cols=layer_{i})
                try:
                    dates_index = pd.to_datetime(dates, errors='coerce')
                    df_ts = pd.DataFrame(layer_ts_matrix, index=dates_index)
                    # name columns
                    df_ts.columns = [f"layer_{i}" for i in range(n_layers)]
                    df_ts.index = pd.to_datetime(df_ts.index).strftime('%Y-%m-%d')
                    ts_csv = os.path.join(output_dir, f"{base_filename_prefix}_Layered_TimeSeries.csv")
                    df_ts.to_csv(ts_csv, index=True)
                    print(f"Saved layered time series CSV for {selected_folder_name} to {ts_csv}")
                except Exception as e:
                    print(f"Warning: Failed to save layered time series CSV for {selected_folder_name}: {e}")

                # For backward compatibility, also cache a simple overall mean and cv time series (domain-wide) so older combined outputs still work.
                try:
                    overall_mean_series = list(np.nanmean(th_arr, axis=1))
                    overall_std_series = list(np.nanstd(th_arr, axis=1))
                    overall_cv_series = [ (s/m if np.isfinite(m) and abs(m) > 1e-12 else np.nan) for m, s in zip(overall_mean_series, overall_std_series) ]
                    mean_th_cache[selected_folder_name] = (list(pd.to_datetime(dates).strftime('%Y-%m-%d')), overall_mean_series)
                    mean_cv_cache[selected_folder_name] = (list(pd.to_datetime(dates).strftime('%Y-%m-%d')), overall_cv_series)
                except Exception:
                    # ignore caching errors
                    pass

            # --- Task 7 Execution (NEW) ---
            elif task_to_run == 7:
                print("\n--- Running Task 7 ---")
                # TH data is already loaded and checked
                
                if TASK7_PROFILE_DATE:
                    # Use fixed date: store TH slice for later combined plotting
                    try:
                        dt_series = list(np.asarray(dates))
                        dt_target = np.datetime64(TASK7_PROFILE_DATE)
                        matches = [i for i, dt in enumerate(pd.to_datetime(dt_series, errors='coerce')) if dt == pd.to_datetime(TASK7_PROFILE_DATE)]
                        if not matches:
                            print(f"Warning: Target date {TASK7_PROFILE_DATE} not found for folder {selected_folder_name}. Skipping Task 7 for this folder.")
                        else:
                            idx = matches[0]
                            task7_date_cache[selected_folder_name] = {
                                "th_slice": th_data[idx],
                                "mesh": mesh
                            }
                            metrics = plot.compute_task7_dsl_metrics(
                                th_data[idx],
                                mesh,
                                season_key=TASK7_PROFILE_DATE,
                                depth_min=1.0
                            )
                            if metrics:
                                task7_dsl_date_cache[selected_folder_name] = metrics
                            print(f"Cached TH slice for {selected_folder_name} at date {TASK7_PROFILE_DATE} (index {idx}).")
                    except Exception as e:
                        print(f"Warning: Failed to cache date-specific data for {selected_folder_name}: {e}")
                    # Skip seasonal plotting when a fixed date is specified
                    continue
                else:
                    th_results = task7_results_cache.get(selected_folder_name)
                    if th_results is None:
                        th_results = calc.run_task_7_calculations(th_data, dates)
                        task7_results_cache[selected_folder_name] = th_results
                    if th_results is not None and th_results.get("overall") is not None:
                        dsl_metrics = plot.plot_task_7_heatmaps(th_results, mesh, output_dir, base_filename_prefix)
                        if dsl_metrics:
                            task7_dsl_cache[selected_folder_name] = dsl_metrics
                    else:
                        print("Warning: Task 7 calculations returned no data. Skipping plotting.")
        
        print(f"\n--- Finished processing folder: {selected_folder_name} ---")

    print("\n--- All selected folders processed. ---")

    # --- NEW: Combined dry-layer outputs (run when Task 3 selected) ---
    if 3 in tasks_to_run:
        print("\n--- Running Task 3 Combined Outputs: dry-layer volume stats across selected folders ---")
        if not dry_vol_stats_cache:
            print("Warning: No dry-layer stats cached. Ensure Task 3 was run for each folder.")
        else:
            rows = []
            for veg, stats in dry_vol_stats_cache.items():
                rows.append({
                    'vegetation': veg,
                    'mean_volume_m3': stats.get('mean', np.nan),
                    'std_volume_m3': stats.get('std', np.nan),
                    'cv': stats.get('cv', np.nan)
                })
            df_dry_comb = pd.DataFrame(rows).set_index('vegetation')
            run_date_str = datetime.now().strftime('%Y%m%d')
            dry_csv = os.path.join(output_dir, f"{run_date_str}_ALL_DryLayerVolume_Stats_Combined.csv")
            try:
                written = _safe_write_df_csv(df_dry_comb, dry_csv, index=True)
                print(f"Saved combined dry-layer stats CSV to {written}")
            except Exception as e:
                print(f"Warning: Failed to save combined dry-layer CSV to {dry_csv}: {e}")

            # Also write combined timeseries for dry-layer volumes across vegetation
            try:
                all_have_dates = all(dts is not None for dts, _ in dry_vol_ts_cache.values())
                if all_have_dates:
                    series_dict = {}
                    for veg, (dts, vals) in dry_vol_ts_cache.items():
                        idx = pd.to_datetime(dts).strftime('%Y-%m-%d')
                        series_dict[veg] = pd.Series(vals, index=idx)
                    df_ts_comb = pd.concat(series_dict, axis=1)
                    df_ts_comb.index.name = 'date'
                else:
                    max_len = max(len(vals) for _, vals in dry_vol_ts_cache.values())
                    data = {}
                    for veg, (_, vals) in dry_vol_ts_cache.items():
                        padded = list(vals) + [np.nan] * (max_len - len(vals))
                        data[veg] = padded
                    df_ts_comb = pd.DataFrame(data)
                    df_ts_comb.index.name = 'time_index'

                ts_csv = os.path.join(output_dir, f"{run_date_str}_ALL_DryLayerVolume_Timeseries_Combined.csv")
                try:
                    written_ts = _safe_write_df_csv(df_ts_comb, ts_csv, index=True)
                    print(f"Saved combined dry-layer timeseries CSV to {written_ts}")
                except Exception as e:
                    print(f"Warning: Failed to save combined dry-layer timeseries CSV to {ts_csv}: {e}")
            except Exception as e:
                print(f"Warning: Failed to assemble combined dry-layer timeseries: {e}")

    # --- NEW: Plot Task 6 with unified color limits ---
    if task6_cache:
        try:
            finite_vals = []
            for entry in task6_cache.values():
                overall = entry["results"].get("overall")
                if overall is None:
                    continue
                arr = np.asarray(overall).ravel()
                arr = arr[np.isfinite(arr)]
                if arr.size:
                    finite_vals.append(arr)

            if finite_vals:
                all_vals = np.concatenate(finite_vals)
                mean_val = float(np.nanmean(all_vals))
                std_val = float(np.nanstd(all_vals))
                if std_val <= 0:
                    pad = max(abs(mean_val) * 0.1, 1e-3)
                    manual_limits = (mean_val - pad, mean_val + pad)
                else:
                    manual_limits = (mean_val - std_val, mean_val + std_val)
            else:
                manual_limits = (-1.0, 1.0)

            # Apply to plotting config so all Task 6 plots share the same limits
            if hasattr(plot, "PLOT_STYLES"):
                cfg = plot.PLOT_STYLES.get("TASK6_HEATMAP_CONFIG", {})
                cfg["manual_color_limits"] = manual_limits
                plot.PLOT_STYLES["TASK6_HEATMAP_CONFIG"] = cfg
                print(f"Task 6 unified color limits set to {manual_limits}")
            for folder_name, entry in task6_cache.items():
                plot.plot_task_6_heatmaps(
                    entry["results"],
                    entry["mesh"],
                    output_dir,
                    entry["output_prefix"],
                    entry["th_mask_results"]
                )
        except Exception as e:
            print(f"Warning: Failed to generate unified Task 6 plots: {e}")

    # --- NEW: Task 7 combined outputs ---
    if 7 in tasks_to_run:
        if TASK7_PROFILE_DATE:
            veg_order = ["naturalgrass", "arablecrop", "exoticshrub", "exoticgrass"]
            missing = [v for v in veg_order if v not in task7_date_cache]
            if missing:
                print(f"Warning: Cannot generate date-specific combined plot (Task 7). Missing data for: {', '.join(missing)}")
            else:
                run_date_str = datetime.now().strftime('%Y%m%d')
                base_prefix = f"{run_date_str}_ALL_Task7_DateProfiles_{TASK7_PROFILE_DATE.replace('-', '')}"
                try:
                    plot.plot_task7_date_combined(
                        task7_date_cache,
                        veg_order,
                        output_dir,
                        base_prefix,
                        TASK7_PROFILE_DATE
                    )
                except Exception as e:
                    print(f"Warning: Failed to generate Task 7 date combined plot: {e}")
                combined_rows = []
                for veg in veg_order:
                    metrics = task7_dsl_date_cache.get(veg)
                    if not metrics:
                        continue
                    for season_key, rows in metrics.items():
                        for row in rows:
                            out = dict(row)
                            out["vegetation"] = veg
                            combined_rows.append(out)
                if combined_rows:
                    df_comb = pd.DataFrame(combined_rows)
                    cols_order = [
                        "vegetation",
                        "season",
                        "profile_label",
                        "x_profile_m",
                        "dsl_area_frac",
                        "dsl_centroid_y",
                        "dsl_centroid_z",
                        "dsl_thickness_m",
                        "dsl_mean_theta"
                    ]
                    df_comb = df_comb[[c for c in cols_order if c in df_comb.columns] + [c for c in df_comb.columns if c not in cols_order]]
                    csv_path = os.path.join(output_dir, f"{run_date_str}_ALL_Task7_DSLMetrics_{TASK7_PROFILE_DATE.replace('-', '')}.csv")
                    try:
                        df_comb.to_csv(csv_path, index=False)
                        print(f"Saved date-specific DSL metrics to {csv_path}")
                    except Exception as e:
                        print(f"Warning: Failed to save date-specific DSL metrics CSV: {e}")
                else:
                    print("Warning: No DSL metrics available for date-specific Task 7 output.")
        else:
            veg_order = ["exoticshrub", "exoticgrass", "arablecrop", "naturalgrass"]
            missing = [v for v in veg_order if v not in task7_results_cache or v not in mesh_cache]
            if missing:
                print(f"Warning: Cannot generate summer combined plot (Task 7). Missing data for: {', '.join(missing)}")
            else:
                run_date_str = datetime.now().strftime('%Y%m%d')
                base_prefix = f"{run_date_str}_ALL_Task7_SummerProfilesCombined"
                try:
                    plot.plot_task7_summer_combined(
                        task7_results_cache,
                        mesh_cache,
                        veg_order,
                        output_dir,
                        base_prefix
                    )
                except Exception as e:
                    print(f"Warning: Failed to generate Task 7 summer combined plot: {e}")
                # Write DSL metrics combined CSV
                combined_rows = []
                for veg in veg_order:
                    metrics = task7_dsl_cache.get(veg)
                    if not metrics:
                        continue
                    for season_key, rows in metrics.items():
                        for row in rows:
                            out = dict(row)
                            out["vegetation"] = veg
                            combined_rows.append(out)
                if combined_rows:
                    df_comb = pd.DataFrame(combined_rows)
                    cols_order = [
                        "vegetation",
                        "season",
                        "profile_label",
                        "x_profile_m",
                        "dsl_area_frac",
                        "dsl_centroid_y",
                        "dsl_centroid_z",
                        "dsl_thickness_m",
                        "dsl_mean_theta"
                    ]
                    df_comb = df_comb[[c for c in cols_order if c in df_comb.columns] + [c for c in df_comb.columns if c not in cols_order]]
                    csv_path = os.path.join(output_dir, f"{run_date_str}_ALL_Task7_DSLMetrics.csv")
                    try:
                        df_comb.to_csv(csv_path, index=False)
                        print(f"Saved combined DSL metrics to {csv_path}")
                    except Exception as e:
                        print(f"Warning: Failed to save combined DSL metrics CSV: {e}")
    
    # --- MODIFICATION: Task 8 Execution (After folder loop) ---
    if 8 in tasks_to_run:
        print("\n--- Running Task 8 ---")
        
        # Define the 4 required folders and their plot order
        folders_to_plot = ["exoticshrub", "exoticgrass", "arablecrop", "naturalgrass"]
        plot_order_map = {
            "exoticshrub": (0, 1), # Top-left
            "exoticgrass": (0, 0), # Top-right
            "arablecrop":  (1, 1), # Bottom-left
            "naturalgrass": (1, 0) # Bottom-right
        }
        
        # Check if we have data for all 4
        missing_folders = [f for f in folders_to_plot if f not in global_results_cache]
        
        if missing_folders:
            print(f"Error: Cannot run Task 8. Missing Task 2 data for: {', '.join(missing_folders)}")
            print("Please re-run and ensure you select Task 2 and all four required folders.")
        else:
            print("Found data for all 4 required folders. Generating combined plot...")
            run_date_str = datetime.now().strftime('%Y%m%d')
            base_filename_prefix = f"{run_date_str}_ALL_Task8_CombinedBar"
            
            # Apply style just before plotting
            set_scientific_style(grid_alpha=0.3)
            
            plot.plot_task_8_combined_bar(
                global_results_cache,
                folders_to_plot,
                plot_order_map,
                output_dir,
                base_filename_prefix
            )
    # --- NEW: Task 9 combined outputs (Mean and CV) ---
    if 9 in tasks_to_run:
        print("\n--- Running Task 9 Combined Outputs: mean and CV across selected folders ---")
        if not mean_th_cache:
            print("Warning: No mean TH data cached. Ensure Task 9 was run for each folder.")
        else:
            try:
                # Combined mean (align by dates if available)
                all_have_dates = all(dates_list is not None for dates_list, _ in mean_th_cache.values())
                run_date_str = datetime.now().strftime('%Y%m%d')
                if all_have_dates:
                    series_dict = {}
                    for veg, (dates_list, series) in mean_th_cache.items():
                        idx = pd.to_datetime(dates_list).strftime('%Y-%m-%d')
                        series_dict[veg] = pd.Series(series, index=idx)
                    df_mean_comb = pd.concat(series_dict, axis=1)
                    df_mean_comb.index.name = 'date'
                else:
                    max_len = max(len(s) for (_, s) in mean_th_cache.values())
                    data = {}
                    for veg, (_, s) in mean_th_cache.items():
                        padded = list(s) + [np.nan] * (max_len - len(s))
                        data[veg] = padded
                    df_mean_comb = pd.DataFrame(data)
                    df_mean_comb.index.name = 'time_index'

                mean_csv_path = os.path.join(output_dir, f"{run_date_str}_ALL_Mean_TH_Timeseries_Combined.csv")
                try:
                    written_mean = _safe_write_df_csv(df_mean_comb, mean_csv_path, index=True)
                    print(f"Saved combined mean TH timeseries CSV to {written_mean}")
                except Exception as e:
                    print(f"Warning: Failed to save combined mean TH CSV to {mean_csv_path}: {e}")

                # Combined CV
                all_have_dates_cv = all(dates_list is not None for dates_list, _ in mean_cv_cache.values())
                if all_have_dates_cv:
                    series_dict = {}
                    for veg, (dates_list, series) in mean_cv_cache.items():
                        idx = pd.to_datetime(dates_list).strftime('%Y-%m-%d')
                        series_dict[veg] = pd.Series(series, index=idx)
                    df_cv_comb = pd.concat(series_dict, axis=1)
                    df_cv_comb.index.name = 'date'
                else:
                    max_len = max(len(s) for (_, s) in mean_cv_cache.values())
                    data = {}
                    for veg, (_, s) in mean_cv_cache.items():
                        padded = list(s) + [np.nan] * (max_len - len(s))
                        data[veg] = padded
                    df_cv_comb = pd.DataFrame(data)
                    df_cv_comb.index.name = 'time_index'

                cv_csv_path = os.path.join(output_dir, f"{run_date_str}_ALL_CV_TH_Timeseries_Combined.csv")
                try:
                    written_cv = _safe_write_df_csv(df_cv_comb, cv_csv_path, index=True)
                    print(f"Saved combined CV timeseries CSV to {written_cv}")
                except Exception as e:
                    print(f"Warning: Failed to save combined CV CSV to {cv_csv_path}: {e}")

                # --- NEW: Combined layered mean across folders ---
                try:
                    # For each selected folder, find the latest Layered_MeanCV.csv in output_dir
                    layered_per_folder = {}
                    for veg in selected_folder_names:
                        candidates = []
                        try:
                            for fn in os.listdir(output_dir):
                                if fn.endswith('_Layered_MeanCV.csv') and f'_{veg}_' in fn:
                                    candidates.append(os.path.join(output_dir, fn))
                        except Exception:
                            candidates = []
                        if not candidates:
                            print(f"Warning: No layered stats CSV found for {veg} in {output_dir}. Skipping this vegetation in layered combine.")
                            continue
                        latest = max(candidates, key=lambda p: os.path.getmtime(p))
                        try:
                            df = pd.read_csv(latest)
                            if 'layer_index' not in df.columns or 'mean_theta_all_times' not in df.columns:
                                print(f"Warning: Unexpected format in layered stats file {latest}. Skipping.")
                                continue
                            layered_per_folder[veg] = df
                        except Exception as e:
                            print(f"Warning: Failed to read layered stats CSV {latest}: {e}")
                            continue

                    if not layered_per_folder:
                        print("Warning: No layered stats available for any folder. Skipping layered combined output.")
                    else:
                        # Determine max layer index
                        max_layer = 0
                        for df in layered_per_folder.values():
                            try:
                                ml = int(np.nanmax(df['layer_index']))
                                if ml > max_layer:
                                    max_layer = ml
                            except Exception:
                                continue

                        rows = []
                        for li in range(0, max_layer + 1):
                            row = {'layer_index': int(li)}
                            mean_vals = []
                            cv_vals = []
                            for veg, df in layered_per_folder.items():
                                sel = df[df['layer_index'] == li]
                                if not sel.empty:
                                    v_mean = sel['mean_theta_all_times'].values[0]
                                    v_cv = sel['cv'].values[0] if 'cv' in sel.columns else np.nan
                                    try:
                                        v_mean = float(v_mean)
                                    except Exception:
                                        v_mean = np.nan
                                    try:
                                        v_cv = float(v_cv)
                                    except Exception:
                                        v_cv = np.nan
                                else:
                                    v_mean = np.nan
                                    v_cv = np.nan
                                # store per-vegetation columns
                                row[f"{veg}_mean"] = v_mean
                                row[f"{veg}_cv"] = v_cv
                                mean_vals.append(v_mean)
                                cv_vals.append(v_cv)
                            # mean across vegetation types for this layer (ignoring NaN)
                            try:
                                row['mean_across_vegetation_mean'] = float(np.nanmean([vv for vv in mean_vals if np.isfinite(vv)])) if any(np.isfinite(mean_vals)) else np.nan
                            except Exception:
                                row['mean_across_vegetation_mean'] = np.nan
                            try:
                                row['mean_across_vegetation_cv'] = float(np.nanmean([vv for vv in cv_vals if np.isfinite(vv)])) if any(np.isfinite(cv_vals)) else np.nan
                            except Exception:
                                row['mean_across_vegetation_cv'] = np.nan
                            rows.append(row)

                        df_layers_comb = pd.DataFrame(rows).set_index('layer_index')
                        layers_csv = os.path.join(output_dir, f"{run_date_str}_ALL_Layered_Mean_Combined.csv")
                        try:
                            written_layers = _safe_write_df_csv(df_layers_comb, layers_csv, index=True)
                            print(f"Saved combined layered mean+cv CSV to {written_layers}")
                        except Exception as e:
                            print(f"Warning: Failed to save combined layered CSV to {layers_csv}: {e}")
                except Exception as e:
                    print(f"Warning: Failed during layered combined assembly: {e}")
            except Exception as e:
                print(f"Warning: Failed to build/save Task 9 combined outputs: {e}")
    # --- End MODIFICATION ---

# --- Script Entry Point ---

if __name__ == "__main__":
    # Protects main execution logic when imported by multiprocessing pool.
    multiprocessing.freeze_support()
    
    # Register email notification hook
    if notify_on_exit:
        try:
            notify_on_exit.register_completion_notify(
                recipient_email=RECIPIENT_EMAIL,
                smtp_config=SMTP_CONFIG,
                program_name="analysis_runner.py"
            )
        except Exception as e:
            print(f"Warning: Failed to register email notification. Error: {e}")
            
    print("\n--- Analysis Started ---")
    start_time = datetime.now()
    
    try:
        run_analysis()
        end_time = datetime.now()
        print(f"\n--- Analysis Finished Successfully ---")
        print(f"Total execution time: {end_time - start_time}")
    except Exception as e:
        end_time = datetime.now()
        print(f"\n--- Analysis FAILED ---")
        print(f"Total execution time before failure: {end_time - start_time}")
        print(f"An unexpected error occurred: {e}")
        raise

