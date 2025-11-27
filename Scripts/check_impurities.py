import os
import glob
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import minimum_filter1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "Data", "XRD")

# References
REFERENCES = {
    "Maghemite/Magnetite (Gamma-Fe2O3/Fe3O4)": [30.0, 35.5, 43.0, 53.5, 57.0, 62.5],
    "Hematite (Alpha-Fe2O3)": [24.0, 33.0, 36.0, 41.0, 49.5, 54.0, 62.5, 64.0]
}

TOLERANCE = 0.5 # degrees

def read_xrdml(filename):
    try:
        tree = ET.parse(filename)
        root = tree.getroot()
        ns = {'xrd': 'http://www.xrdml.com/XRDMeasurement/1.5'}
        intensities_node = root.find('.//xrd:intensities', ns)
        if intensities_node is None: return None, None
        y = np.array([float(val) for val in intensities_node.text.split()])
        data_points = root.find('.//xrd:dataPoints', ns)
        x = None
        if data_points is not None:
            for pos in data_points.findall('xrd:positions', ns):
                if pos.get('axis') == '2Theta':
                    start_node = pos.find('xrd:startPosition', ns)
                    end_node = pos.find('xrd:endPosition', ns)
                    if start_node is not None and end_node is not None:
                        x = np.linspace(float(start_node.text), float(end_node.text), len(y))
                    elif pos.text:
                        x = np.array([float(val) for val in pos.text.split()])
                    break
        if x is None: x = np.arange(len(y))
        return x, y
    except: return None, None

def check_impurities(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print(f"File not found: {filename}")
        return

    x, y = read_xrdml(path)
    
    # Remove background to see small peaks
    y_smooth = savgol_filter(y, 11, 3)
    bg = minimum_filter1d(y_smooth, 100)
    y_corr = y_smooth - bg
    
    # Find all peaks (even small ones)
    # Using very low threshold to catch impurities
    peaks_idx, props = find_peaks(y_corr, height=np.max(y_corr)*0.005, prominence=np.max(y_corr)*0.002)
    found_peaks_pos = x[peaks_idx]
    found_peaks_int = y_corr[peaks_idx]
    
    print(f"\n--- Impurity Analysis for {filename} ---")
    
    for ref_name, ref_peaks in REFERENCES.items():
        print(f"\nChecking for {ref_name}...")
        matches = []
        missing = []
        
        for ref_p in ref_peaks:
            # Find closest peak
            diffs = np.abs(found_peaks_pos - ref_p)
            idx = np.argmin(diffs)
            min_diff = diffs[idx]
            
            if min_diff <= TOLERANCE:
                matches.append((ref_p, found_peaks_pos[idx], found_peaks_int[idx]))
            else:
                missing.append(ref_p)
        
        if len(matches) > 0:
            print(f"  POSSIBLE MATCHES ({len(matches)}/{len(ref_peaks)}):")
            for m in matches:
                print(f"    Ref: {m[0]}° -> Found: {m[1]:.2f}° (Int: {m[2]:.1f})")
        else:
            print("  No matches found.")
            
        if len(missing) > 0:
            print(f"  MISSING MAJOR PEAKS: {missing}")

# Analyze Dark Layer
check_impurities("350_Parafin_darker_layer_200.xrdml")

