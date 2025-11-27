import os
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import minimum_filter1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "Data", "XRD")

# Carbide References
REFERENCES = {
    "Cementite (Fe3C)": [44.9, 43.8, 42.9, 45.9, 37.7, 39.8, 58.3, 40.7, 49.2, 48.6],
    "Hagg Carbide (Fe5C2)": [43.4, 44.1, 40.8, 39.7, 42.9, 44.7, 47.1, 50.4, 37.2, 52.8]
}

TOLERANCE = 0.3

def read_xrdml(filename):
    try:
        tree = ET.parse(filename)
        root = tree.getroot()
        ns = {'xrd': 'http://www.xrdml.com/XRDMeasurement/1.5'}
        intensities_node = root.find('.//xrd:intensities', ns)
        y = np.array([float(val) for val in intensities_node.text.split()])
        data_points = root.find('.//xrd:dataPoints', ns)
        x = None
        for pos in data_points.findall('xrd:positions', ns):
            if pos.get('axis') == '2Theta':
                start = float(pos.find('xrd:startPosition', ns).text)
                end = float(pos.find('xrd:endPosition', ns).text)
                x = np.linspace(start, end, len(y))
                break
        if x is None: x = np.arange(len(y))
        return x, y
    except: return None, None

def check_carbides(filename):
    path = os.path.join(DATA_DIR, filename)
    x, y = read_xrdml(path)
    if x is None: return

    y_smooth = savgol_filter(y, 11, 3)
    bg = minimum_filter1d(y_smooth, 100)
    y_corr = y_smooth - bg
    
    # Sensitive peak detection
    peaks_idx, _ = find_peaks(y_corr, height=np.max(y_corr)*0.005, prominence=np.max(y_corr)*0.002)
    found_peaks = x[peaks_idx]
    
    print(f"\n--- Analysis: {filename} ---")
    for name, ref_peaks in REFERENCES.items():
        matches = []
        for ref in ref_peaks:
            diffs = np.abs(found_peaks - ref)
            if np.min(diffs) <= TOLERANCE:
                matches.append(ref)
        
        print(f"{name}: {len(matches)} matches out of {len(ref_peaks)} references.")
        if matches:
            print(f"  Matched: {matches}")
        else:
            print("  No matches.")

check_carbides("350_Parafin_darker_layer_200.xrdml")

