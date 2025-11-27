import os
import glob
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import minimum_filter1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "Data", "XRD")

# Wavelength for Cu K-alpha
LAMBDA = 1.5406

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

def analyze_phase(x, y, filename):
    # Preprocessing
    y_smooth = savgol_filter(y, 11, 3)
    bg = minimum_filter1d(y_smooth, 100)
    y_corr = y_smooth - bg
    
    # Find peaks
    peaks, props = find_peaks(y_corr, height=np.max(y_corr)*0.1, prominence=np.max(y_corr)*0.05)
    
    # Sort by intensity
    sorted_indices = np.argsort(props['peak_heights'])[::-1]
    top_peaks = sorted_indices[:2] # We expect 2 main peaks for Orthorhombic
    top_peaks = sorted(top_peaks, key=lambda i: x[peaks[i]]) # Sort by position (110 then 200)
    
    print(f"\n--- Analysis for {filename} ---")
    
    results = {}
    
    if len(top_peaks) >= 2:
        p1_idx = peaks[top_peaks[0]]
        p2_idx = peaks[top_peaks[1]]
        
        theta1 = x[p1_idx]
        theta2 = x[p2_idx]
        
        # Bragg's Law: d = lambda / (2 * sin(theta/2))
        # Note: x is 2theta
        d1 = LAMBDA / (2 * np.sin(np.radians(theta1/2)))
        d2 = LAMBDA / (2 * np.sin(np.radians(theta2/2)))
        
        print(f"Peak 1 (110): 2Theta={theta1:.3f}°, d={d1:.4f} Å")
        print(f"Peak 2 (200): 2Theta={theta2:.3f}°, d={d2:.4f} Å")
        
        # Calculate Lattice Parameters for Orthorhombic
        # (200) -> d2 = a / 2  => a = 2 * d2
        a = 2 * d2
        
        # (110) -> 1/d1^2 = 1/a^2 + 1/b^2
        # 1/b^2 = 1/d1^2 - 1/a^2
        inv_b2 = (1/d1**2) - (1/a**2)
        if inv_b2 > 0:
            b = np.sqrt(1/inv_b2)
            print(f"Lattice Parameters: a={a:.4f} Å, b={b:.4f} Å")
        else:
            print("Could not calculate 'b' parameter (geometry mismatch).")
            
        return theta1, theta2, a, b
    else:
        print("Could not find 2 distinct main peaks.")
        return None

# Files of interest
targets = [
    "350_parafin_light_layer_200.xrdml",
    "350_Parafin_darker_layer_200.xrdml",
    "Chernavskiy_Paraffin_heat_80C_5-85_400.xrdml"
]

for t in targets:
    path = os.path.join(DATA_DIR, t)
    if os.path.exists(path):
        x, y = read_xrdml(path)
        analyze_phase(x, y, t)

