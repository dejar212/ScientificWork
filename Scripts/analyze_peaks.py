import os
import glob
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import minimum_filter1d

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

def get_peaks(x, y):
    # Smooth and remove baseline for consistent peak finding
    y_smooth = savgol_filter(y, 11, 3)
    baseline = minimum_filter1d(minimum_filter1d(y_smooth, 100), 100)
    y_corr = y_smooth - baseline
    
    peaks, props = find_peaks(y_corr, height=np.max(y_corr)*0.1, prominence=np.max(y_corr)*0.05)
    
    results = []
    for p, h in zip(peaks, props['peak_heights']):
        results.append((x[p], h))
    
    # Sort by height desc
    return sorted(results, key=lambda k: k[1], reverse=True)

print("--- XRD PEAK ANALYSIS ---")
for f in sorted(glob.glob("*.xrdml")):
    x, y = read_xrdml(f)
    if x is not None:
        peaks = get_peaks(x, y)
        print(f"\nFile: {f}")
        print("Top 5 Peaks (2Theta | Intensity):")
        for p_pos, p_int in peaks[:5]:
            print(f"  {p_pos:.2f}° | {p_int:.1f}")

print("\n--- MOSSBAUER ANALYSIS ---")
# Quick dirty read for spc
try:
    with open("Chern_338.spc") as f:
        lines = f.readlines()
        data_start = next(i for i, l in enumerate(lines) if "Data:" in l) + 1
        vals = []
        for l in lines[data_start:]:
            vals.extend([float(v) for v in l.split()])
        y = np.array(vals)
        x = np.arange(len(y))
        
        # Find dips
        peaks, _ = find_peaks(-y, prominence=np.std(y))
        print(f"File: Chern_338.spc")
        print("Detected Dips (Channel | Counts):")
        for p in peaks:
            print(f"  {x[p]} | {y[p]:.0f}")
except Exception as e:
    print(e)

