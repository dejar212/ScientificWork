import os
import glob
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.ndimage import minimum_filter1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "Data")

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

def get_peaks_data(x, y):
    y_smooth = savgol_filter(y, 11, 3)
    bg = minimum_filter1d(minimum_filter1d(y_smooth, 100), 100)
    y_corr = y_smooth - bg
    max_y = np.max(y_corr)
    peaks_idx, props = find_peaks(y_corr, height=max_y*0.1, prominence=max_y*0.05)
    widths, _, _, _ = peak_widths(y_corr, peaks_idx, rel_height=0.5)
    
    step = (x[-1] - x[0]) / (len(x) - 1)
    fwhm = widths * step
    
    res = []
    for i, idx in enumerate(peaks_idx):
        res.append((x[idx], y_corr[idx], fwhm[i]))
    return sorted(res, key=lambda k: k[1], reverse=True)[:2] # Top 2 peaks

print("--- ANALYSIS DATA ---")
for f in sorted(glob.glob(os.path.join(DATA_DIR, "XRD", "*.xrdml"))):
    x, y = read_xrdml(f)
    if x is not None:
        peaks = get_peaks_data(x, y)
        fname = os.path.basename(f)
        print(f"\nFile: {fname}")
        for p in peaks:
            print(f"  Pos: {p[0]:.2f} | Int: {p[1]:.0f} | FWHM: {p[2]:.3f}")

