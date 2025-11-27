import os
import glob
import json
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.ndimage import minimum_filter1d

# --- Setup Directories ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(ROOT_DIR, "Data")
RESULTS_DIR = os.path.join(ROOT_DIR, "Results")

DIRS = {
    "XRD": os.path.join(RESULTS_DIR, "XRD_Diffractograms"),
    "Mossbauer": os.path.join(RESULTS_DIR, "Mossbauer_Spectra"),
    "Comparisons": os.path.join(RESULTS_DIR, "Comparisons")
}

for d in DIRS.values():
    if not os.path.exists(d):
        os.makedirs(d)

# --- Data Loading ---

def read_xrdml(filename):
    try:
        tree = ET.parse(filename)
        root = tree.getroot()
        ns = {'xrd': 'http://www.xrdml.com/XRDMeasurement/1.5'}
        intensities_node = root.find('.//xrd:intensities', ns)
        if intensities_node is None: return None, None, None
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
        return x, y, {'filename': os.path.basename(filename)}
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return None, None, None

def read_spc_text(filename):
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
        data_start_idx = next(i for i, l in enumerate(lines) if "Data:" in l) + 1
        vals = []
        for l in lines[data_start_idx:]:
            vals.extend([float(v) for v in l.split()])
        y = np.array(vals)
        x = np.arange(len(y))
        return x, y, {'filename': os.path.basename(filename)}
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return None, None, None

# --- Processing ---

def remove_background(y, window=100):
    bg = minimum_filter1d(y, size=window)
    bg = minimum_filter1d(bg, size=window)
    return y - bg

def generate_html_plot(traces, title, output_path, x_label="X", y_label="Y"):
    """
    Generic HTML generator for single or multiple traces
    """
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>{title}</title>
        <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        <style>
            body {{ font-family: sans-serif; margin: 0; padding: 20px; }}
            .container {{ max-width: 1200px; margin: 0 auto; }}
            #plot {{ width: 100%; height: 800px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h2>{title}</h2>
            <div id="plot"></div>
            <p><i>Use mouse to zoom and pan. Double click to reset.</i></p>
        </div>
        <script>
            var data = {json.dumps(traces)};
            var layout = {{
                title: '{title}',
                xaxis: {{ title: '{x_label}' }},
                yaxis: {{ title: '{y_label}' }},
                showlegend: true,
                hovermode: 'closest'
            }};
            Plotly.newPlot('plot', data, layout, {{responsive: true}});
        </script>
    </body>
    </html>
    """
    with open(output_path, 'w') as f:
        f.write(html_content)
    print(f"Created plot: {output_path}")

def process_all():
    # 1. Process XRD
    xrd_pattern = os.path.join(DATA_DIR, "XRD", "*.xrdml")
    xrd_files = sorted(glob.glob(xrd_pattern))
    print(f"Found {len(xrd_files)} XRD files in {xrd_pattern}")

    # Store processed data for comparison
    processed_data = {} # filename -> (x, y_corr, peaks_data)

    for f in xrd_files:
        x, y, meta = read_xrdml(f)
        if x is None: continue
        
        # Preprocessing
        y_smooth = savgol_filter(y, 11, 3)
        y_corr = remove_background(y_smooth)
        
        # Peak Detection
        max_y = np.max(y_corr)
        peaks_idx, properties = find_peaks(y_corr, height=max_y*0.02, prominence=max_y*0.01, distance=10)
        
        # Calculate FWHM
        widths, width_heights, left_ips, right_ips = peak_widths(y_corr, peaks_idx, rel_height=0.5)
        
        # Convert widths from index to 2Theta units
        # Assuming constant step roughly
        step_size = (x[-1] - x[0]) / (len(x) - 1)
        fwhm_deg = widths * step_size

        peaks_data = []
        for i, idx in enumerate(peaks_idx):
            peak_x = x[idx]
            peak_y = y_corr[idx]
            fwhm = fwhm_deg[i]
            peaks_data.append({
                "x": peak_x, 
                "y": peak_y, 
                "fwhm": fwhm,
                "label": f"{peak_x:.2f}°<br>FWHM: {fwhm:.3f}°"
            })

        processed_data[meta['filename']] = (x, y_corr, peaks_data)
        
        # Single Plot Traces
        traces = []
        traces.append({
            "x": x.tolist(),
            "y": y_corr.tolist(),
            "mode": "lines",
            "name": "Signal",
            "line": {"color": "#1f77b4", "width": 1.5}
        })
        
        if peaks_data:
            px = [p["x"] for p in peaks_data]
            py = [p["y"] for p in peaks_data]
            ptxt = [p["label"] for p in peaks_data]
            
            traces.append({
                "x": px,
                "y": py,
                "mode": "markers+text",
                "name": "Peaks",
                "text": ptxt,
                "textposition": "top center",
                "marker": {"color": "red", "size": 8, "symbol": "x"}
            })

        out_name = meta['filename'].replace('.xrdml', '.html')
        out_path = os.path.join(DIRS["XRD"], out_name)
        generate_html_plot(traces, f"XRD: {meta['filename']}", out_path, "2Theta (deg)", "Intensity")

    # --- Comparisons ---
    
    # Group 1: Layers (Light vs Dark)
    layers_files = [k for k in processed_data.keys() if "layer" in k.lower()]
    if layers_files:
        traces_layers = []
        for fname in layers_files:
            x, y, peaks = processed_data[fname]
            traces_layers.append({
                "x": x.tolist(),
                "y": y.tolist(),
                "mode": "lines",
                "name": fname
            })
        generate_html_plot(traces_layers, "Comparison: Light vs Dark Layers", 
                           os.path.join(DIRS["Comparisons"], "Comparison_Layers.html"), 
                           "2Theta", "Intensity")

    # Group 2: Others (Heat series + Clean)
    heat_files = [k for k in processed_data.keys() if "layer" not in k.lower()]
    if heat_files:
        traces_heat = []
        for fname in heat_files:
            x, y, peaks = processed_data[fname]
            # Offset for better visibility? Or overlay? 
            # User asked for "comparison", overlay is usually better for shift check
            # But intensities vary wildly (1M vs 20k). Normalization might be good visually, 
            # but raw data is safer. Let's use overlay.
            traces_heat.append({
                "x": x.tolist(),
                "y": y.tolist(),
                "mode": "lines",
                "name": fname
            })
        generate_html_plot(traces_heat, "Comparison: Heat Series", 
                           os.path.join(DIRS["Comparisons"], "Comparison_Heat_Series.html"),
                           "2Theta", "Intensity")

    # 2. Process Mossbauer (Just Plot)
    spc_pattern = os.path.join(DATA_DIR, "Mossbauer", "*.spc")
    spc_files = glob.glob(spc_pattern)
    
    for f in spc_files:
        x, y, meta = read_spc_text(f)
        if x is None: continue
        
        traces = [{
            "x": x.tolist(),
            "y": y.tolist(),
            "mode": "lines",
            "name": "Spectrum",
            "line": {"color": "#1f77b4"}
        }]
        
        out_name = meta['filename'].replace('.spc', '.html')
        out_path = os.path.join(DIRS["Mossbauer"], out_name)
        generate_html_plot(traces, f"Mössbauer: {meta['filename']}", out_path, "Channel", "Counts")

if __name__ == "__main__":
    process_all()
