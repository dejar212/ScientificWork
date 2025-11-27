import os
import glob
import json
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import minimum_filter1d

# --- Setup Directories ---
OUTPUT_DIR = "Processed_Results"
DIRS = {
    "XRD": os.path.join(OUTPUT_DIR, "XRD_Diffractograms"),
    "Mossbauer": os.path.join(OUTPUT_DIR, "Mossbauer_Spectra")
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
    # Simple rolling minimum background
    bg = minimum_filter1d(y, size=window)
    bg = minimum_filter1d(bg, size=window) # Smooth bg
    return y - bg

def generate_interactive_html(x, y, title, output_path, peaks=None, x_label="X", y_label="Y"):
    """
    Generates a standalone HTML file with Plotly.js for interactive zooming.
    """
    # Convert data to list for JSON
    x_list = x.tolist()
    y_list = y.tolist()
    
    traces = []
    
    # Main Data Trace
    traces.append({
        "x": x_list,
        "y": y_list,
        "mode": "lines",
        "name": "Signal",
        "line": {"color": "#1f77b4", "width": 1.5}
    })
    
    # Peaks Trace
    if peaks:
        px = [p[0] for p in peaks]
        py = [p[1] for p in peaks]
        ptxt = [f"{p[0]:.2f}" for p in peaks]
        
        traces.append({
            "x": px,
            "y": py,
            "mode": "markers+text",
            "name": "Peaks",
            "text": ptxt,
            "textposition": "top center",
            "marker": {"color": "red", "size": 8, "symbol": "x"}
        })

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
    print(f"Created interactive plot: {output_path}")

# --- Main Workflow ---

def process_all():
    # 1. Process XRD
    xrd_files = glob.glob("*.xrdml")
    for f in xrd_files:
        x, y, meta = read_xrdml(f)
        if x is None: continue
        
        # Process
        y_smooth = savgol_filter(y, 11, 3)
        y_corr = remove_background(y_smooth)
        
        # Peak Detection (More sensitive now)
        # Lower prominence to catch smaller peaks
        # height threshold relative to max
        max_y = np.max(y_corr)
        peaks_idx, _ = find_peaks(y_corr, height=max_y*0.02, prominence=max_y*0.01, distance=10)
        
        peaks_data = []
        for idx in peaks_idx:
            peaks_data.append((x[idx], y_corr[idx]))
            
        # Save Interactive HTML
        out_name = meta['filename'].replace('.xrdml', '.html')
        out_path = os.path.join(DIRS["XRD"], out_name)
        
        generate_interactive_html(
            x, y_corr, 
            title=f"XRD Analysis: {meta['filename']}", 
            output_path=out_path,
            peaks=peaks_data,
            x_label="2Theta (deg)",
            y_label="Intensity (Counts)"
        )

    # 2. Process Mossbauer
    spc_files = glob.glob("*.spc")
    for f in spc_files:
        x, y, meta = read_spc_text(f)
        if x is None: continue
        
        # No processing requested, just plotting
        # No peaks requested ("на мессбаверском спектре не должно быть подписание никаких пиков")
        
        out_name = meta['filename'].replace('.spc', '.html')
        out_path = os.path.join(DIRS["Mossbauer"], out_name)
        
        generate_interactive_html(
            x, y, 
            title=f"Mössbauer Spectrum: {meta['filename']}", 
            output_path=out_path,
            peaks=None, # Explicitly None
            x_label="Channel",
            y_label="Counts"
        )

if __name__ == "__main__":
    process_all()
