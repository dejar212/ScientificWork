import os
import glob
import json
import numpy as np
import xml.etree.ElementTree as ET
from scipy.signal import savgol_filter
from scipy.ndimage import minimum_filter1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "Data", "XRD")
RESULTS_DIR = os.path.join(ROOT_DIR, "Results", "Comparisons")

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

def remove_background(y, window=100):
    bg = minimum_filter1d(y, size=window)
    bg = minimum_filter1d(bg, size=window)
    return y - bg

# Files for comparison
targets = {
    "Light Layer": "350_parafin_light_layer_200.xrdml",
    "Darker Layer": "350_Parafin_darker_layer_200.xrdml",
    "Reference (Heat 400)": "Chernavskiy_Paraffin_heat_80C_5-85_400.xrdml"
}

traces = []

for label, fname in targets.items():
    path = os.path.join(DATA_DIR, fname)
    if os.path.exists(path):
        x, y = read_xrdml(path)
        # Normalize intensities for better shape comparison
        y_smooth = savgol_filter(y, 11, 3)
        y_corr = remove_background(y_smooth)
        
        # Normalization to max=1
        y_norm = y_corr / np.max(y_corr)
        
        traces.append({
            "x": x.tolist(),
            "y": y_norm.tolist(),
            "mode": "lines",
            "name": label
        })

html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Phase Analysis Comparison</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        body {{ font-family: sans-serif; margin: 0; padding: 20px; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        #plot {{ width: 100%; height: 800px; }}
    </style>
</head>
<body>
    <div class="container">
        <h2>Phase Analysis: Light vs Dark vs Reference</h2>
        <p>Normalized intensities to compare peak positions and shapes.</p>
        <div id="plot"></div>
    </div>
    <script>
        var data = {json.dumps(traces)};
        var layout = {{
            title: 'Normalized Phase Comparison (Light, Dark, Ref 400)',
            xaxis: {{ title: '2Theta (deg)', range: [10, 30] }}, 
            yaxis: {{ title: 'Normalized Intensity' }},
            showlegend: true,
            hovermode: 'closest'
        }};
        Plotly.newPlot('plot', data, layout, {{responsive: true}});
    </script>
</body>
</html>
"""

out_path = os.path.join(RESULTS_DIR, "Comparison_Phase_Analysis.html")
with open(out_path, 'w') as f:
    f.write(html_content)
print(f"Created {out_path}")

