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

# Reference Data (Pos 2Theta, Rel Intensity)
REFERENCES = {
    "Maghemite (Gamma-Fe2O3)": [
        (30.0, 1400), (35.5, 2350), (43.0, 1300), 
        (53.5, 950), (57.0, 1300), (62.5, 1700)
    ],
    "Magnetite (Fe3O4)": [
        (30.0, 1500), (35.5, 2800), (43.0, 1400), 
        (53.5, 1100), (57.0, 1300), (62.5, 1800)
    ],
    "Hematite (Alpha-Fe2O3)": [
        (24.0, 1000), (33.0, 1600), (36.0, 1600), (41.0, 1100), 
        (49.5, 1100), (54.0, 1300), (62.5, 1000), (64.0, 1100)
    ]
}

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

def generate_ref_plot(x, y, ref_name, ref_peaks, output_path):
    # Normalize data
    y_norm = (y - np.min(y)) / (np.max(y) - np.min(y)) * 100 # Scale to 0-100
    
    # Prepare Reference Shapes (Sticks)
    # Normalize ref intensities to match plot scale roughly (e.g., max ref = 50% of plot)
    ref_max_int = max(p[1] for p in ref_peaks)
    
    shapes = []
    annotations = []
    
    for pos, inten in ref_peaks:
        # Scale height: relative to max ref intensity, scaled to graph
        height = (inten / ref_max_int) * 50 
        
        shapes.append({
            'type': 'line',
            'x0': pos, 'x1': pos,
            'y0': 0, 'y1': height,
            'line': {'color': 'red', 'width': 2, 'dash': 'dot'}
        })
        
        annotations.append({
            'x': pos, 'y': height,
            'xref': 'x', 'yref': 'y',
            'text': f"{pos}°",
            'showarrow': False,
            'yshift': 10,
            'font': {'color': 'red', 'size': 10}
        })

    traces = [{
        "x": x.tolist(),
        "y": y_norm.tolist(),
        "mode": "lines",
        "name": "Dark Layer (Exp)",
        "line": {"color": "#1f77b4"}
    }]

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dark Layer vs {ref_name}</title>
        <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        <style>
            body {{ font-family: sans-serif; margin: 0; padding: 20px; }}
            .container {{ max-width: 1200px; margin: 0 auto; }}
            #plot {{ width: 100%; height: 800px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Comparison: Dark Layer vs {ref_name}</h2>
            <p>Blue: Experimental Data. Red Markers: Expected Reference Peaks.</p>
            <div id="plot"></div>
        </div>
        <script>
            var data = {json.dumps(traces)};
            var layout = {{
                title: 'Dark Layer vs {ref_name}',
                xaxis: {{ title: '2Theta (deg)' }}, 
                yaxis: {{ title: 'Normalized Intensity (%)' }},
                shapes: {json.dumps(shapes)},
                annotations: {json.dumps(annotations)},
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
    print(f"Created {output_path}")

# Main Execution
target_file = "350_Parafin_darker_layer_200.xrdml"
target_path = os.path.join(DATA_DIR, target_file)

if os.path.exists(target_path):
    x, y = read_xrdml(target_path)
    # Preprocess
    y_smooth = savgol_filter(y, 11, 3)
    y_corr = remove_background(y_smooth)
    
    for name, peaks in REFERENCES.items():
        safe_name = name.split('(')[0].strip().replace(" ", "_")
        out_file = os.path.join(RESULTS_DIR, f"Dark_Layer_vs_{safe_name}.html")
        generate_ref_plot(x, y_corr, name, peaks, out_file)
else:
    print("Target file not found.")

