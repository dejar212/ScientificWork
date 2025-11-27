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

# References (UPDATED with user values)
REFS = {
    "Hematite": {
        "peaks": [(24.0, 1000), (33.0, 1600), (36.0, 1600), (41.0, 1100), (49.5, 1100), (54.0, 1300), (62.5, 1000), (64.0, 1100)],
        "color": "red",
        "name": "Hematite (Alpha-Fe2O3)"
    },
    "Cementite": {
        "peaks": [
            (37.74, 45), (39.80, 25), (40.62, 15), (42.88, 65), 
            (43.74, 85), (44.56, 20), (44.94, 100), (45.86, 55), 
            (48.57, 12), (49.11, 15), (50.76, 8), (51.88, 15), 
            (54.41, 12), (58.03, 25), (70.84, 10), (77.88, 12)
        ],
        "color": "green",
        "name": "Cementite (Fe3C)",
        "is_percent": True
    },
    "Hagg": {
        "peaks": [
            (34.25, 10), (39.38, 25), (40.84, 60), (42.32, 35), 
            (43.40, 100), (44.15, 75), (44.72, 45), (45.08, 30), 
            (47.05, 20), (50.42, 18), (51.96, 25), (52.85, 12), 
            (56.20, 10), (58.25, 20), (73.55, 8), (78.42, 10)
        ],
        "color": "orange",
        "name": "Hagg Carbide (Fe5C2)",
        "is_percent": True
    }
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

def generate_mix_plot(x, y, oxide_key, carbide_key, output_path):
    # Normalize Exp Data to 0-100
    y_norm = (y - np.min(y)) / (np.max(y) - np.min(y)) * 100
    
    traces = [{
        "x": x.tolist(),
        "y": y_norm.tolist(),
        "mode": "lines",
        "name": "Dark Layer (Exp)",
        "line": {"color": "#1f77b4", "opacity": 0.6}
    }]
    
    shapes = []
    annotations = []
    
    # Add References
    for key in [oxide_key, carbide_key]:
        ref = REFS[key]
        peaks = ref["peaks"]
        color = ref["color"]
        
        # Normalize ref height
        if ref.get("is_percent"):
            local_max = 100
        else:
            local_max = max(p[1] for p in peaks)
            
        # Scale factor: Make ref peaks clearly visible (e.g., 50% of chart height)
        scale_factor = 50
        
        for pos, inten in peaks:
            height = (inten / local_max) * scale_factor
            
            dash_style = "solid" if key == oxide_key else "dot"
            width = 2 if key == oxide_key else 3
            
            shapes.append({
                'type': 'line',
                'x0': pos, 'x1': pos,
                'y0': 0, 'y1': height,
                'line': {'color': color, 'width': width, 'dash': dash_style}
            })
            
            y_shift = 15 if key == oxide_key else 30
            
            annotations.append({
                'x': pos, 'y': height,
                'xref': 'x', 'yref': 'y',
                'text': f"{pos}°",
                'showarrow': False,
                'yshift': y_shift,
                'font': {'color': color, 'size': 9}
            })
            
    # HTML Generation
    title = f"Dark Layer + {REFS[oxide_key]['name']} + {REFS[carbide_key]['name']}"
    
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
            <p>
                <span style="color:#1f77b4">Blue: Experiment</span> | 
                <span style="color:{REFS[oxide_key]['color']}">Red Solid: {REFS[oxide_key]['name']}</span> | 
                <span style="color:{REFS[carbide_key]['color']}">Green/Orange Dot: {REFS[carbide_key]['name']} (Updated)</span>
            </p>
            <div id="plot"></div>
        </div>
        <script>
            var data = {json.dumps(traces)};
            var layout = {{
                title: '{title}',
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

# Execute
target_path = os.path.join(DATA_DIR, "350_Parafin_darker_layer_200.xrdml")
if os.path.exists(target_path):
    x, y = read_xrdml(target_path)
    y_smooth = savgol_filter(y, 11, 3)
    y_corr = remove_background(y_smooth)
    
    # Plot 1: Hematite + Cementite
    generate_mix_plot(x, y_corr, "Hematite", "Cementite", 
                      os.path.join(RESULTS_DIR, "Mix_Dark_Hematite_Cementite.html"))
                      
    # Plot 2: Hematite + Hagg
    generate_mix_plot(x, y_corr, "Hematite", "Hagg", 
                      os.path.join(RESULTS_DIR, "Mix_Dark_Hematite_Hagg.html"))
else:
    print("File not found")
