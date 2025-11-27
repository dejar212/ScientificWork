import os
import json
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(ROOT_DIR, "Results", "Comparisons")

# Carbide References (From previous step)
CARBIDES = {
    "Cementite (Fe3C)": {
        "peaks": [
            (37.74, 45), (39.80, 25), (40.62, 15), (42.88, 65), 
            (43.74, 85), (44.56, 20), (44.94, 100), (45.86, 55), 
            (48.57, 12), (49.11, 15), (50.76, 8), (51.88, 15), 
            (54.41, 12), (58.03, 25), (70.84, 10), (77.88, 12)
        ],
        "color": "green"
    },
    "Hagg Carbide (Fe5C2)": {
        "peaks": [
            (34.25, 10), (39.38, 25), (40.84, 60), (42.32, 35), 
            (43.40, 100), (44.15, 75), (44.72, 45), (45.08, 30), 
            (47.05, 20), (50.42, 18), (51.96, 25), (52.85, 12), 
            (56.20, 10), (58.25, 20), (73.55, 8), (78.42, 10)
        ],
        "color": "orange"
    }
}

def generate_carbide_comparison(output_path):
    traces = []
    shapes = []
    annotations = []
    
    # Dummy trace to set axes
    traces.append({
        "x": [30, 80],
        "y": [0, 100],
        "mode": "markers",
        "marker": {"opacity": 0},
        "showlegend": False
    })
    
    for name, data in CARBIDES.items():
        peaks = data["peaks"]
        color = data["color"]
        
        # Offset Hagg slightly for visibility if peaks overlap perfectly (unlikely here but good practice)
        # Or use different y-anchors?
        # Let's put Cementite "sticks" pointing up from 0 to Int
        # And Hagg "sticks" pointing up from 0 to Int, but maybe dashed or slightly shifted x?
        # Better: Standard stick plot overlay.
        
        for pos, inten in peaks:
            shapes.append({
                'type': 'line',
                'x0': pos, 'x1': pos,
                'y0': 0, 'y1': inten,
                'line': {'color': color, 'width': 4, 'opacity': 0.7}
            })
            
            annotations.append({
                'x': pos, 'y': inten,
                'xref': 'x', 'yref': 'y',
                'text': f"{pos}",
                'showarrow': False,
                'yshift': 10,
                'font': {'color': color, 'size': 10}
            })
            
        # Add legend entry hack (invisible line with correct color)
        traces.append({
            "x": [None], "y": [None],
            "mode": "lines",
            "name": name,
            "line": {"color": color, "width": 4}
        })

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Carbides Comparison</title>
        <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        <style>
            body {{ font-family: sans-serif; margin: 0; padding: 20px; }}
            .container {{ max-width: 1200px; margin: 0 auto; }}
            #plot {{ width: 100%; height: 800px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Reference Comparison: Cementite vs Hägg Carbide</h2>
            <div id="plot"></div>
        </div>
        <script>
            var data = {json.dumps(traces)};
            var layout = {{
                title: 'Reference Patterns',
                xaxis: {{ title: '2Theta (deg)', range: [30, 80] }}, 
                yaxis: {{ title: 'Relative Intensity (%)', range: [0, 110] }},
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

if __name__ == "__main__":
    out_path = os.path.join(RESULTS_DIR, "Carbides_Comparison.html")
    generate_carbide_comparison(out_path)

