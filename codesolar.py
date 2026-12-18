import streamlit as st
import folium
from folium.plugins import Draw
from streamlit_folium import st_folium
from shapely.geometry import shape, box
import pyproj
from shapely.ops import transform
from geopy.geocoders import Nominatim
from groq import Groq
import math

# --- Page Configuration ---
st.set_page_config(page_title="Solar PV Planner & AI Advisor", layout="wide")
st.title("☀️ Solar Panel Installation & Layout Planner")

# --- Panel Database (Standard Commercial Dimensions in Meters) ---
PANEL_CATALOG = {
    "Longi Hi-MO 6 (580W)": {"company": "LONGi", "wattage": 580, "length": 2.278, "width": 1.134},
    "Jinko Tiger Neo (585W)": {"company": "JinkoSolar", "wattage": 585, "length": 2.278, "width": 1.134},
    "Canadian Solar HiKu7 (600W)": {"company": "Canadian Solar", "wattage": 600, "length": 2.172, "width": 1.303},
    "JA Solar DeepBlue 4.0 (550W)": {"company": "JA Solar", "wattage": 550, "length": 2.278, "width": 1.134},
    "Custom Panel": {"company": "Custom", "wattage": 550, "length": 2.27, "width": 1.13}
}

# --- Sidebar: API Key & Location Search ---
with st.sidebar:
    # --- Sidebar: API Key & Location Search ---

    st.header("1. Configuration")
    groq_api_key = st.secrets.get("GROQ_API_KEY", "")
    if groq_api_key:
        st.success("Groq API key loaded securely.")
    else:
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            help="Get your key from console.groq.com"
        )
    st.caption("Model: `openai/gpt-oss-120b`")
    
    st.header("2. Location Search")
    location_query = st.text_input("Enter City, Address, or Coordinates", value="Karachi, Pakistan")
    if st.button("Locate on Map"):
        geolocator = Nominatim(user_agent="solar_planner_app")
        loc = geolocator.geocode(location_query)
        if loc:
            st.session_state["map_center"] = [loc.latitude, loc.longitude]
            st.session_state["zoom"] = 19
        else:
            st.error("Location not found. Try a broader city or exact coordinates.")

    st.header("3. Solar Panel Selection")
    selected_preset = st.selectbox("Select Panel Model", list(PANEL_CATALOG.keys()))
    preset_data = PANEL_CATALOG[selected_preset]

    company_name = st.text_input("Manufacturer / Company", value=preset_data["company"])
    panel_wattage = st.number_input("Panel Wattage (W)", min_value=100, max_value=1000, value=preset_data["wattage"], step=5)
    panel_length = st.number_input("Panel Length (m)", min_value=0.5, max_value=3.0, value=preset_data["length"], step=0.01)
    panel_width = st.number_input("Panel Width (m)", min_value=0.5, max_value=2.0, value=preset_data["width"], step=0.01)
    
    st.subheader("Spacing & Setbacks")
    row_spacing = st.slider("Row Spacing / Shading Gap (m)", 0.1, 2.0, 0.5, 0.1)
    edge_margin = st.slider("Roof Edge Setback (m)", 0.0, 2.0, 0.3, 0.1)
    orientation_mode = st.radio("Panel Mounting", ["Portrait", "Landscape"])

# Initialize Map Coordinates
if "map_center" not in st.session_state:
    st.session_state["map_center"] = [24.8607, 67.0011]
    st.session_state["zoom"] = 18

# --- Helper Functions for Geodesic Projection & Panel Packing ---
def get_utm_proj(lon, lat):
    utm_band = str((math.floor((lon + 180) / 6) % 60) + 1)
    if len(utm_band) == 1:
        utm_band = '0' + utm_band
    epsg_code = '326' + utm_band if lat >= 0 else '327' + utm_band
    return pyproj.CRS(f"EPSG:{epsg_code}")

def generate_panel_layout(geojson_geom, p_len, p_wid, row_gap, margin, mode):
    poly_wgs84 = shape(geojson_geom)
    centroid = poly_wgs84.centroid
    
    wgs84 = pyproj.CRS("EPSG:4326")
    utm = get_utm_proj(centroid.x, centroid.y)
    
    project_to_utm = pyproj.Transformer.from_crs(wgs84, utm, always_xy=True).transform
    project_to_wgs = pyproj.Transformer.from_crs(utm, wgs84, always_xy=True).transform
    
    poly_utm = transform(project_to_utm, poly_wgs84)
    area_sqm = poly_utm.area
    
    # Apply roof edge setback
    usable_poly = poly_utm.buffer(-margin)
    if usable_poly.is_empty:
        return area_sqm, []

    # Determine panel footprint dimensions
    dx = p_wid if mode == "Portrait" else p_len
    dy = p_len if mode == "Portrait" else p_wid
    col_gap = 0.05  # 5cm clamp gap between adjacent panels

    minx, miny, maxx, maxy = usable_poly.bounds
    placed_panels_wgs84 = []

    y = miny
    while y + dy <= maxy:
        x = minx
        while x + dx <= maxx:
            panel_box = box(x, y, x + dx, y + dy)
            if usable_poly.contains(panel_box):
                panel_wgs = transform(project_to_wgs, panel_box)
                placed_panels_wgs84.append(panel_wgs)
            x += dx + col_gap
        y += dy + row_gap

    return area_sqm, placed_panels_wgs84

# --- Main Layout: Interactive Map ---
st.markdown("### Step 1: Select Installation Area on Satellite Map")
st.info("Use the **Polygon (⬠)** or **Rectangle (⬛)** tool on the left side of the map to outline your roof or land area.")

m = folium.Map(
    location=st.session_state["map_center"],
    zoom_start=st.session_state["zoom"],
    max_zoom=21
)

# Add High-Resolution Satellite Tile Layer (Esri World Imagery)
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri World Imagery",
    name="Satellite View",
    max_zoom=21
).add_to(m)

# Add Drawing Tools
draw = Draw(
    export=False,
    draw_options={
        "polyline": False,
        "circle": False,
        "marker": False,
        "circlemarker": False,
        "polygon": True,
        "rectangle": True,
    },
    edit_options={"edit": True, "remove": True}
)
draw.add_to(m)

# Render Map & Capture Drawings
map_output = st_folium(m, width=1200, height=500, key="input_map")

# --- Processing Selection & Generating Output ---
if map_output and map_output.get("all_drawings"):
    last_drawing = map_output["all_drawings"][-1]
    geom = last_drawing["geometry"]
    
    area_sqm, panel_polygons = generate_panel_layout(
        geom, panel_length, panel_width, row_spacing, edge_margin, orientation_mode
    )
    
    num_panels = len(panel_polygons)
    total_kw = (num_panels * panel_wattage) / 1000.0
    coords = shape(geom).centroid
    lat, lon = coords.y, coords.x

    st.divider()
    st.markdown("### Step 2: Layout Simulation & Capacity Results")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Area", f"{area_sqm:.1f} m²")
    col2.metric("Total Panels Placed", f"{num_panels} Panels")
    col3.metric("System Capacity", f"{total_kw:.2f} kW")
    col4.metric("Selected Hardware", f"{company_name} ({panel_wattage}W)")

    # Render Result Map with Placed Panels
    result_map = folium.Map(location=[lat, lon], zoom_start=20, max_zoom=21)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        max_zoom=21
    ).add_to(result_map)

    # Draw Boundary
    folium.GeoJson(
        geom,
        style_function=lambda x: {"color": "#FFD700", "weight": 2, "fillOpacity": 0.1}
    ).add_to(result_map)

    # Draw Individual Solar Panels
    for p_poly in panel_polygons:
        folium.GeoJson(
            p_poly.__geo_interface__,
            style_function=lambda x: {
                "fillColor": "#1E90FF",
                "color": "#FFFFFF",
                "weight": 1,
                "fillOpacity": 0.85
            }
        ).add_to(result_map)

    st_folium(result_map, width=1200, height=450, key="result_map")

    # --- Step 3: Groq AI Engineering Analysis (openai/gpt-oss-120b) ---
    st.divider()
    st.markdown("### Step 3: AI Solar Engineering Analysis (Orientation & Tilt)")

    hemisphere = "Northern" if lat >= 0 else "Southern"
    recommended_azimuth = "True South (180°)" if lat >= 0 else "True North (0°)"
    optimal_tilt = round(abs(lat) * 0.87 + 3.1 if abs(lat) < 25 else abs(lat) * 0.76 + 3.1, 1)

    st.write(f"**Quick Geometric Baseline:** Based on latitude `{lat:.4f}°` ({hemisphere} Hemisphere), face panels **{recommended_azimuth}** at an approximate fixed tilt angle of **{optimal_tilt}°**.")

    if groq_api_key:
        if st.button("Generate Detailed Engineering Report (GPT-OSS-120B)"):
            with st.spinner("Analyzing site coordinates, shading geometry, and panel specs via openai/gpt-oss-120b..."):
                try:
                    client = Groq(api_key=groq_api_key)
                    prompt = f"""
                    Act as a senior solar PV design engineer. Provide a concise, technical installation recommendation for the following site:
                    - Coordinates: Latitude {lat:.5f}, Longitude {lon:.5f}
                    - Total Selected Roof/Ground Area: {area_sqm:.2f} sq meters
                    - Panel Model: {company_name} {panel_wattage}W ({panel_length}m x {panel_width}m)
                    - Mounting Configuration: {orientation_mode}
                    - Simulated Panel Count: {num_panels} panels
                    - Total DC System Size: {total_kw:.2f} kW DC

                    Please provide:
                    1. Exact recommended Azimuth orientation (in degrees) and explanation.
                    2. Optimal fixed angular tilt (in degrees), plus seasonal tilt adjustments (Summer vs Winter) for this specific latitude.
                    3. Minimum inter-row spacing calculation to prevent winter solstice shading.
                    4. Brief inverter sizing recommendation (kW AC) and string configuration tip for {num_panels} panels of {panel_wattage}W.
                    """

                    chat_completion = client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model="openai/gpt-oss-120b",
                        temperature=0.3,
                        max_completion_tokens=2048,
                    )
                    st.markdown(chat_completion.choices[0].message.content)
                except Exception as e:
                    st.error(f"Groq API Error: {e}")
    else:
        st.warning("Enter your Groq API Key in the sidebar to generate the AI tilt, orientation, and inverter sizing report.")