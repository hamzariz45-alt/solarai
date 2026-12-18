import math
import os
import re
from pathlib import Path
import streamlit as st
import folium
from streamlit_folium import st_folium
from pypdf import PdfReader
from groq import Groq

REQUIREMENTS_FILE = Path("requirements.txt")


def extract_pdf_text(uploaded_file) -> str:
    """Extract text from all pages of a text-based PDF."""
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def parse_units_with_regex(text: str) -> float | None:
    """Try deterministic regex rules first before calling an LLM."""
    cleaned_text = re.sub(r"(?<=\d),(?=\d)", "", text)
    patterns = [
        r"(?:total\s+)?(?:monthly\s+)?(?:units|consumption|energy)\s*(?:used|billed)?[:\s-]*(\d+(?:\.\d+)?)\s*(?:kwh|units)?",
        r"(\d+(?:\.\d+)?)\s*kwh\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned_text, flags=re.IGNORECASE)
        if match:
            value = float(match.group(1))
            if value > 0:
                return value
    return None


def parse_units_with_groq(text: str) -> float | None:
    """Fallback using Groq when bill formatting defeats regex."""
    api_key = os.getenv("GROQ_API_KEY") or st.session_state.get("groq_api_key", "")
    if not api_key:
        return None

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract only the monthly electricity consumption in kWh from the bill text. "
                    "Reply with a single number only (e.g. 420.5) or NONE if missing."
                ),
            },
            {"role": "user", "content": text[:8000]},
        ],
    )
    raw = (response.choices[0].message.content or "").strip()
    match = re.search(r"\d+(?:\.\d+)?", raw.replace(",", ""))
    if match:
        value = float(match.group(0))
        return value if value > 0 else None
    return None


def extract_monthly_units_from_pdf(uploaded_file, use_groq_fallback: bool = True) -> tuple[float | None, str]:
    text = extract_pdf_text(uploaded_file)
    if not text.strip():
        return None, "no_text"

    regex_units = parse_units_with_regex(text)
    if regex_units is not None:
        return regex_units, "regex"

    if use_groq_fallback:
        groq_units = parse_units_with_groq(text)
        if groq_units is not None:
            return groq_units, "groq"

    return None, "not_found"


def solar_sizing(monthly_units, roof_area):
    sun_hours = 5.5
    loss_factor = 1.2
    panel_watt = 600
    panel_area = 2.7

    daily_energy = monthly_units / 30

    solar_size = (daily_energy / sun_hours) * loss_factor
    solar_size = round(solar_size, 1)

    panels = math.ceil((solar_size * 1000) / panel_watt)
    roof_required = panels * panel_area

    if roof_area >= roof_required:
        status = "Suitable ✅"
    else:
        status = "Not enough roof area ❌"

    if solar_size <= 3:
        inverter = "3 kW"
    elif solar_size <= 5:
        inverter = "5 kW"
    elif solar_size <= 8:
        inverter = "8 kW"
    else:
        inverter = "10 kW"

    return {
        "Solar Size": f"{solar_size} kW",
        "Panels": f"{panels} × {panel_watt}W",
        "Roof Required": f"{round(roof_required, 2)} m²",
        "Roof Status": status,
        "Inverter": inverter,
    }


# App Interface
st.title("☀ AI Solar System Sizing")

with st.sidebar:
    st.subheader("Environment")
    if REQUIREMENTS_FILE.exists():
        st.caption(f"Using `{REQUIREMENTS_FILE}`")
    else:
        st.caption("Expected `requirements.txt` in repo root")

    st.subheader("Optional Groq Fallback")
    groq_key_input = st.text_input("Groq API Key (if not in env)", type="password")
    if groq_key_input:
        st.session_state["groq_api_key"] = groq_key_input
    use_groq = st.checkbox("Use Groq if regex misses kWh", value=True)

uploaded_pdf = st.file_uploader(
    "Upload Electricity Bill (PDF)",
    type=["pdf"],
    help="Works best with text-based PDFs. Groq fallback helps with unusual bill layouts.",
)

if uploaded_pdf is not None and st.session_state.get("last_pdf_name") != uploaded_pdf.name:
    extracted_units, source = extract_monthly_units_from_pdf(uploaded_pdf, use_groq_fallback=use_groq)
    st.session_state["last_pdf_name"] = uploaded_pdf.name
    st.session_state["last_pdf_source"] = source

    if extracted_units is not None:
        st.session_state["monthly_units"] = float(extracted_units)
        st.session_state["pdf_status_msg"] = (
            "success",
            f"Detected {extracted_units} kWh via {source}. Verify before generating.",
        )
    elif source == "no_text":
        st.session_state["pdf_status_msg"] = (
            "warning",
            "This PDF looks like a scanned image with no selectable text. Enter kWh manually.",
        )
    else:
        st.session_state["pdf_status_msg"] = (
            "warning",
            "Could not detect kWh automatically. Enter kWh manually.",
        )

if "pdf_status_msg" in st.session_state:
    level, msg = st.session_state["pdf_status_msg"]
    if level == "success":
        st.success(msg)
    else:
        st.warning(msg)

units = st.number_input(
    "Monthly Electricity Units (kWh)",
    min_value=0.0,
    key="monthly_units",
)

roof = st.number_input(
    "Available Roof Area (m²)",
    min_value=0.0,
)

if st.button("Generate Solar Design"):
    if units <= 0:
        st.error("Please enter or upload a valid monthly electricity usage greater than 0 kWh.")
        st.session_state.pop("solar_result", None)
    else:
        st.session_state["solar_result"] = solar_sizing(units, roof)

if "solar_result" in st.session_state:
    st.subheader("Recommended System")
    for key, value in st.session_state["solar_result"].items():
        st.write(f"**{key}:** {value}")

with st.expander("Optional Site Map (Folium)"):
    lat = st.number_input("Latitude", value=33.6844, format="%.4f")
    lon = st.number_input("Longitude", value=73.0479, format="%.4f")
    m = folium.Map(location=[lat, lon], zoom_start=15)
    folium.Marker([lat, lon], tooltip="Site Location").add_to(m)
    st_folium(m, width=700, height=350)
