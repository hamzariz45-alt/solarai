import json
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
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

BILL_FIELDS = (
    "latest_bill_amount",
    "monthly_consumption",
    "annual_consumption",
    "average_monthly_consumption",
)


def empty_bill_data() -> dict[str, float | None]:
    return {field: None for field in BILL_FIELDS}


def get_groq_api_key() -> str:
    """Resolve Groq API key from env, Streamlit Secrets, or session."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass

    return str(st.session_state.get("groq_api_key", "")).strip()


def extract_pdf_text(uploaded_file) -> str:
    """Extract text from all pages of a text-based PDF."""
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _to_positive_float(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if num > 0 else None
    text = re.sub(r"[^\d.]", "", str(value).replace(",", ""))
    if not text:
        return None
    try:
        num = float(text)
        return num if num > 0 else None
    except ValueError:
        return None


def _search_float(patterns: list[str], text: str) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            val = _to_positive_float(match.group(1))
            if val is not None:
                return val
    return None


def parse_bill_metrics_with_regex(text: str) -> dict[str, float | None]:
    """Try deterministic regex rules for bill amount and kWh consumption metrics."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    data = empty_bill_data()

    data["latest_bill_amount"] = _search_float(
        [
            r"(?:payable\s+within\s+due\s+date|current\s+bill|total\s+payable|payable\s+amount|bill\s+amount|amount\s+due|invoice\s+total)[:\s=-]*(?:pkr|rs\.?|usd|\$)?\s*(\d+(?:\.\d+)?)",
            r"(?:pkr|rs\.?|usd|\$)\s*(\d+(?:\.\d+)?)\s*(?:payable|due|total)",
        ],
        cleaned,
    )

    data["monthly_consumption"] = _search_float(
        [
            r"(?:total\s+)?(?:units\s+consumed|billed\s+units|monthly\s+units|monthly\s+consumption|consumption|energy\s+used)[:\s=-]*(\d+(?:\.\d+)?)",
            r"(?:total\s+)?(?:monthly\s+)?(?:units|consumption|energy)\s*(?:used|billed)?[:\s-]*(\d+(?:\.\d+)?)\s*(?:kwh|units)?",
            r"(\d+(?:\.\d+)?)\s*(?:kwh|units)\b",
        ],
        cleaned,
    )

    data["annual_consumption"] = _search_float(
        [
            r"(?:annual|yearly|12[- ]month|last\s+12\s+months?)\s*(?:consumption|usage|units|kwh)[:\s=-]*(\d+(?:\.\d+)?)",
        ],
        cleaned,
    )

    data["average_monthly_consumption"] = _search_float(
        [
            r"(?:avg\.?|average)\s*(?:monthly|per\s+month)?\s*(?:consumption|usage|units|kwh)[:\s=-]*(\d+(?:\.\d+)?)",
        ],
        cleaned,
    )

    return data


def parse_bill_metrics_with_groq(
    text: str, model_name: str = DEFAULT_GROQ_MODEL
) -> tuple[dict[str, float | None], str | None]:
    """Fallback using Groq to extract all requested electricity bill metrics as JSON."""
    api_key = get_groq_api_key()
    if not api_key:
        return empty_bill_data(), "missing_key"

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract electricity bill metrics from the text and return ONLY valid JSON "
                        "with these exact keys: "
                        "latest_bill_amount, monthly_consumption, annual_consumption, average_monthly_consumption. "
                        "Use numbers only (no currency symbols or units) or null if not present. "
                        "If peak and off-peak units are separate and no monthly total is given, sum them for monthly_consumption."
                    ),
                },
                {"role": "user", "content": text[:8000]},
            ],
        )
        raw = (response.choices[0].message.content or "").strip()
        fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL)
        match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
        if not match:
            return empty_bill_data(), "not_found"

        payload = json.loads(match.group(0))
        parsed = {
            field: _to_positive_float(payload.get(field)) for field in BILL_FIELDS
        }
        return parsed, None
    except Exception as exc:
        return empty_bill_data(), f"error:{exc}"


def derive_missing_consumption(metrics: dict[str, float | None]) -> dict[str, float | None]:
    """Fill blank annual/average/monthly consumption fields without overwriting explicit values."""
    out = dict(metrics)
    monthly = out.get("monthly_consumption")
    annual = out.get("annual_consumption")
    avg_monthly = out.get("average_monthly_consumption")

    if monthly is None and avg_monthly is not None:
        monthly = round(avg_monthly, 2)
        out["monthly_consumption"] = monthly

    if annual is None and monthly is not None:
        out["annual_consumption"] = round(monthly * 12, 2)
        annual = out["annual_consumption"]

    if avg_monthly is None:
        if annual is not None:
            out["average_monthly_consumption"] = round(annual / 12, 2)
        elif monthly is not None:
            out["average_monthly_consumption"] = round(monthly, 2)

    return out


def extract_bill_metrics_from_pdf(
    uploaded_file,
    use_groq_fallback: bool = True,
    groq_model: str = DEFAULT_GROQ_MODEL,
) -> tuple[dict[str, float | None], dict[str, str], str]:
    text = extract_pdf_text(uploaded_file)
    if not text.strip():
        return empty_bill_data(), {}, "no_text"

    regex_data = parse_bill_metrics_with_regex(text)
    sources: dict[str, str] = {
        k: "regex" for k, v in regex_data.items() if v is not None
    }
    combined = dict(regex_data)

    missing_fields = [k for k in BILL_FIELDS if combined.get(k) is None]
    groq_reason = None

    if missing_fields and use_groq_fallback:
        groq_data, groq_reason = parse_bill_metrics_with_groq(text, model_name=groq_model)
        for field in missing_fields:
            if groq_data.get(field) is not None:
                combined[field] = groq_data[field]
                sources[field] = "groq"

    before_derive = dict(combined)
    combined = derive_missing_consumption(combined)
    for field in BILL_FIELDS:
        if before_derive.get(field) is None and combined.get(field) is not None:
            sources[field] = "derived"

    if combined.get("monthly_consumption") is not None:
        status = "groq" if "groq" in sources.values() else "regex"
        return combined, sources, status

    if groq_reason:
        return combined, sources, groq_reason

    return combined, sources, "not_found"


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


# Initialize session keys safely
for field in BILL_FIELDS:
    st.session_state.setdefault(field, 0.0)

# App Interface
st.title("☀ AI Solar System Sizing")

with st.sidebar:
    st.subheader("Environment")
    if REQUIREMENTS_FILE.exists():
        st.caption(f"Using `{REQUIREMENTS_FILE}`")
    else:
        st.caption("Expected `requirements.txt` in repo root")

    st.subheader("Optional Groq Fallback")
    if get_groq_api_key():
        st.caption("Groq API key detected.")
    groq_key_input = st.text_input("Groq API Key (if not in env/secrets)", type="password")
    if groq_key_input:
        st.session_state["groq_api_key"] = groq_key_input
    groq_model = st.selectbox(
        "Groq Model",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
    )
    use_groq = st.checkbox("Use Groq if regex misses fields", value=True)

uploaded_pdf = st.file_uploader(
    "Upload Electricity Bill (PDF)",
    type=["pdf"],
    help="Extracts latest bill amount, monthly/annual/average consumption, and kWh for sizing.",
)

if uploaded_pdf is not None:
    pdf_key = f"{uploaded_pdf.name}:{uploaded_pdf.size}:{use_groq}:{groq_model}"
    if st.session_state.get("last_pdf_key") != pdf_key:
        extracted_text = extract_pdf_text(uploaded_pdf)
        st.session_state["last_pdf_text"] = extracted_text
        st.session_state["last_pdf_key"] = pdf_key

        metrics, sources, status = extract_bill_metrics_from_pdf(
            uploaded_pdf,
            use_groq_fallback=use_groq,
            groq_model=groq_model,
        )
        st.session_state["bill_sources"] = sources

        for field in BILL_FIELDS:
            if metrics.get(field) is not None:
                st.session_state[field] = float(metrics[field])

        detected_count = sum(1 for f in BILL_FIELDS if metrics.get(f) is not None)
        if status in ("regex", "groq"):
            st.session_state["pdf_status_msg"] = (
                "success",
                f"Detected {detected_count}/{len(BILL_FIELDS)} bill fields (primary: {status}). Verify before generating.",
            )
        elif status == "no_text":
            st.session_state["pdf_status_msg"] = (
                "warning",
                "This PDF has no selectable text (likely a scanned image). Enter values manually.",
            )
        elif status == "missing_key":
            st.session_state["pdf_status_msg"] = (
                "warning",
                "Regex missed monthly kWh and no GROQ_API_KEY was found. Add it in Secrets/sidebar or enter values manually.",
            )
        elif status.startswith("error:"):
            st.session_state["pdf_status_msg"] = (
                "warning",
                f"Groq fallback failed ({status}). Enter values manually.",
            )
        else:
            st.session_state["pdf_status_msg"] = (
                "warning",
                "Could not detect monthly kWh automatically. Enter values manually.",
            )

    with st.expander("Debug Extracted PDF Text"):
        st.text((st.session_state.get("last_pdf_text") or "")[:4000] or "[Empty text]")

if "pdf_status_msg" in st.session_state:
    level, msg = st.session_state["pdf_status_msg"]
    if level == "success":
        st.success(msg)
    else:
        st.warning(msg)

st.subheader("Extracted Bill Metrics")
col1, col2 = st.columns(2)
with col1:
    latest_bill_amount = st.number_input(
        "Latest Bill Amount",
        min_value=0.0,
        key="latest_bill_amount",
    )
    monthly_consumption = st.number_input(
        "Monthly Consumption (kWh)",
        min_value=0.0,
        key="monthly_consumption",
    )
with col2:
    annual_consumption = st.number_input(
        "Annual Consumption (kWh)",
        min_value=0.0,
        key="annual_consumption",
    )
    average_monthly_consumption = st.number_input(
        "Average Monthly Consumption (kWh)",
        min_value=0.0,
        key="average_monthly_consumption",
    )

if st.session_state.get("bill_sources"):
    sources = st.session_state["bill_sources"]
    st.caption(
        "Field sources — "
        + ", ".join(f"{k}: {sources.get(k, 'manual')}" for k in BILL_FIELDS)
    )

roof = st.number_input(
    "Available Roof Area (m²)",
    min_value=0.0,
)

if st.button("Generate Solar Design"):
    sizing_units = monthly_consumption or average_monthly_consumption
    if sizing_units <= 0:
        st.error("Please enter or upload a valid monthly electricity consumption greater than 0 kWh.")
        st.session_state.pop("solar_result", None)
    else:
        st.session_state["solar_result"] = solar_sizing(sizing_units, roof)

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
