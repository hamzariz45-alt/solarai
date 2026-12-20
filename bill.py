import base64
import io
import json
import math
import os
import re
from pathlib import Path
from PIL import Image
import streamlit as st
import folium
from streamlit_folium import st_folium
from pypdf import PdfReader
from groq import Groq

REQUIREMENTS_FILE = Path("requirements.txt")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

SCALAR_BILL_FIELDS = (
    "latest_bill_amount",
    "annual_consumption",
    "average_monthly_consumption",
)

MONTH_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _normalize_month_key(label: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(label or "").strip())
    if not cleaned:
        return ""
    m_yr = re.match(r"^([A-Za-z]{3})[-/\s]*(\d{2,4})$", cleaned)
    if m_yr:
        mon_raw, yr_raw = m_yr.group(1).title(), m_yr.group(2)
        for m in MONTH_NAMES:
            if mon_raw.lower().startswith(m.lower()):
                yr = f"20{yr_raw}" if len(yr_raw) == 2 else yr_raw
                return f"{m}-{yr[-2:]}"
    lower = cleaned.lower()
    for m in MONTH_NAMES:
        if lower.startswith(m.lower()):
            rest = cleaned[len(m) :].strip(" -/")
            year_match = re.search(r"\b(20\d{2})\b", rest)
            return f"{m} {year_match.group(1)}" if year_match else m
    return cleaned.title()


def empty_bill_data() -> dict:
    return {
        "latest_bill_amount": None,
        "monthly_consumption": {},  # month -> kWh
        "annual_consumption": None,
        "average_monthly_consumption": None,
    }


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


def render_pdf_first_page_to_jpeg(uploaded_file, scale: float = 2.0) -> bytes | None:
    """Render page 1 of a PDF to JPEG bytes for vision fallback (if pypdfium2 is installed)."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None

    try:
        uploaded_file.seek(0)
        pdf_bytes = uploaded_file.read()
        doc = pdfium.PdfDocument(pdf_bytes)
        if len(doc) == 0:
            return None
        page = doc[0]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil().convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    except Exception:
        return None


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
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            val = _to_positive_float(match.group(1))
            if val is not None:
                return val
    return None


def parse_latest_bill_amount_with_regex(text: str) -> float | None:
    """Extract current/due-date payable bill amount, prioritizing KE & DISCO labels."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    priority_patterns = [
        r"amount\s+payable\s+within\s+due\s+date[\s:=-]*(?:rs\.?|pkr)?\s*(\d+(?:\.\d+)?)",
        r"current\s+bill\s+amount[\s:=-]*(?:rs\.?|pkr)?\s*(\d+(?:\.\d+)?)",
        r"electricity\s+charges\s+for\s+current\s+month[\s:=-]*(?:rs\.?|pkr)?\s*(\d+(?:\.\d+)?)",
        r"payable\s+within\s+due\s+date[\s:=-]*(?:rs\.?|pkr)?\s*(\d+(?:\.\d+)?)",
        r"(?:total\s+payable|payable\s+amount|net\s+payable|amount\s+due)[\s:=-]*(?:rs\.?|pkr)?\s*(\d+(?:\.\d+)?)",
    ]
    val = _search_float(priority_patterns, cleaned)
    if val is not None:
        return round(val, 2)

    m = re.search(r"\b\d+\s*units?\s*=\s*rs\.?\s*(\d+(?:\.\d+)?)", cleaned, flags=re.I)
    if m:
        parsed = _to_positive_float(m.group(1))
        if parsed is not None:
            return round(parsed, 2)
    return None


def parse_current_month_kwh_with_regex(text: str) -> dict[str, float]:
    """Extract current billing month and kWh units (e.g., KE 'Bill Month: Dec-26' + '135 units')."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    month_match = re.search(
        r"bill\s+month\s*[:=-]?\s*([A-Za-z]{3}[-/\s]*\d{2,4})", cleaned, flags=re.I
    )
    label = _normalize_month_key(month_match.group(1)) if month_match else "Current Month"

    for pat in (
        r"current\s+month[^\n\r]*?(\d+(?:\.\d+)?)\s*units?",
        r"units\s*\(kwh\)\s*[\r\n]+\s*(\d+(?:\.\d+)?)",
        r"(?:units\s+consumed|billed\s+units|monthly\s+units)[\s:=-]*(\d+(?:\.\d+)?)",
    ):
        m = re.search(pat, cleaned, flags=re.I)
        if m:
            val = _to_positive_float(m.group(1))
            if val is not None and val <= 50000:
                return {label: round(val, 2)}
    return {}


def _normalize_monthly_dict(raw_monthly) -> dict[str, float]:
    """Normalize dict or list input into {month_label: kwh}."""
    result: dict[str, float] = {}
    if isinstance(raw_monthly, dict):
        for month_key, val in raw_monthly.items():
            norm_key = _normalize_month_key(month_key)
            num = _to_positive_float(val)
            if norm_key and num is not None:
                result[norm_key] = round(num, 2)
    elif isinstance(raw_monthly, list):
        for item in raw_monthly:
            if not isinstance(item, dict):
                continue
            norm_key = _normalize_month_key(
                item.get("month") or item.get("Month") or item.get("period") or ""
            )
            num = _to_positive_float(
                item.get("kwh")
                if "kwh" in item
                else item.get("kWh")
                if "kWh" in item
                else item.get("units")
                if "units" in item
                else item.get("consumption")
            )
            if norm_key and num is not None:
                result[norm_key] = round(num, 2)
    return result


def _parse_json_bill_payload(raw_text: str) -> tuple[dict, str | None]:
    fenced = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE | re.DOTALL
    )
    match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if not match:
        return empty_bill_data(), "not_found"

    payload = json.loads(match.group(0))
    parsed = {
        field: _to_positive_float(payload.get(field))
        for field in SCALAR_BILL_FIELDS
    }
    parsed["monthly_consumption"] = _normalize_monthly_dict(
        payload.get("monthly_consumption")
    )
    return parsed, None


def _bill_extraction_prompt() -> str:
    return (
        "Extract electricity bill metrics and return ONLY valid JSON with these exact keys: "
        "latest_bill_amount, monthly_consumption, annual_consumption, average_monthly_consumption. "
        "latest_bill_amount must be the Amount Payable within Due Date / Current Bill total "
        "(NOT late-payment surcharge totals, NOT security deposit, NOT fixed charges, NOT past payment history); "
        "return a number without currency symbols or null. "
        "annual_consumption and average_monthly_consumption must be explicitly printed numbers or null "
        "(do NOT guess or multiply a single month by 12). "
        "monthly_consumption MUST be an object mapping month labels to kWh units consumed "
        "(NOT PKR billed amounts), e.g. {\"Dec-26\": 135.0}. If a 12/13-month usage chart is visible, "
        "read each bar's kWh value into monthly_consumption."
    )


def parse_bill_metrics_with_regex(text: str) -> dict:
    """Deterministic regex extraction for KE/DISCO bills."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    data = empty_bill_data()

    data["latest_bill_amount"] = parse_latest_bill_amount_with_regex(text)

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

    data["monthly_consumption"] = parse_current_month_kwh_with_regex(text)
    return data


def parse_bill_metrics_with_groq(
    text: str, model_name: str = DEFAULT_GROQ_MODEL
) -> tuple[dict, str | None]:
    """Fallback using Groq text model to extract scalar fields and month-wise monthly_consumption."""
    api_key = get_groq_api_key()
    if not api_key:
        return empty_bill_data(), "missing_key"

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            temperature=0,
            messages=[
                {"role": "system", "content": _bill_extraction_prompt()},
                {"role": "user", "content": text[:12000]},
            ],
        )
        return _parse_json_bill_payload(response.choices[0].message.content or "")
    except Exception as exc:
        return empty_bill_data(), f"error:{exc}"


def parse_bill_metrics_from_image_bytes_with_groq(
    jpeg_bytes: bytes, vision_model: str = DEFAULT_GROQ_VISION_MODEL
) -> tuple[dict, str | None]:
    """Extract bill metrics from JPEG bytes using Groq Vision."""
    api_key = get_groq_api_key()
    if not api_key:
        return empty_bill_data(), "missing_key"

    try:
        b64_image = base64.b64encode(jpeg_bytes).decode("utf-8")
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=vision_model,
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _bill_extraction_prompt()},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                        },
                    ],
                }
            ],
        )
        return _parse_json_bill_payload(response.choices[0].message.content or "")
    except Exception as exc:
        return empty_bill_data(), f"error:{exc}"


def parse_bill_metrics_from_image_with_groq(
    uploaded_file, vision_model: str = DEFAULT_GROQ_VISION_MODEL
) -> tuple[dict, dict[str, str], str]:
    """Extract bill metrics directly from a JPG/JPEG/PNG bill image using Groq Vision."""
    api_key = get_groq_api_key()
    if not api_key:
        return empty_bill_data(), {}, "missing_key"

    try:
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        parsed, reason = parse_bill_metrics_from_image_bytes_with_groq(
            buffer.getvalue(), vision_model=vision_model
        )
        if reason:
            return parsed, {}, reason

        sources: dict[str, str] = {
            k: "groq_vision" for k in SCALAR_BILL_FIELDS if parsed.get(k) is not None
        }
        if parsed["monthly_consumption"]:
            sources["monthly_consumption"] = "groq_vision"

        combined = reconcile_bill_metrics(parsed)
        has_data = bool(combined.get("monthly_consumption")) or any(
            combined.get(k) is not None for k in SCALAR_BILL_FIELDS
        )
        return combined, sources, ("groq_vision" if has_data else "not_found")
    except Exception as exc:
        return empty_bill_data(), {}, f"error:{exc}"


def reconcile_bill_metrics(metrics: dict) -> dict:
    """Fill missing annual/average fields only when >= 2/12 months exist (no 1-month * 12 inflation)."""
    out = {field: metrics.get(field) for field in SCALAR_BILL_FIELDS}
    monthly = dict(metrics.get("monthly_consumption") or {})
    vals = [v for v in monthly.values() if _to_positive_float(v) is not None]

    if out["annual_consumption"] is None and len(vals) >= 12:
        out["annual_consumption"] = round(sum(vals), 2)

    if out["average_monthly_consumption"] is None and len(vals) >= 2:
        out["average_monthly_consumption"] = round(sum(vals) / len(vals), 2)

    out["monthly_consumption"] = monthly
    return out


def extract_bill_metrics_from_pdf(
    uploaded_file,
    use_groq_fallback: bool = True,
    groq_model: str = DEFAULT_GROQ_MODEL,
    vision_model: str = DEFAULT_GROQ_VISION_MODEL,
) -> tuple[dict, dict[str, str], str]:
    text = extract_pdf_text(uploaded_file)
    regex_data = parse_bill_metrics_with_regex(text) if text.strip() else empty_bill_data()
    sources: dict[str, str] = {
        k: "regex" for k in SCALAR_BILL_FIELDS if regex_data.get(k) is not None
    }
    if regex_data["monthly_consumption"]:
        sources["monthly_consumption"] = "regex"

    combined = dict(regex_data)
    missing_scalars = [k for k in SCALAR_BILL_FIELDS if combined.get(k) is None]
    missing_monthly = not combined.get("monthly_consumption")
    groq_reason = None

    if text.strip() and (missing_scalars or missing_monthly) and use_groq_fallback:
        groq_data, groq_reason = parse_bill_metrics_with_groq(text, model_name=groq_model)
        for field in missing_scalars:
            if groq_data.get(field) is not None:
                combined[field] = groq_data[field]
                sources[field] = "groq"
        if len(groq_data.get("monthly_consumption") or {}) > len(
            combined.get("monthly_consumption") or {}
        ):
            combined["monthly_consumption"] = groq_data["monthly_consumption"]
            sources["monthly_consumption"] = "groq"

    # Vision fallback on page 1 when PDF has no text or < 12 months (e.g., KE usage chart)
    if use_groq_fallback and (
        not text.strip()
        or combined.get("latest_bill_amount") is None
        or len(combined.get("monthly_consumption") or {}) < 12
    ):
        page_jpeg = render_pdf_first_page_to_jpeg(uploaded_file)
        if page_jpeg:
            vis_data, vis_reason = parse_bill_metrics_from_image_bytes_with_groq(
                page_jpeg, vision_model=vision_model
            )
            if not vis_reason:
                for field in SCALAR_BILL_FIELDS:
                    if combined.get(field) is None and vis_data.get(field) is not None:
                        combined[field] = vis_data[field]
                        sources[field] = "groq_vision"
                if len(vis_data.get("monthly_consumption") or {}) > len(
                    combined.get("monthly_consumption") or {}
                ):
                    combined["monthly_consumption"] = vis_data["monthly_consumption"]
                    sources["monthly_consumption"] = "groq_vision"
            elif not text.strip() and groq_reason is None:
                groq_reason = vis_reason

    before_scalars = {k: combined.get(k) for k in SCALAR_BILL_FIELDS}
    combined = reconcile_bill_metrics(combined)
    for field in SCALAR_BILL_FIELDS:
        if before_scalars.get(field) is None and combined.get(field) is not None:
            sources[field] = "derived"

    has_data = bool(combined.get("monthly_consumption")) or any(
        combined.get(k) is not None for k in SCALAR_BILL_FIELDS
    )
    if has_data:
        if "groq_vision" in sources.values():
            status = "groq_vision"
        elif "groq" in sources.values():
            status = "groq"
        else:
            status = "regex"
        return combined, sources, status

    if not text.strip() and groq_reason:
        return combined, sources, groq_reason
    if not text.strip():
        return combined, sources, "no_text"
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


# Initialize session state safely
for field in SCALAR_BILL_FIELDS:
    st.session_state.setdefault(field, 0.0)
st.session_state.setdefault(
    "monthly_consumption_map",
    [{"Month": m, "kWh": 0.0} for m in MONTH_NAMES],
)

# App Interface
st.title("☀ AI Solar System Sizing")

with st.sidebar:
    st.subheader("Environment")
    if REQUIREMENTS_FILE.exists():
        st.caption(f"Using `{REQUIREMENTS_FILE}`")
    else:
        st.caption("Expected `requirements.txt` in repo root")

    st.subheader("Optional Groq Fallback / Vision")
    if get_groq_api_key():
        st.caption("Groq API key detected.")
    groq_key_input = st.text_input(
        "Groq API Key (if not in env/secrets)", type="password"
    )
    if groq_key_input:
        st.session_state["groq_api_key"] = groq_key_input
    groq_model = st.selectbox(
        "Groq Text Model (for PDF)",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
    )
    vision_model = st.selectbox(
        "Groq Vision Model (for JPG/PNG/Charts)",
        options=["meta-llama/llama-4-scout-17b-16e-instruct"],
        index=0,
    )
    use_groq = st.checkbox("Use Groq if regex misses fields", value=True)

uploaded_file = st.file_uploader(
    "Upload Electricity Bill (PDF, JPG, JPEG, or PNG)",
    type=["pdf", "jpg", "jpeg", "png"],
    help="Extracts latest_bill_amount, annual_consumption, average_monthly_consumption, and month-wise monthly_consumption.",
)

if uploaded_file is not None:
    ext = Path(uploaded_file.name).suffix.lower()
    is_image = ext in {".jpg", ".jpeg", ".png"}
    file_key = f"{uploaded_file.name}:{uploaded_file.size}:{use_groq}:{groq_model}:{vision_model}"

    if st.session_state.get("last_pdf_key") != file_key:
        st.session_state["last_pdf_key"] = file_key

        if is_image:
            st.session_state["last_pdf_text"] = ""
            metrics, sources, status = parse_bill_metrics_from_image_with_groq(
                uploaded_file, vision_model=vision_model
            )
        else:
            extracted_text = extract_pdf_text(uploaded_file)
            st.session_state["last_pdf_text"] = extracted_text
            metrics, sources, status = extract_bill_metrics_from_pdf(
                uploaded_file,
                use_groq_fallback=use_groq,
                groq_model=groq_model,
                vision_model=vision_model,
            )

        st.session_state["bill_sources"] = sources

        for field in SCALAR_BILL_FIELDS:
            if metrics.get(field) is not None:
                st.session_state[field] = float(metrics[field])

        monthly_dict = metrics.get("monthly_consumption") or {}
        if monthly_dict:
            st.session_state["monthly_consumption_map"] = [
                {"Month": m, "kWh": float(kwh)} for m, kwh in monthly_dict.items()
            ]

        if status in ("regex", "groq", "groq_vision"):
            st.session_state["pdf_status_msg"] = (
                "success",
                f"Extracted {len(monthly_dict)} month(s) in monthly_consumption (source: {status}).",
            )
        elif status == "no_text":
            st.session_state["pdf_status_msg"] = (
                "warning",
                "This PDF has no selectable text (likely a scanned image). Upload a JPG/PNG or enter values manually.",
            )
        elif status == "missing_key":
            st.session_state["pdf_status_msg"] = (
                "warning",
                "No GROQ_API_KEY was found. Add it in Secrets/sidebar to read images or fallback on PDFs.",
            )
        elif status.startswith("error:"):
            st.session_state["pdf_status_msg"] = (
                "warning",
                f"Extraction failed ({status}). Enter values manually.",
            )
        else:
            st.session_state["pdf_status_msg"] = (
                "warning",
                "Could not detect bill metrics automatically. Enter values manually.",
            )

    if is_image:
        with st.expander("Preview Uploaded Bill Image"):
            uploaded_file.seek(0)
            st.image(uploaded_file, use_container_width=True)
    else:
        with st.expander("Debug Extracted PDF Text"):
            st.text((st.session_state.get("last_pdf_text") or "")[:4000] or "[Empty text]")

if "pdf_status_msg" in st.session_state:
    level, msg = st.session_state["pdf_status_msg"]
    if level == "success":
        st.success(msg)
    else:
        st.warning(msg)

st.subheader("Bill Summary Parameters")
c1, c2, c3 = st.columns(3)
with c1:
    latest_bill_amount = st.number_input(
        "latest_bill_amount",
        min_value=0.0,
        key="latest_bill_amount",
    )
with c2:
    annual_consumption = st.number_input(
        "annual_consumption (kWh)",
        min_value=0.0,
        key="annual_consumption",
    )
with c3:
    average_monthly_consumption = st.number_input(
        "average_monthly_consumption (kWh)",
        min_value=0.0,
        key="average_monthly_consumption",
    )

st.subheader("monthly_consumption (By Month)")
edited_months = st.data_editor(
    st.session_state["monthly_consumption_map"],
    num_rows="dynamic",
    use_container_width=True,
    key="monthly_consumption_editor",
)
st.session_state["monthly_consumption_map"] = edited_months

monthly_consumption_dict: dict[str, float] = {}
for row in edited_months:
    if not isinstance(row, dict):
        continue
    m_key = _normalize_month_key(row.get("Month", ""))
    val = _to_positive_float(row.get("kWh"))
    if m_key and val is not None:
        monthly_consumption_dict[m_key] = val

roof = st.number_input(
    "Available Roof Area (m²)",
    min_value=0.0,
)

if st.button("Generate Solar Design"):
    latest_month_kwh = (
        list(monthly_consumption_dict.values())[-1]
        if monthly_consumption_dict
        else 0.0
    )
    sizing_units = latest_month_kwh or average_monthly_consumption
    if sizing_units <= 0:
        st.error("Please enter or upload month-wise kWh or average_monthly_consumption greater than 0.")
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
