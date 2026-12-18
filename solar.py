import streamlit as st
import math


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
        "Roof Required": f"{round(roof_required,2)} m²",
        "Roof Status": status,
        "Inverter": inverter
    }


# App Interface

st.title("☀ AI Solar System Sizing")

units = st.number_input(
    "Monthly Electricity Units (kWh)"
)

roof = st.number_input(
    "Available Roof Area (m²)"
)


if st.button("Generate Solar Design"):

    result = solar_sizing(units, roof)

    st.subheader("Recommended System")

    for key, value in result.items():
        st.write(
            f"**{key}:** {value}"
        )
first i want to run it on google colab