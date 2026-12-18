import streamlit as st

from pdf_reader import extract_bill_data
from solar_sizing import solar_sizing


st.title("☀ AI Solar System Advisor")


uploaded_file = st.file_uploader(
    "Upload Electricity Bill PDF",
    type="pdf"
)


roof_area = st.number_input(
    "Enter Roof Area (m²)"
)


if uploaded_file:

    data = extract_bill_data(uploaded_file)


    st.subheader("Extracted Bill Data")

    st.write(data)


    if data["monthly_units"]:

        if st.button("Generate Solar Design"):

            result = solar_sizing(
                data["monthly_units"],
                roof_area
            )


            st.subheader(
                "Solar Recommendation"
            )


            for k,v in result.items():
                st.write(k,":",v)
