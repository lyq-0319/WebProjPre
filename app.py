import altair as alt
import pandas as pd
import streamlit as st

st.title("Gender and Pay Gaps in Technology")
st.write("Minimal test page: raw pay gap by survey year (IPUMS CPS ASEC 2020-2026).")

gap = pd.read_csv("results/raw_gap_by_year.csv")

st.subheader("Women's pay as a share of men's")
long = gap.melt("YEAR", ["mean_ratio_W/M", "median_ratio_W/M"], "Measure", "Ratio")
chart = (
    alt.Chart(long)
    .mark_line(point=True)
    .encode(
        x=alt.X("YEAR:O", title="Survey year", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Ratio:Q", scale=alt.Scale(domain=[0.65, 0.85]), title="Women / Men"),
        color=alt.Color("Measure:N", title=None),
    )
)
st.altair_chart(chart)

st.subheader("Data table")
st.dataframe(gap, hide_index=True)
