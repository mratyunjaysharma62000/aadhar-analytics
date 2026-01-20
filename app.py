import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import numpy as np

# Page Config

st.set_page_config(
    page_title="Aadhaar Enrollment Analytics Dashboard",
    layout="wide"
)

st.title("Aadhaar Enrollment Analytics – Interactive Dashboard")

st.markdown("""
### Project Overview

**Aadhaar Enrollment Analytics** is an interactive data analytics dashboard designed to explore, analyze,  
and visualize **UIDAI enrollment data** across:

- **Geography** (State-level)
- **Time** (Month-wise)
- **Age Groups** (0–5, 5–17, 18+)
- **Enrollment Distribution & Hotspots**
""")

# Load Data

@st.cache_data
def load_data():
    return pd.read_parquet("cleaned_dataset.parquet")

df_full = load_data()

# Sidebar Filters

st.sidebar.header("Filters")

months = sorted(df_full['month'].unique())
selected_months = st.sidebar.multiselect(
    "Select Months",
    months,
    default=months
)

df = df_full[df_full['month'].isin(selected_months)]

if df.empty:
    st.warning("No data available for selected filters.")
    st.stop()

st.sidebar.markdown(f"### Filtered records: {df.shape[0]}")


# Tabs

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Univariate", "Bivariate", "Multivariate", "Geospatial", "Help"]
)

# UNIVARIATE ANALYSIS

with tab1:
    st.header("Univariate Analysis")

    col1, col2, col3 = st.columns(3)

    # Top 10 States 
    with col1:
        top_states = df['state'].value_counts().head(10).reset_index()
        top_states.columns = ['State', 'Count']

        fig, ax = plt.subplots()
        sns.barplot(x='State', y='Count', data=top_states, ax=ax)
        ax.set_title("Top 10 States by Enrollment Records")
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    # Month-wise Distribution
    with col2:
        month_counts = df.groupby('month')['age_18_greater'].sum()

        fig, ax = plt.subplots()
        ax.bar(month_counts.index, month_counts.values)
        ax.set_title("Month-wise Distribution of Adult Enrollments")
        ax.set_xlabel("Month")
        ax.set_ylabel("Total Enrollments (18+)")
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    # Pie Chart: Top 10 Districts
    with col3:
        top_districts = (
            df.groupby('district')['age_18_greater']
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        fig, ax = plt.subplots()
        ax.pie(
            top_districts.values,
            labels=top_districts.index,
            autopct='%1.1f%%',
            startangle=140
        )
        ax.set_title("Top 10 Districts (Adult Enrollments)")
        st.pyplot(fig)

# BIVARIATE ANALYSIS

with tab2:
    st.header("Bivariate Analysis")

    col1, col2, col3 = st.columns(3)
    top_states = df['state'].value_counts().head(5).index
    state_df = df[df['state'].isin(top_states)]

    with col1:
        fig, ax = plt.subplots()
        sns.boxplot(x='state', y='age_0_5', data=state_df, ax=ax)
        ax.set_title("State-wise 0–5 Age Enrollments")
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        sns.boxplot(x='state', y='age_5_17', data=state_df, ax=ax)
        ax.set_title("State-wise 5–17 Age Enrollments")
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    with col3:
        fig, ax = plt.subplots()
        sns.boxplot(x='state', y='age_18_greater', data=state_df, ax=ax)
        ax.set_title("State-wise 18+ Age Enrollments")
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

# MULTIVARIATE ANALYSIS

with tab3:
    st.header("Multivariate Analysis")

    pivot_df = df.groupby('state')[
        ['age_0_5', 'age_5_17', 'age_18_greater']
    ].sum()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot_df, cmap='YlGnBu', ax=ax)
    ax.set_title("State-wise Age Group Enrollment Heatmap")
    st.pyplot(fig)

    st.subheader("District-wise Enrollment Heatmap")

    district_pivot = df.groupby('district')[
        ['age_0_5', 'age_5_17', 'age_18_greater']
    ].sum()

    fig2, ax2 = plt.subplots(figsize=(12, 8))
    sns.heatmap(district_pivot, cmap='YlOrRd', ax=ax2)
    ax2.set_title("District-wise Age Group Enrollment Heatmap")
    st.pyplot(fig2)


# GEOSPATIAL ANALYSIS

with tab4:
    STATE_CENTROIDS = {
        "Andhra Pradesh": (15.91, 79.74),
        "Arunachal Pradesh": (28.22, 94.73),
        "Assam": (26.20, 92.94),
        "Bihar": (25.09, 85.31),
        "Chhattisgarh": (21.28, 81.87),
        "Goa": (15.49, 73.83),
        "Gujarat": (22.26, 71.19),
        "Haryana": (29.06, 76.08),
        "Himachal Pradesh": (31.10, 77.17),
        "Jharkhand": (23.61, 85.28),
        "Karnataka": (15.32, 75.71),
        "Kerala": (10.85, 76.27),
        "Madhya Pradesh": (23.47, 77.94),
        "Maharashtra": (19.75, 75.71),
        "Manipur": (24.66, 93.91),
        "Meghalaya": (25.47, 91.37),
        "Mizoram": (23.16, 92.94),
        "Nagaland": (26.15, 94.56),
        "Odisha": (20.95, 85.10),
        "Punjab": (31.15, 75.34),
        "Rajasthan": (27.02, 74.22),
        "Sikkim": (27.53, 88.51),
        "Tamil Nadu": (11.12, 78.65),
        "Telangana": (18.11, 79.01),
        "Tripura": (23.94, 91.99),
        "Uttar Pradesh": (26.85, 80.91),
        "Uttarakhand": (30.07, 79.02),
        "West Bengal": (22.98, 87.85),
        "Andaman and Nicobar Islands": (11.67, 92.74),
        "Chandigarh": (30.73, 76.78),
        "Dadra and Nagar Haveli and Daman and Diu": (20.42, 72.83),
        "Delhi": (28.61, 77.21),
        "Jammu and Kashmir": (33.78, 76.58),
        "Ladakh": (34.15, 77.58),
        "Lakshadweep": (10.57, 72.64),
        "Puducherry": (11.94, 79.81)
    }

    st.header("Geospatial Analysis")
    st.subheader("State-wise Aadhaar Enrollments (Hotspots)")

    # Age group selection
    age_col = st.selectbox(
        "Select Age Group for Map",
        ['age_0_5', 'age_5_17', 'age_18_greater']
    )

    # Aggregate by state
    state_summary = df.groupby('state')[age_col].sum().reset_index()

    # Create multiple points per state proportional to enrollment
    hotspot_rows = []
    max_points_per_state = 50  # max number of points to avoid overcrowding

    for _, row in state_summary.iterrows():
        state = row['state']
        count = row[age_col]

        # Scale the number of points (normalize large numbers)
        n_points = int((count / state_summary[age_col].max()) * max_points_per_state)
        n_points = max(n_points, 1)  # ensure at least 1 point

        lat, lon = STATE_CENTROIDS.get(state, (None, None))
        if lat is not None and lon is not None:
            for _ in range(n_points):
                # Add small random jitter to separate points visually
                hotspot_rows.append({
                    'state': state,
                    'lat': lat + np.random.uniform(-0.2, 0.2),
                    'lon': lon + np.random.uniform(-0.2, 0.2),
                    age_col: count
                })

    map_df = pd.DataFrame(hotspot_rows)

    # Plot hotspots
    fig = px.scatter_mapbox(
        map_df,
        lat="lat",
        lon="lon",
        hover_name="state",
        hover_data=[age_col],
        color_discrete_sequence=["red"],
        zoom=4,
        mapbox_style="carto-positron"
    )

    fig.update_traces(marker=dict(size=6, opacity=0.7))  

    st.plotly_chart(fig, use_container_width=True)

# HELP TAB

with tab5:
        st.header("Dashboard Usage Guide")
    
        st.markdown("""
        ## Purpose of the Dashboard
        This dashboard enables **exploratory data analysis (EDA)** of Aadhaar enrollment data to identify:
        - Regional enrollment patterns
        - Age-group-wise distribution
        - Temporal (month-wise) trends
        - State-level enrollment hotspots
    
        It is designed for **academic analysis, policy insights, and data-driven decision support**.
    
        ---
        ## Sidebar Filters
        Use the sidebar to control the scope of analysis:
        - **Months**: Filter enrollment data for specific months  
        - All visualizations automatically update based on selected filters
    
        *If no data matches the filters, the dashboard will stop execution.*
    
        ---
        ## Analysis Tabs Explained
    
        ### Univariate Analysis
        - Analyzes **one variable at a time**
        - Includes:
            - Top 10 states by enrollment count
            - Month-wise distribution of adult enrollments
            - Contribution of top 10 districts
        - Helps understand **overall distribution and concentration**
    
        ### Bivariate Analysis
        - Examines relationships between **state and age groups**
        - Boxplots highlight:
            - Variability across states
            - Presence of outliers
            - Comparative enrollment spread
    
        ### Multivariate Analysis
        - Simultaneous comparison of **multiple age groups**
        - Heatmaps reveal:
            - High and low enrollment regions
            - State-wise and district-wise patterns
        - Useful for **cross-dimensional insights**
    
        ### Geospatial Analysis
        - Visualizes **state-level enrollment intensity**
        - Uses:
            - State centroids
            - Density-scaled jittered points
        - Hotspots indicate **higher relative enrollment volumes**
        - Age group can be selected dynamically
    
        ---
        ## Interpretation Tips
        - Larger clusters on the map = higher enrollment concentration
        - Darker heatmap colors = higher total enrollments
        - Boxplot width & spread indicate variability across regions
    
        ---
        ## Data Notes & Assumptions
        - Data is **aggregated**, not individual-level
        - Geospatial visualization uses **approximate state centroids**
        - Month values represent **calendar months**, not exact dates
    
        ---
        ## Intended Use Cases
        - Academic projects & hackathons
        - Public policy and governance analysis
        - UIDAI enrollment trend exploration
        - Data analytics demonstrations
    
        ## Conclusion
        This dashboard provides a **comprehensive, interactive EDA framework** for understanding Aadhaar enrollment dynamics across time, geography, and  demographics.
        """)

# DATA PREVIEW
st.header("Filtered Dataset Preview")
st.dataframe(df.head(100))
st.write("Filtered dataset shape:", df.shape)

st.success("Aadhaar Enrollment Analytics Dashboard Loaded Successfully")
