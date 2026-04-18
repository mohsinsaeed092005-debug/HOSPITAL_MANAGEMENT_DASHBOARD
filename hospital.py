import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import LabelEncoder

# Page Layout
st.set_page_config(page_title="Hospital Analysis Dashboard", layout="wide")

# 1. Loading Data
@st.cache_data
def load_data():
    df = pd.read_csv('healthcare_dataset.csv')
    # Column names se extra spaces khatam karne ke liye
    df.columns = df.columns.str.strip()
    return df

try:
    df = load_data()

    # --- ERROR FIXING SECTION ---
    # Hum check karte hain ke 'Outcome' hai ya 'Test Results'
    if 'Outcome' in df.columns:
        target_col = 'Outcome'
    elif 'Test Results' in df.columns:
        target_col = 'Test Results'
    else:
        # Agar dono na hon to 'Medical Condition' use karlo analytics ke liye
        target_col = 'Medical Condition'

    # Cleaning: Removing null values for the target column
    df = df[df[target_col].notna()]

    # Label Encoding (Sirf agar aapko machine learning ke liye chahiye)
    le = LabelEncoder()
    df['Encoded_Target'] = le.fit_transform(df[target_col])

    # --- SIDEBAR ---
    st.sidebar.header("Filter Panels")
    selected_gender = st.sidebar.multiselect("Gender Select Karein:", df['Gender'].unique(), default=df['Gender'].unique())
    selected_condition = st.sidebar.multiselect("Medical Condition:", df['Medical Condition'].unique(), default=df['Medical Condition'].unique()[:3])

    # Filtering Data
    mask = df['Gender'].isin(selected_gender) & df['Medical Condition'].isin(selected_condition)
    filtered_df = df[mask]

    # --- MAIN DASHBOARD ---
    st.title("🏥 Hospital Data Analysis & Visuals")
    
    # KPIs
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Total Records", len(filtered_df))
    kpi2.metric("Avg Bill", f"${filtered_df['Billing Amount'].mean():,.2f}")
    kpi3.metric("Selected Conditions", len(selected_condition))

    st.markdown("---")

    # --- GRAPHS SECTION ---
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Billing vs Medical Condition")
        # Interactive Bar Chart
        fig1 = px.bar(filtered_df, x='Medical Condition', y='Billing Amount', 
                      color='Admission Type', barmode='group',
                      title="Condition wise Billing Amount")
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.subheader("Patient Age Distribution")
        # Interactive Histogram
        fig2 = px.histogram(filtered_df, x='Age', color='Gender', 
                            marginal="rug", title="Age Group Distribution")
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Insurance Provider Share")
        # Pie Chart
        fig3 = px.pie(filtered_df, names='Insurance Provider', values='Billing Amount',
                      title="Revenue by Insurance Provider", hole=0.3)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("Admission Type Trend")
        # Count Plot
        fig4 = px.bar(filtered_df['Admission Type'].value_counts().reset_index(), 
                      x='Admission Type', y='count', color='Admission Type',
                      title="Urgent vs Elective vs Emergency")
        st.plotly_chart(fig4, use_container_width=True)

    # Raw Data Table
    st.subheader("📋 Sample Data")
    st.dataframe(filtered_df.head(10))

except Exception as e:
    st.error(f"System Error: {e}")
    st.info("Check karein ke aapki CSV file mein columns ke naam kya hain.")