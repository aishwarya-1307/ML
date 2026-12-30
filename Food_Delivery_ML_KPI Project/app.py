import os
from pathlib import Path
from datetime import datetime, timedelta
from uuid import uuid4
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import pydeck as pdk


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Food Delivery Intelligence",
    page_icon="🚴",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "food_delivery.csv"
MODEL_FILE = BASE_DIR / "delivery_model.pkl"
HISTORY_FILE = BASE_DIR / "prediction_history.csv"
TRACKING_FILE = BASE_DIR / "delivery_tracking.csv"

TARGET = "Delivery_Time_min"

DELIVERY_STAGES = [
    "Order Placed",
    "Preparing",
    "Picked Up",
    "On the Way",
    "Delivered"
]

STAGE_PROGRESS = {
    "Order Placed": 10,
    "Preparing": 25,
    "Picked Up": 50,
    "On the Way": 75,
    "Delivered": 100
}


# =========================================================
# 2. DARK PREMIUM THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d19, #101a2b);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #101827;
    border-right: 1px solid #26354b;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #17243a, #202f48);
    padding: 16px;
    border-radius: 14px;
    border: 1px solid #33465f;
}

[data-testid="stMetricLabel"] {
    color: #a9b9ce;
}

[data-testid="stMetricValue"] {
    color: #ffad42;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #f97316, #fb923c);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates().dropna()
    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


if not DATA_FILE.exists():
    st.error("food_delivery.csv not found. Keep it in the same folder as app.py.")
    st.stop()

if not MODEL_FILE.exists():
    st.error("delivery_model.pkl not found. Run python train_model.py first.")
    st.stop()

data = load_data()
model = load_model()

if data.empty or TARGET not in data.columns:
    st.error("Dataset is empty or the target column is missing.")
    st.stop()

features = data.drop(columns=[TARGET]).columns.tolist()

numeric_features = data[features].select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = data[features].select_dtypes(
    include="object"
).columns.tolist()


# =========================================================
# 4. HISTORY AND TRACKING FUNCTIONS
# =========================================================

def load_history():

    if HISTORY_FILE.exists():

        try:
            return pd.read_csv(HISTORY_FILE)

        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    return pd.DataFrame()


def save_prediction(record):

    old = load_history()

    updated = pd.concat(
        [old, pd.DataFrame([record])],
        ignore_index=True
    )

    updated.to_csv(HISTORY_FILE, index=False)


def load_tracking():

    if TRACKING_FILE.exists():

        try:
            return pd.read_csv(TRACKING_FILE)

        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    return pd.DataFrame()


def save_tracking_record(record):

    old = load_tracking()

    updated = pd.concat(
        [old, pd.DataFrame([record])],
        ignore_index=True
    )

    updated.to_csv(TRACKING_FILE, index=False)


def update_tracking_record(tracking_id, new_status):

    tracking = load_tracking()

    if tracking.empty:
        return False

    match = (
        tracking["Tracking_ID"].astype(str)
        == str(tracking_id)
    )

    if not match.any():
        return False

    tracking.loc[match, "Delivery_Status"] = new_status

    tracking.loc[match, "Progress_Percent"] = (
        STAGE_PROGRESS[new_status]
    )

    tracking.loc[match, "Last_Updated"] = (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    tracking.to_csv(TRACKING_FILE, index=False)

    return True


def status_index(status):

    try:
        return DELIVERY_STAGES.index(str(status))

    except ValueError:
        return 0


# =========================================================
# 5. CHART DESIGN
# =========================================================

def style_chart(ax):

    ax.set_facecolor("#17243a")

    ax.tick_params(colors="#dbeafe")

    ax.xaxis.label.set_color("#dbeafe")
    ax.yaxis.label.set_color("#dbeafe")

    ax.title.set_color("#ffad42")

    ax.grid(alpha=0.15, color="white")

    ax.figure.patch.set_facecolor("#101a2b")


# =========================================================
# 6. DEMO DELIVERY MAP
# =========================================================

def make_demo_map():

    restaurant = {
        "name": "Restaurant Pickup",
        "lat": 17.3850,
        "lon": 78.4867
    }

    customer = {
        "name": "Customer Destination",
        "lat": 17.3950,
        "lon": 78.5000
    }

    points = pd.DataFrame([
        {
            "name": restaurant["name"],
            "latitude": restaurant["lat"],
            "longitude": restaurant["lon"]
        },
        {
            "name": customer["name"],
            "latitude": customer["lat"],
            "longitude": customer["lon"]
        }
    ])

    path_data = pd.DataFrame({
        "path": [[
            [restaurant["lon"], restaurant["lat"]],
            [customer["lon"], customer["lat"]]
        ]]
    })

    layers = [
        pdk.Layer(
            "ScatterplotLayer",
            data=points,
            get_position="[longitude, latitude]",
            get_fill_color="[255, 140, 40, 220]",
            get_radius=180,
            pickable=True
        ),

        pdk.Layer(
            "PathLayer",
            data=path_data,
            get_path="path",
            get_color=[255, 140, 40],
            get_width=6,
            width_min_pixels=4
        )
    ]

    view = pdk.ViewState(
        latitude=(restaurant["lat"] + customer["lat"]) / 2,
        longitude=(restaurant["lon"] + customer["lon"]) / 2,
        zoom=13,
        pitch=35
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view,
        tooltip={"text": "{name}"},
        map_style=(
            "https://basemaps.cartocdn.com/gl/"
            "dark-matter-gl-style/style.json"
        )
    )

    lat1, lon1 = np.radians(restaurant["lat"]), np.radians(restaurant["lon"])

    lat2, lon2 = np.radians(customer["lat"]), np.radians(customer["lon"])

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    distance = 6371 * 2 * np.arcsin(np.sqrt(a))

    return deck, distance


# =========================================================
# 7. PDF REPORT GENERATION
# =========================================================

def build_pdf_report():

    try:

        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle
        )

        buffer = BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=35,
            leftMargin=35,
            topMargin=35,
            bottomMargin=35
        )

        styles = getSampleStyleSheet()

        story = []

        story.append(
            Paragraph(
                "Food Delivery Intelligence Report",
                styles["Title"]
            )
        )

        story.append(Spacer(1, 12))

        story.append(
            Paragraph(
                "Generated on: " + datetime.now().strftime(
                    "%d %B %Y, %I:%M %p"
                ),
                styles["Normal"]
            )
        )

        story.append(Spacer(1, 18))

        total_orders = len(data)

        average_time = data[TARGET].mean()

        fastest_time = data[TARGET].min()

        delayed_orders = int(
            (data[TARGET] > delay_limit).sum()
        )

        on_time_orders = int(
            (data[TARGET] <= delay_limit).sum()
        )

        summary = [
            ["Performance Metric", "Value"],
            ["Total Dataset Orders", str(total_orders)],
            ["Average Delivery Time", f"{average_time:.2f} minutes"],
            ["Fastest Delivery", f"{fastest_time:.2f} minutes"],
            ["On-Time Orders", str(on_time_orders)],
            ["Delayed Orders", str(delayed_orders)]
        ]

        summary_table = Table(
            summary,
            colWidths=[260, 200]
        )

        summary_table.setStyle(TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#243b53")
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                8
            )
        ]))

        story.append(
            Paragraph(
                "Delivery Summary",
                styles["Heading2"]
            )
        )

        story.append(summary_table)

        story.append(Spacer(1, 20))

        history = load_history()

        story.append(
            Paragraph(
                "Recent Predictions",
                styles["Heading2"]
            )
        )

        if not history.empty:

            recent = history.tail(10)

            pdf_rows = [
                [
                    "Tracking ID",
                    "Predicted Time",
                    "Status"
                ]
            ]

            for _, row in recent.iterrows():

                pdf_rows.append([
                    str(row.get("Tracking_ID", "")),
                    str(
                        row.get(
                            "Predicted_Delivery_Time_min",
                            ""
                        )
                    ),
                    str(
                        row.get(
                            "Prediction_Status",
                            ""
                        )
                    )
                ])

            history_table = Table(
                pdf_rows,
                colWidths=[150, 130, 130]
            )

            history_table.setStyle(TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#243b53")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    6
                )
            ]))

            story.append(history_table)

        else:

            story.append(
                Paragraph(
                    "No prediction records available yet.",
                    styles["Normal"]
                )
            )

        story.append(Spacer(1, 20))

        tracking = load_tracking()

        story.append(
            Paragraph(
                "Delivery Tracking Snapshot",
                styles["Heading2"]
            )
        )

        if not tracking.empty:

            tracking_rows = [
                [
                    "Tracking ID",
                    "Delivery Status",
                    "Progress"
                ]
            ]

            for _, row in tracking.tail(10).iterrows():

                tracking_rows.append([
                    str(row.get("Tracking_ID", "")),
                    str(row.get("Delivery_Status", "")),
                    str(row.get("Progress_Percent", "")) + "%"
                ])

            tracking_table = Table(
                tracking_rows,
                colWidths=[150, 150, 110]
            )

            tracking_table.setStyle(TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#243b53")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    6
                )
            ]))

            story.append(tracking_table)

        else:

            story.append(
                Paragraph(
                    "No tracking records available yet.",
                    styles["Normal"]
                )
            )

        story.append(Spacer(1, 20))

        story.append(
            Paragraph(
                "Note: This project uses a small synthetic demonstration "
                "dataset. Predictions are for academic demonstration only. "
                "The route map uses sample coordinates and does not represent "
                "live GPS or actual road navigation.",
                styles["Italic"]
            )
        )

        document.build(story)

        buffer.seek(0)

        return buffer.getvalue()

    except ImportError:

        return None


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🚴 DELIVERY AI")

st.sidebar.caption("FOOD DELIVERY INTELLIGENCE")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "Advanced Analytics",
        "Smart Prediction",
        "Live Delivery Tracking",
        "ML Insights",
        "Order History",
        "Reports & Alerts",
        "Delivery Route Map"
    ]
)

st.sidebar.divider()

delay_limit = st.sidebar.slider(
    "On-time delivery limit (minutes)",
    15,
    60,
    30
)

st.sidebar.caption(
    "Machine Learning Project | Demo tracking simulation"
)


# =========================================================
# 9. DASHBOARD OVERVIEW
# =========================================================

if page == "Dashboard Overview":

    st.title("🚴 Food Delivery Dashboard")

    st.write("Food delivery performance at a glance.")

    total_orders = len(data)

    avg_time = data[TARGET].mean()

    fastest_time = data[TARGET].min()

    on_time_rate = (
        data[TARGET] <= delay_limit
    ).mean() * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Orders", total_orders)

    c2.metric("Average Delivery", f"{avg_time:.1f} min")

    c3.metric("Fastest Delivery", f"{fastest_time:.1f} min")

    c4.metric("On-Time Rate", f"{on_time_rate:.1f}%")

    tracking = load_tracking()

    st.divider()

    st.subheader("Tracking Snapshot")

    if tracking.empty:

        st.info(
            "No tracked predictions yet. Make a prediction first."
        )

    else:

        active = tracking[
            tracking["Delivery_Status"] != "Delivered"
        ]

        a, b, c = st.columns(3)

        a.metric("Tracked Deliveries", len(tracking))

        b.metric("Active Deliveries", len(active))

        c.metric(
            "Completed Deliveries",
            len(tracking) - len(active)
        )

    left, right = st.columns(2)

    with left:

        st.subheader("Delivery Time Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.hist(
            data[TARGET],
            bins=10,
            edgecolor="white"
        )

        ax.axvline(
            delay_limit,
            linestyle="--",
            label="On-time threshold"
        )

        ax.set_xlabel("Delivery Time (Minutes)")

        ax.set_ylabel("Number of Orders")

        ax.legend()

        style_chart(ax)

        st.pyplot(fig)

        plt.close(fig)

    with right:

        st.subheader("Delivery Status")

        status_counts = pd.Series({
            "On Time": (
                data[TARGET] <= delay_limit
            ).sum(),

            "Delayed": (
                data[TARGET] > delay_limit
            ).sum()
        })

        st.bar_chart(status_counts)

    st.subheader("On-Time Performance")

    st.progress(float(on_time_rate / 100))

    st.caption(
        f"Threshold: {delay_limit} minutes"
    )


# =========================================================
# 10. ADVANCED ANALYTICS
# =========================================================

elif page == "Advanced Analytics":

    st.title("📊 Advanced Analytics")

    left, right = st.columns(2)

    with left:

        st.subheader("Distance vs Delivery Time")

        if "Distance_km" in data.columns:

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.scatter(
                data["Distance_km"],
                data[TARGET]
            )

            ax.set_xlabel("Distance (KM)")

            ax.set_ylabel("Delivery Time (Minutes)")

            style_chart(ax)

            st.pyplot(fig)

            plt.close(fig)

        else:

            st.info(
                "Distance_km is not present in this dataset."
            )

    with right:

        st.subheader("Traffic Impact")

        if "Traffic_Level" in data.columns:

            st.bar_chart(
                data.groupby("Traffic_Level")[TARGET].mean()
            )

        else:

            st.info("Traffic_Level is not present.")

    left, right = st.columns(2)

    with left:

        st.subheader("Weather Impact")

        if "Weather" in data.columns:

            st.bar_chart(
                data.groupby("Weather")[TARGET].mean()
            )

        else:

            st.info("Weather is not present.")

    with right:

        st.subheader("Vehicle Performance")

        if "Vehicle_Type" in data.columns:

            st.bar_chart(
                data.groupby("Vehicle_Type")[TARGET].mean()
            )

        else:

            st.info("Vehicle_Type is not present.")

    if "Preparation_Time_min" in data.columns:

        st.subheader("Preparation Time Analysis")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.scatter(
            data["Preparation_Time_min"],
            data[TARGET]
        )

        ax.set_xlabel("Preparation Time")

        ax.set_ylabel("Delivery Time")

        style_chart(ax)

        st.pyplot(fig)

        plt.close(fig)

    st.subheader("Dataset Explorer")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 11. SMART PREDICTION
# =========================================================

elif page == "Smart Prediction":

    st.title("🔮 Smart Delivery Prediction")

    st.write(
        "Enter delivery details to estimate delivery time."
    )

    with st.form("prediction_form"):

        values = {}

        col1, col2 = st.columns(2)

        for i, feature in enumerate(features):

            current_col = col1 if i % 2 == 0 else col2

            with current_col:

                if feature in categorical_features:

                    options = sorted(
                        data[feature].astype(str).unique().tolist()
                    )

                    values[feature] = st.selectbox(
                        feature.replace("_", " "),
                        options
                    )

                else:

                    minimum = float(data[feature].min())

                    maximum = float(data[feature].max())

                    default = float(data[feature].median())

                    values[feature] = st.number_input(
                        feature.replace("_", " "),
                        min_value=minimum,
                        max_value=maximum,
                        value=default
                    )

        submitted = st.form_submit_button(
            "🚀 Predict & Create Tracking ID",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [values],
            columns=features
        )

        prediction = max(
            0.0,
            float(model.predict(input_df)[0])
        )

        prediction_status = (
            "On Time"
            if prediction <= delay_limit
            else "Delayed"
        )

        tracking_id = (
            "FD-" + uuid4().hex[:8].upper()
        )

        created_at = datetime.now()

        eta = created_at + timedelta(
            minutes=prediction
        )

        tracking_record = {
            "Tracking_ID": tracking_id,

            "Created_At": created_at.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Estimated_Delivery_Min": round(
                prediction,
                2
            ),

            "Estimated_Arrival": eta.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Delivery_Status": "Order Placed",

            "Progress_Percent": STAGE_PROGRESS[
                "Order Placed"
            ],

            "Delay_Flag": (
                "Potential Delay"
                if prediction > delay_limit
                else "Within Limit"
            ),

            "Last_Updated": created_at.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

        prediction_record = {
            "Prediction_Time": created_at.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Tracking_ID": tracking_id,

            **values,

            "Predicted_Delivery_Time_min": round(
                prediction,
                2
            ),

            "Estimated_Arrival": eta.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Prediction_Status": prediction_status
        }

        save_prediction(prediction_record)

        save_tracking_record(tracking_record)

        st.session_state["latest_tracking_id"] = tracking_id

        st.divider()

        st.subheader("Prediction Result")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Estimated Delivery",
            f"{prediction:.1f} min"
        )

        c2.metric(
            "Predicted Status",
            prediction_status
        )

        c3.metric(
            "Tracking ID",
            tracking_id
        )

        st.info(
            "Estimated arrival: "
            + eta.strftime("%d %b %Y, %I:%M %p")
        )

        if prediction_status == "Delayed":

            st.warning(
                "Potential delay detected."
            )

        else:

            st.success(
                "Estimated delivery is within the selected threshold."
            )

        st.success(
            "Prediction and tracking record saved successfully."
        )

        st.caption(
            "Open Live Delivery Tracking to simulate delivery progress."
        )


# =========================================================
# 12. LIVE DELIVERY TRACKING
# =========================================================

elif page == "Live Delivery Tracking":

    st.title("📍 Live Delivery Tracking & ETA Monitor")

    st.write(
        "Track saved predictions and simulate delivery stages."
    )

    tracking = load_tracking()

    if tracking.empty:

        st.info(
            "No tracking records found. "
            "Go to Smart Prediction and create a prediction first."
        )

    else:

        tracking["Tracking_ID"] = (
            tracking["Tracking_ID"].astype(str)
        )

        tracking_ids = tracking["Tracking_ID"].tolist()

        default_id = st.session_state.get(
            "latest_tracking_id"
        )

        default_index = (
            tracking_ids.index(default_id)
            if default_id in tracking_ids
            else 0
        )

        selected_id = st.selectbox(
            "Select Tracking ID",
            tracking_ids,
            index=default_index
        )

        selected_rows = tracking[
            tracking["Tracking_ID"] == selected_id
        ]

        order = selected_rows.iloc[-1]

        current_status = str(
            order.get(
                "Delivery_Status",
                "Order Placed"
            )
        )

        current_progress = int(
            float(
                order.get(
                    "Progress_Percent",
                    STAGE_PROGRESS.get(current_status, 10)
                )
            )
        )

        eta_text = str(
            order.get(
                "Estimated_Arrival",
                "Not available"
            )
        )

        estimated_minutes = float(
            order.get(
                "Estimated_Delivery_Min",
                0
            )
        )

        delay_flag = str(
            order.get(
                "Delay_Flag",
                "Not available"
            )
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Tracking ID",
            selected_id
        )

        c2.metric(
            "Estimated Delivery",
            f"{estimated_minutes:.1f} min"
        )

        c3.metric(
            "Current Status",
            current_status
        )

        st.subheader("Delivery Progress")

        st.progress(
            min(max(current_progress, 0), 100) / 100
        )

        st.caption(
            f"{current_progress}% completed"
        )

        stage_cols = st.columns(
            len(DELIVERY_STAGES)
        )

        current_index = status_index(
            current_status
        )

        for i, stage in enumerate(DELIVERY_STAGES):

            marker = (
                "✅" if i <= current_index else "⚪"
            )

            stage_cols[i].markdown(
                f"**{marker} {stage}**"
            )

        left, right = st.columns(2)

        with left:

            st.metric(
                "Estimated Arrival",
                eta_text
            )

            st.caption(
                f"Last updated: {order.get('Last_Updated', 'Not available')}"
            )

        with right:

            if delay_flag == "Potential Delay":

                st.warning(
                    "Potential delay alert: estimated time exceeds the threshold."
                )

            elif current_status == "Delivered":

                st.success(
                    "This delivery has been marked as delivered."
                )

            else:

                st.success(
                    "Current prediction is within the selected delay threshold."
                )

        if current_status != "Delivered":

            next_stage = DELIVERY_STAGES[
                current_index + 1
            ]

            st.info(
                f"Simulation next step: {next_stage}"
            )

            if st.button(
                f"Advance to: {next_stage}",
                use_container_width=True
            ):

                if update_tracking_record(
                    selected_id,
                    next_stage
                ):

                    st.success(
                        f"Tracking updated to {next_stage}."
                    )

                    st.rerun()

                else:

                    st.error(
                        "Could not update this tracking record."
                    )

        else:

            st.success(
                "Tracking simulation complete."
            )

        st.caption(
            "Demo limitation: stages are advanced manually. "
            "This is not connected to rider GPS or a real delivery service."
        )

        st.divider()

        st.subheader("All Tracking Records")

        st.dataframe(
            tracking,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Tracking Records",
            tracking.to_csv(index=False).encode("utf-8"),
            "delivery_tracking.csv",
            "text/csv"
        )


# =========================================================
# 13. ML INSIGHTS / FEATURE IMPORTANCE
# =========================================================

elif page == "ML Insights":

    st.title("🧠 Machine Learning Insights")

    try:

        algorithm = model.named_steps["algorithm"]

        preprocessor = model.named_steps["preprocessor"]

        if hasattr(
            algorithm,
            "feature_importances_"
        ):

            importance = algorithm.feature_importances_

            names = preprocessor.get_feature_names_out()

            importance_df = pd.DataFrame({
                "Feature": names,
                "Importance": importance
            }).sort_values(
                "Importance",
                ascending=False
            ).head(12)

            st.subheader("Top Important Features")

            fig, ax = plt.subplots(figsize=(9, 5))

            ax.barh(
                importance_df["Feature"][::-1],
                importance_df["Importance"][::-1]
            )

            ax.set_xlabel("Importance")

            style_chart(ax)

            st.pyplot(fig)

            plt.close(fig)

            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "Feature importance indicates which inputs the fitted model "
                "used most. It does not prove that a feature causes delivery "
                "time to change."
            )

        else:

            st.warning(
                "Feature importance is not available for this model. "
                "Train the Random Forest model to use this section."
            )

    except Exception as error:

        st.error(
            f"ML insights error: {error}"
        )


# =========================================================
# 14. ORDER HISTORY
# =========================================================

elif page == "Order History":

    st.title("📦 Prediction Order History")

    history = load_history()

    if history.empty:

        st.info(
            "No saved predictions yet. "
            "Make a prediction in Smart Prediction."
        )

    else:

        st.metric(
            "Total Predictions",
            len(history)
        )

        search = st.text_input(
            "Search order history by tracking ID or details"
        )

        filtered = history.copy()

        if search:

            mask = filtered.astype(str).apply(
                lambda col: col.str.contains(
                    search,
                    case=False,
                    na=False
                )
            ).any(axis=1)

            filtered = filtered[mask]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Order History",
            history.to_csv(index=False).encode("utf-8"),
            "prediction_history.csv",
            "text/csv"
        )


# =========================================================
# 15. REPORTS AND DELAY ALERTS
# =========================================================

elif page == "Reports & Alerts":

    st.title("📑 Reports & Delivery Alerts")

    delayed = data[
        data[TARGET] > delay_limit
    ]

    on_time = data[
        data[TARGET] <= delay_limit
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Dataset Orders",
        len(data)
    )

    c2.metric(
        "Delayed Orders",
        len(delayed)
    )

    c3.metric(
        "On-Time Orders",
        len(on_time)
    )

    st.divider()

    st.subheader("⚠️ Historical Delay Alerts")

    if not delayed.empty:

        st.warning(
            f"{len(delayed)} dataset orders exceeded "
            f"{delay_limit} minutes."
        )

        st.dataframe(
            delayed,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No delayed historical orders."
        )

    st.divider()

    st.subheader("Download CSV Reports")

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(
            "Download Complete Dataset",
            data.to_csv(index=False).encode("utf-8"),
            "food_delivery_report.csv",
            "text/csv",
            use_container_width=True
        )

    with c2:

        st.download_button(
            "Download Delayed Orders",
            delayed.to_csv(index=False).encode("utf-8"),
            "delayed_orders.csv",
            "text/csv",
            use_container_width=True
        )

    history = load_history()

    if not history.empty:

        st.download_button(
            "Download Prediction Report",
            history.to_csv(index=False).encode("utf-8"),
            "prediction_report.csv",
            "text/csv"
        )

    tracking = load_tracking()

    if not tracking.empty:

        st.download_button(
            "Download Delivery Tracking Report",
            tracking.to_csv(index=False).encode("utf-8"),
            "delivery_tracking_report.csv",
            "text/csv"
        )

    st.divider()

    st.subheader("Prediction-Based Delay Alerts")

    if (
        history.empty
        or "Prediction_Status" not in history.columns
    ):

        st.info(
            "No prediction alerts yet. Make a prediction first."
        )

    else:

        prediction_delays = history[
            history["Prediction_Status"] == "Delayed"
        ]

        if prediction_delays.empty:

            st.success(
                "No delayed predictions recorded."
            )

        else:

            st.warning(
                f"{len(prediction_delays)} saved predictions "
                "were marked as potentially delayed."
            )

            st.dataframe(
                prediction_delays,
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    st.subheader("📄 Download Professional PDF Report")

    pdf_data = build_pdf_report()

    if pdf_data is None:

        st.error(
            "PDF library is missing. Install it using: "
            "python -m pip install reportlab"
        )

    else:

        st.download_button(
            label="Download PDF Delivery Report",
            data=pdf_data,
            file_name="Food_Delivery_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# =========================================================
# 16. DELIVERY ROUTE MAP
# =========================================================

elif page == "Delivery Route Map":

    st.title("🗺️ Delivery Route Map")

    st.write(
        "Demonstration map showing a sample restaurant pickup "
        "and customer delivery location."
    )

    st.warning(
        "Demo only: these coordinates are illustrative sample locations "
        "near Hyderabad, not actual restaurant or customer addresses."
    )

    deck, straight_distance = make_demo_map()

    st.pydeck_chart(
        deck,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Pickup Point",
        "Restaurant"
    )

    c2.metric(
        "Destination",
        "Customer"
    )

    c3.metric(
        "Straight-line Distance",
        f"{straight_distance:.2f} km"
    )

    st.caption(
        "The orange line is a straight illustrative connection, "
        "not a road route. The map does not display live GPS movement."
    )


# =========================================================
# 17. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <center style='color:#94a3b8;'>
    FOOD DELIVERY INTELLIGENCE |
    MACHINE LEARNING PROJECT
    </center>
    """,
    unsafe_allow_html=True
)