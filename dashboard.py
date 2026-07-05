import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Package Security Dashboard", layout="wide")
st.title("Package Security Dashboard")

LOG_FILE = "event_log.csv"

if not os.path.exists(LOG_FILE):
    st.warning("No event_log.csv found yet. Run script.py and trigger some events first.")
    st.stop()

df = pd.read_csv(LOG_FILE)

if df.empty:
    st.info("No events logged yet.")
    st.stop()

df = df.sort_values("timestamp", ascending=False).reset_index(drop=True)

st.sidebar.header("Filters")
tag_filter = st.sidebar.selectbox(
    "Filter by tag",
    ["All"] + sorted(df["tag"].dropna().astype(str).unique().tolist())
)
person_filter = st.sidebar.selectbox(
    "Filter by person",
    ["All"] + sorted(df["person"].dropna().astype(str).unique().tolist())
)

filtered_df = df.copy()

if tag_filter != "All":
    filtered_df = filtered_df[filtered_df["tag"] == tag_filter]

if person_filter != "All":
    filtered_df = filtered_df[filtered_df["person"] == person_filter]

filtered_df = filtered_df.reset_index(drop=True)

authorized_mask = filtered_df["tag"].fillna("").astype(str).str.startswith("AUTHORIZED_")
inspected_mask = filtered_df["tag"].fillna("").astype(str).isin([
    "INSPECTED",
    "AUTHORIZED_INSPECTED"
])
theft_mask = filtered_df["tag"].fillna("").astype(str).isin(["THEFT"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Events", len(filtered_df))
col2.metric("Thefts", int(theft_mask.sum()))
col3.metric("Authorized", int(authorized_mask.sum()))
col4.metric("Inspected", int(inspected_mask.sum()))

st.subheader("Event Log")

display_df = filtered_df.copy()
display_df.insert(0, "clip_id", [f"clip_{i}" for i in range(len(display_df))])

selected_clip = st.radio(
    "Select an event to jump to its clip",
    options=list(range(len(filtered_df))),
    format_func=lambda i: (
        f"{filtered_df.loc[i, 'timestamp']} | "
        f"{filtered_df.loc[i, 'tag']} | "
        f"{filtered_df.loc[i, 'person']}"
    ),
    horizontal=False
) if len(filtered_df) > 0 else None

st.dataframe(display_df, use_container_width=True, hide_index=True)

st.subheader("Saved Clips")

if len(filtered_df) == 0:
    st.info("No events match the selected filters.")
    st.stop()

for i, row in filtered_df.iterrows():
    is_selected = (selected_clip == i)

    if is_selected:
        st.markdown(
            f"""
            <div id="clip_{i}" style="
                padding: 10px 14px;
                border-radius: 12px;
                border: 1px solid rgba(59,130,246,0.6);
                background: rgba(59,130,246,0.08);
                margin-bottom: 12px;
            ">
                <strong>Selected Clip</strong>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(f'<div id="clip_{i}"></div>', unsafe_allow_html=True)

    meta_col, video_col, side_col = st.columns([1.2, 2.2, 0.6])

    with meta_col:
        st.markdown(f"**Time:** {row['timestamp']}")
        st.markdown(f"**Tag:** {row['tag']}")
        st.markdown(f"**Person:** {row['person']}")

        video_path = str(row.get("footage_path", "")).strip()
        if video_path:
            st.caption(video_path)
        else:
            st.caption("No video path saved for this event.")

    with video_col:
        video_path = str(row.get("footage_path", "")).strip()

        if video_path and os.path.exists(video_path):
            with open(video_path, "rb") as video_file:
                st.video(video_file.read())
        elif video_path:
            st.error(f"Video file not found: {video_path}")
        else:
            st.info("No saved clip for this event.")

    st.divider()

if selected_clip is not None:
    st.markdown(
        f"""
        <script>
            const el = window.parent.document.getElementById("clip_{selected_clip}");
            if (el) {{
                el.scrollIntoView({{ behavior: "smooth", block: "center" }});
            }}
        </script>
        """,
        unsafe_allow_html=True
    )