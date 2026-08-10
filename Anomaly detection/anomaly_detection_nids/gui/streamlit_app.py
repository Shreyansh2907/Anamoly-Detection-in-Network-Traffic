import os
import sys
import json
import time
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.utils import ensure_dirs, get_logger
from scripts import preprocess as prep
from scripts import trains_model as tm
from scripts import evaluate_models as ev
from importlib import reload
tm = reload(tm)

st.set_page_config(page_title="NIDS - Second Review", page_icon="🛰️", layout="wide")
logger = get_logger("streamlit")

ensure_dirs(["data/raw", "data/processed", "models", "models/metrics", "models/plots", "logs"])

# ---- App-wide styling (subtle, professional) ----
st.markdown(
    """
    <style>
    :root {
        --brand-primary: #0F766E; /* default light */
        --brand-accent: #14B8A6;
        --text-muted: #6b7280;
        --card-bg: #0b15201a;
        --card-surface: #ffffff;
        --card-border: #e5e7eb;
    }
    .main h1 { margin-bottom: .25rem; }
    .main h2 { margin-top: .75rem; }
    .hero { padding: 1rem 1.25rem; border-radius: 12px; background: var(--card-bg); border: 1px solid var(--card-border); }
    .kpi-card { padding: .75rem 1rem; border-radius: 10px; background: var(--card-surface); border: 1px solid var(--card-border); }
    .kpi-title { color: var(--text-muted); font-size: .8rem; margin-bottom: .25rem; }
    .kpi-value { font-size: 1.25rem; font-weight: 700; color: var(--brand-primary); }
    div.stButton>button:first-child { background: var(--brand-primary); color: #fff; border: 0; }
    div.stButton>button:first-child:hover { background: var(--brand-accent); }
    .stDataFrame { border-radius: 8px; overflow: hidden; border: 1px solid var(--card-border); }
    .streamlit-expanderHeader { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    # Appearance & Diagnostics always on top
    st.subheader("Appearance")
    appearance = st.selectbox("Theme", ["Light", "Dark"], index=0)
    st.session_state["appearance"] = appearance
    st.caption(f"Running: {os.path.basename(__file__)}")
    try:
        st.caption(f"Modified: {time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(__file__)))}")
    except Exception:
        pass

    st.header("Data Settings")
    data_path = st.text_input("CSV path", value="data/raw/Raw Dataset.csv")
    sample_frac = st.slider("Sample fraction", min_value=0.001, max_value=0.2, value=0.02, step=0.001)
    random_state = st.number_input("Random seed", min_value=0, value=42, step=1)

    st.divider()

    @st.cache_data(show_spinner=False)
    def preview_data(csv_path: str, n_rows: int = 200):
        try:
            df_head = pd.read_csv(csv_path, header=None, nrows=n_rows, low_memory=False)
            headers = [f"f{i}" for i in range(df_head.shape[1] - 1)] + ["label"]
            df_head.columns = headers
            return df_head
        except Exception:
            return None

    df_preview = preview_data(data_path)
    if df_preview is not None:
        st.caption("Preview (first 200 rows detected as headerless)")
        st.dataframe(df_preview.head(10), use_container_width=True, height=240)
    else:
        st.info("Provide a valid CSV path to preview data.")

    st.divider()
    run_pp = st.button("Run Preprocessing", use_container_width=True)

    try:
        meta_json_path = os.path.join("data/processed", "meta.json")
        if os.path.exists(meta_json_path):
            with open(meta_json_path, "r") as f:
                meta_bytes = f.read().encode()
            st.download_button("Download meta.json", meta_bytes, file_name="meta.json")
    except Exception:
        pass

    st.divider()
    st.header("About")
    st.markdown(
        """
        This demo showcases a production-style Network Intrusion Detection system using
        classical ML models. Use the controls above to sample, preprocess, train, and
        evaluate. Results are downloadable for review.
        """
    )
    st.caption("Built with Streamlit • Designed for stakeholder demo readiness")

# Theme overrides via CSS variables
if st.session_state.get("appearance") == "Dark":
    st.markdown(
        """
        <style>
        :root {
            --brand-primary: #14B8A6;
            --brand-accent: #2DD4BF;
            --text-muted: #9CA3AF;
            --card-bg: rgba(255,255,255,0.06);
            --card-surface: #0f172a; /* slate-900 */
            --card-border: #1f2937;  /* gray-800 */
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        :root {
            --brand-primary: #0F766E;
            --brand-accent: #14B8A6;
            --text-muted: #6b7280;
            --card-bg: #0b15201a;
            --card-surface: #ffffff;
            --card-border: #e5e7eb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def step(msg: str, area):
    logger.info(msg)
    area.write(f"• {msg}")

def show_cm_for(model_name: str):
    plot_path = os.path.join("models", "plots", f"{model_name}_cm.png")
    if os.path.exists(plot_path):
        st.image(plot_path, caption=f"{model_name} - Confusion Matrix", use_container_width=True)

def metric_triplet_from_report(report: dict):
    # Try several common keys for the positive class, then fall back to macro avg
    candidate_keys = [
        "1",
        "1.0",
        1,
    ]
    cls = None
    for key in candidate_keys:
        if key in report and isinstance(report[key], dict):
            cls = report[key]
            break
    if cls is None:
        cls = report.get("macro avg") or {}
    return (
        cls.get("precision", None),
        cls.get("recall", None),
        cls.get("f1-score", None),
    )

def load_metrics(model_name: str):
    metrics_path = os.path.join("models", "metrics", f"{model_name}.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f), metrics_path
    return None, None

def download_buttons(model_name: str, res: dict):
    metrics_obj, metrics_path = load_metrics(model_name)
    col_a, col_b = st.columns(2)
    if metrics_obj is not None:
        col_a.download_button(
            label="Download metrics JSON",
            data=json.dumps(metrics_obj, indent=2).encode(),
            file_name=f"{model_name}_metrics.json",
            mime="application/json",
        )
    plot_path = os.path.join("models", "plots", f"{model_name}_cm.png")
    if os.path.exists(plot_path):
        with open(plot_path, "rb") as f:
            col_b.download_button(
                label="Download confusion matrix PNG",
                data=f.read(),
                file_name=f"{model_name}_cm.png",
                mime="image/png",
            )

# Title and caption moved into hero header for a cleaner, professional look

@st.cache_data(show_spinner=True)
def cached_preprocess(data_path: str, sample_frac: float, random_state: int):
    meta = prep.run_preprocessing(data_path=data_path, sample_frac=sample_frac, random_state=random_state)
    return meta

"""Hero header with KPIs"""
with st.container():
    # Derive lightweight KPIs for quick HR-friendly overview
    try:
        model_paths = [
            os.path.join("models", f"{m}.joblib") for m in ["knn", "svm_linear", "random_forest"]
        ]
        models_trained = sum(1 for p in model_paths if os.path.exists(p))
    except Exception:
        models_trained = 0

    try:
        meta_path = os.path.join("data", "processed", "meta.json")
        last_run = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(meta_path))) if os.path.exists(meta_path) else "—"
    except Exception:
        last_run = "—"

    try:
        preview_shape = f"{df_preview.shape[0]}×{df_preview.shape[1]}" if 'df_preview' in globals() and df_preview is not None else "—"
    except Exception:
        preview_shape = "—"

    build_ts = time.strftime("%Y-%m-%d %H:%M", time.localtime())
    st.markdown(
        """
        <div class="hero">
            <h1>Network Intrusion Detection</h1>
            <p style="margin:0;color:var(--text-muted)">KNN • Linear SVM • Random Forest <span style='margin-left:.5rem;padding:.15rem .4rem;border:1px solid var(--card-border);border-radius:6px;font-size:.75rem;'>Build: {build_ts}</span></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown("<div class='kpi-card'><div class='kpi-title'>Models Trained</div><div class='kpi-value'>%s / 3</div></div>" % models_trained, unsafe_allow_html=True)
    with k2:
        st.markdown("<div class='kpi-card'><div class='kpi-title'>Last Preprocess</div><div class='kpi-value'>%s</div></div>" % last_run, unsafe_allow_html=True)
    with k3:
        st.markdown("<div class='kpi-card'><div class='kpi-title'>Data Preview</div><div class='kpi-value'>%s</div></div>" % preview_shape, unsafe_allow_html=True)

# ---- Anomaly Identification and Viewing Section ----
@st.cache_data(show_spinner=True)
def load_dataset_with_anomalies(csv_path: str, sample_frac: float, random_state: int):
    """Load dataset and identify all anomalies"""
    try:
        df_raw = pd.read_csv(csv_path, header=None, low_memory=False)
        n_cols = df_raw.shape[1]
        headers = [f"f{i}" for i in range(n_cols - 1)] + ["label"]
        df_raw.columns = headers
        
        # Convert label to binary (0 = normal, 1 = anomaly)
        if df_raw["label"].dtype == object:
            try:
                df_raw["label"] = pd.to_numeric(df_raw["label"], errors="coerce").fillna(0).astype(int)
                df_raw["label"] = (df_raw["label"] != 0).astype(int)
            except Exception:
                df_raw["label"] = (df_raw["label"].astype(str).str.lower().isin(
                    ["1", "true", "anomaly", "attack"]
                )).astype(int)
        else:
            df_raw["label"] = (df_raw["label"] != 0).astype(int)
        
        # Apply sampling
        df = df_raw.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)
        
        # Add row index for reference
        df.insert(0, "Row_ID", range(len(df)))
        
        # Separate anomalies and normal records
        anomalies_df = df[df["label"] == 1].copy()
        normal_df = df[df["label"] == 0].copy()
        
        return {
            "full_dataset": df,
            "anomalies": anomalies_df,
            "normal": normal_df,
            "total_records": len(df),
            "total_anomalies": len(anomalies_df),
            "total_normal": len(normal_df),
            "anomaly_percentage": (len(anomalies_df) / len(df) * 100) if len(df) > 0 else 0
        }
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        return None

with st.container():
    st.subheader("🔍 Dataset Anomaly Analysis")
    st.markdown("**View and analyze all anomalies identified in the dataset**")
    
    # Explanation expander
    with st.expander("ℹ️ How are anomalies identified?", expanded=False):
        st.markdown("""
        **Anomaly Identification Process:**
        
        1. **Dataset Structure**: The dataset uses a label column (last column) that indicates whether each record is normal or anomalous.
        
        2. **Label Conversion**: 
           - If labels are numeric: `0` = Normal, any non-zero value = Anomaly
           - If labels are text: Values like "1", "true", "anomaly", or "attack" = Anomaly
        
        3. **Identification**: Records with `label = 1` are marked as **anomalies**, records with `label = 0` are marked as **normal**.
        
        4. **Counting**: The system counts all records where `label == 1` to determine the total number of anomalies in the dataset.
        
        **Answer for Evaluator:**
        > "We identify anomalies by examining the label column in the dataset. The label column contains ground truth information where 0 represents normal network traffic and 1 (or non-zero) represents anomalous/attack traffic. We convert all labels to binary format (0 or 1), then count and display all records where label=1 as anomalies. This allows us to see exactly which network connections in the dataset are marked as suspicious or malicious activities."
        """)
    
    # Load anomalies button
    if st.button("🔎 Load and Identify All Anomalies", use_container_width=True, type="primary"):
        with st.spinner("Loading dataset and identifying anomalies..."):
            anomalies_data = load_dataset_with_anomalies(data_path, sample_frac, random_state)
            st.session_state["anomalies_data"] = anomalies_data
    
    # Display results if anomalies data exists
    if "anomalies_data" in st.session_state and st.session_state["anomalies_data"] is not None:
        data = st.session_state["anomalies_data"]
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", f"{data['total_records']:,}")
        with col2:
            st.metric("🚨 Anomalies Found", f"{data['total_anomalies']:,}", 
                     delta=f"{data['anomaly_percentage']:.2f}%")
        with col3:
            st.metric("✅ Normal Records", f"{data['total_normal']:,}")
        with col4:
            st.metric("Ratio", f"1:{data['total_normal']//data['total_anomalies'] if data['total_anomalies'] > 0 else 'N/A'}")
        
        st.markdown("---")
        
        # Anomalies table with pagination
        if len(data['anomalies']) > 0:
            st.markdown(f"### 📋 All Anomalies ({data['total_anomalies']} records)")
            
            # Search and filter options
            search_col1, search_col2 = st.columns([3, 1])
            with search_col1:
                search_term = st.text_input("🔍 Search in anomalies", placeholder="Enter value to search across all columns...")
            with search_col2:
                rows_per_page = st.selectbox("Rows per page", [10, 25, 50, 100, 500], index=1)
            
            # Filter anomalies based on search
            anomalies_filtered = data['anomalies'].copy()
            if search_term:
                try:
                    # Search across all columns
                    mask = anomalies_filtered.astype(str).apply(
                        lambda x: x.str.contains(search_term, case=False, na=False)
                    ).any(axis=1)
                    anomalies_filtered = anomalies_filtered[mask]
                except Exception:
                    pass
            
            if len(anomalies_filtered) > 0:
                # Pagination
                total_pages = (len(anomalies_filtered) - 1) // rows_per_page + 1
                page_num = st.number_input(f"Page (1-{total_pages})", min_value=1, max_value=total_pages, value=1, step=1)
                start_idx = (page_num - 1) * rows_per_page
                end_idx = start_idx + rows_per_page
                
                # Display current page
                st.info(f"Showing rows {start_idx+1} to {min(end_idx, len(anomalies_filtered))} of {len(anomalies_filtered)} anomalies")
                
                # Format display - show all columns but make it scrollable
                display_df = anomalies_filtered.iloc[start_idx:end_idx].copy()
                
                # Highlight anomaly label column
                st.dataframe(
                    display_df.style.apply(
                        lambda x: ['background-color: #fee2e2' if x.name == 'label' else '' for _ in x],
                        axis=1
                    ),
                    use_container_width=True,
                    height=400
                )
                
                # Download options
                download_col1, download_col2 = st.columns(2)
                with download_col1:
                    csv_anomalies = anomalies_filtered.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label=f"⬇️ Download All {len(anomalies_filtered)} Anomalies (CSV)",
                        data=csv_anomalies,
                        file_name=f"anomalies_{data['total_anomalies']}_records.csv",
                        mime="text/csv"
                    )
                with download_col2:
                    csv_full = data['full_dataset'].to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label=f"⬇️ Download Full Dataset (CSV)",
                        data=csv_full,
                        file_name=f"full_dataset_{data['total_records']}_records.csv",
                        mime="text/csv"
                    )
                
                # Summary statistics for anomalies
                with st.expander("📊 Anomaly Statistics", expanded=False):
                    st.markdown("**Numerical Feature Statistics for Anomalies:**")
                    numeric_cols = anomalies_filtered.select_dtypes(include=[np.number]).columns.tolist()
                    if 'label' in numeric_cols:
                        numeric_cols.remove('label')
                    if 'Row_ID' in numeric_cols:
                        numeric_cols.remove('Row_ID')
                    if len(numeric_cols) > 0:
                        st.dataframe(anomalies_filtered[numeric_cols].describe(), use_container_width=True)
                    
                    st.markdown("**Distribution:**")
                    dist_col1, dist_col2 = st.columns(2)
                    with dist_col1:
                        st.bar_chart(data['full_dataset']['label'].value_counts())
                    with dist_col2:
                        pie_data = pd.DataFrame({
                            'Type': ['Normal', 'Anomaly'],
                            'Count': [data['total_normal'], data['total_anomalies']]
                        })
                        st.bar_chart(pie_data.set_index('Type'))
            else:
                st.warning(f"No anomalies found matching the search term: '{search_term}'")
        else:
            st.warning("⚠️ No anomalies found in the dataset. All records are labeled as normal (label=0).")
    else:
        st.info("👆 Click the button above to load the dataset and identify all anomalies.")

with st.container():
    st.subheader("Model Training & Evaluation")
    with st.expander("Demo Script", expanded=False):
        st.markdown(
            """
            - Start: Briefly explain the dataset and the binary label (normal vs anomaly).
            - Configure: Adjust sampling fraction and seed in the sidebar.
            - Preprocess: Click "Run Preprocessing" and show the activity log and summary.
            - Train: In each tab, run training (KNN, Linear SVM, Random Forest).
            - Evaluate: Walk through KPIs, classification report, and confusion matrix.
            - Compare: Open the Compare tab to discuss side-by-side metrics.
            - Deliverables: Use the download buttons or the package download at the bottom.
            """
        )
    log_expander = st.expander("Activity log", expanded=False)
    with log_expander:
        console = st.empty()
    progress = st.progress(0)

    if run_pp:
        console.write("")
        progress.progress(0)
        step("Starting preprocessing…", console)
        meta = cached_preprocess(data_path, sample_frac, random_state)
        progress.progress(50)
        st.toast("Preprocessing complete", icon="✅")
        with st.expander("Preprocessing summary", expanded=False):
            st.json(meta)
        progress.progress(100)
        time.sleep(0.3)
        progress.empty()

    tab_knn, tab_svm, tab_rf, tab_cmp = st.tabs(["KNN", "Linear SVM", "Random Forest", "Compare"])

    with tab_knn:
        st.markdown("**K-Nearest Neighbors**")
        if st.button("Train KNN"):
            console.write("")
            progress.progress(0)
            step("Starting preprocessing…", console)
            meta = cached_preprocess(data_path, sample_frac, random_state)
            progress.progress(25)

            step("Training KNN…", console)
            model_path = tm.train_knn(k=5)
            progress.progress(60)

            step("Evaluating KNN…", console)
            res = ev.evaluate_one("knn", model_path)
            progress.progress(85)

            p, r, f1 = metric_triplet_from_report(res["report"]) 
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{res['accuracy']:.4f}")
            if p is not None:
                m2.metric("Precision (1)", f"{p:.4f}")
            if r is not None:
                m3.metric("Recall (1)", f"{r:.4f}")
            if f1 is not None:
                m4.metric("F1 (1)", f"{f1:.4f}")
            with st.expander("Full classification report"):
                st.json(res["report"])
            show_cm_for("knn")
            download_buttons("knn", res)
            progress.progress(100)
            time.sleep(0.3)
            progress.empty()

    with tab_svm:
        st.markdown("**Linear Support Vector Machine**")
        if st.button("Train SVM (LinearSVC)"):
            console.write("")
            progress.progress(0)
            step("Starting preprocessing…", console)
            meta = cached_preprocess(data_path, sample_frac, random_state)
            progress.progress(25)

            step("Training Linear SVM…", console)
            model_path = tm.train_svm_linear()
            progress.progress(60)

            step("Evaluating Linear SVM…", console)
            res = ev.evaluate_one("svm_linear", model_path)
            progress.progress(85)

            p, r, f1 = metric_triplet_from_report(res["report"]) 
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{res['accuracy']:.4f}")
            if p is not None:
                m2.metric("Precision (1)", f"{p:.4f}")
            if r is not None:
                m3.metric("Recall (1)", f"{r:.4f}")
            if f1 is not None:
                m4.metric("F1 (1)", f"{f1:.4f}")
            with st.expander("Full classification report"):
                st.json(res["report"])
            show_cm_for("svm_linear")
            download_buttons("svm_linear", res)
            progress.progress(100)
            time.sleep(0.3)
            progress.empty()

    with tab_rf:
        st.markdown("**Random Forest**")
        if st.button("Train Random Forest"):
            console.write("")
            progress.progress(0)
            step("Starting preprocessing…", console)
            meta = cached_preprocess(data_path, sample_frac, random_state)
            progress.progress(25)

            step("Training Random Forest…", console)
            model_path = tm.train_random_forest(n_estimators=200)
            progress.progress(60)

            step("Evaluating Random Forest…", console)
            res = ev.evaluate_one("random_forest", model_path)
            progress.progress(85)

            p, r, f1 = metric_triplet_from_report(res["report"]) 
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{res['accuracy']:.4f}")
            if p is not None:
                m2.metric("Precision (1)", f"{p:.4f}")
            if r is not None:
                m3.metric("Recall (1)", f"{r:.4f}")
            if f1 is not None:
                m4.metric("F1 (1)", f"{f1:.4f}")
            with st.expander("Full classification report"):
                st.json(res["report"])
            show_cm_for("random_forest")
            download_buttons("random_forest", res)
            progress.progress(100)
            time.sleep(0.3)
            progress.empty()

    with tab_cmp:
        st.markdown("**Model Comparison**")
        rows = []
        for name, label in [("knn", "KNN"), ("svm_linear", "Linear SVM"), ("random_forest", "Random Forest")]:
            metrics_obj, _ = load_metrics(name)
            if metrics_obj is None:
                continue
            acc = metrics_obj.get("accuracy")
            
            # Extract precision, recall, and f1-score (robust to key formats)
            precision_1, recall_1, f1_1 = metric_triplet_from_report(metrics_obj)
            
            rows.append({
                "Model": label, 
                "Accuracy": acc, 
                "Precision": precision_1,
                "Recall": recall_1,
                "F1-Score": f1_1
            })
        if rows:
            df_cmp = pd.DataFrame(rows).sort_values(by="Accuracy", ascending=False)
            # Add serial numbers starting from 1
            df_cmp.insert(0, "Rank", range(1, len(df_cmp) + 1))
            st.dataframe(df_cmp, use_container_width=True)

            # ----- Insert comparison bar chart below table -----
            # Prepare data for plotting
            labels = df_cmp['Model'].tolist()
            accuracy = df_cmp['Accuracy'].tolist()
            precision = df_cmp['Precision'].tolist()
            recall = df_cmp['Recall'].tolist()
            f1 = df_cmp['F1-Score'].tolist()

            import matplotlib.pyplot as plt
            import numpy as np

            x = np.arange(len(labels))  # label locations
            width = 0.2  # width of the bars

            plt.style.use('seaborn-v0_8-darkgrid')
            fig, ax = plt.subplots(figsize=(9.5, 4.25))
            colors = ['#0F766E', '#14B8A6', '#0891B2', '#6366F1']
            rects1 = ax.bar(x - 1.5*width, accuracy, width, label='Accuracy', color=colors[0])
            rects2 = ax.bar(x - 0.5*width, precision, width, label='Precision', color=colors[1])
            rects3 = ax.bar(x + 0.5*width, recall, width, label='Recall', color=colors[2])
            rects4 = ax.bar(x + 1.5*width, f1, width, label='F1-Score', color=colors[3])

            ax.set_ylabel('Score')
            ax.set_ylim(0, 1.05)
            ax.set_title('Model Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            leg = ax.legend(frameon=True)
            leg.get_frame().set_alpha(0.9)

            for r, data in zip([rects1, rects2, rects3, rects4], [accuracy, precision, recall, f1]):
                for rect, v in zip(r, data):
                    height = rect.get_height()
                    ax.annotate(f'{v:.2f}',
                                xy=(rect.get_x() + rect.get_width() / 2, height),
                                xytext=(0, 3),  # 3 points vertical offset
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=8)

            st.pyplot(fig)
            st.caption("Grouped bar chart shows side-by-side performance across key metrics.")
            # -------------------------------------------------
        else:
            st.info("Train at least one model to see comparison.")

# ===== File Management & Status =====
st.markdown("---")
st.subheader("📁 File Management")

# Show current saved files
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**🤖 Trained Models**")
    model_files = []
    for model in ["knn", "svm_linear", "random_forest"]:
        model_path = os.path.join("models", f"{model}.joblib")
        if os.path.exists(model_path):
            size = os.path.getsize(model_path) / 1024  # KB
            model_files.append(f"✅ {model}.joblib ({size:.1f} KB)")
        else:
            model_files.append(f"❌ {model}.joblib")
    
    for file in model_files:
        st.write(file)

with col2:
    st.markdown("**📊 Metrics Files**")
    metric_files = []
    for model in ["knn", "svm_linear", "random_forest"]:
        metric_path = os.path.join("models", "metrics", f"{model}.json")
        if os.path.exists(metric_path):
            metric_files.append(f"✅ {model}.json")
        else:
            metric_files.append(f"❌ {model}.json")
    
    for file in metric_files:
        st.write(file)

with col3:
    st.markdown("**📈 Plots**")
    plot_files = []
    for model in ["knn", "svm_linear", "random_forest"]:
        plot_path = os.path.join("models", "plots", f"{model}_cm.png")
        if os.path.exists(plot_path):
            size = os.path.getsize(plot_path) / 1024  # KB
            plot_files.append(f"✅ {model}_cm.png ({size:.1f} KB)")
        else:
            plot_files.append(f"❌ {model}_cm.png")
    
    for file in plot_files:
        st.write(file)

# Download all files button
st.markdown("**💾 Download All Results**")
if st.button("📦 Download All Models & Results", use_container_width=True):
    import zipfile
    import io
    
    # Create zip file
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add models
        for model in ["knn", "svm_linear", "random_forest"]:
            model_path = os.path.join("models", f"{model}.joblib")
            if os.path.exists(model_path):
                zip_file.write(model_path, f"models/{model}.joblib")
        
        # Add metrics
        for model in ["knn", "svm_linear", "random_forest"]:
            metric_path = os.path.join("models", "metrics", f"{model}.json")
            if os.path.exists(metric_path):
                zip_file.write(metric_path, f"models/metrics/{model}.json")
        
        # Add plots
        for model in ["knn", "svm_linear", "random_forest"]:
            plot_path = os.path.join("models", "plots", f"{model}_cm.png")
            if os.path.exists(plot_path):
                zip_file.write(plot_path, f"models/plots/{model}_cm.png")
        
        # Add logs
        log_path = "logs/app.log"
        if os.path.exists(log_path):
            zip_file.write(log_path, "logs/app.log")
    
    zip_buffer.seek(0)
    st.download_button(
        label="⬇️ Download Complete Results Package",
        data=zip_buffer.getvalue(),
        file_name="nids_results.zip",
        mime="application/zip"
    )

if st.button("🗑️ Clear All Results", use_container_width=True):
    import shutil
    if os.path.exists("models"):
        shutil.rmtree("models")
    if os.path.exists("logs"):
        shutil.rmtree("logs")
    st.success("All results cleared!")
    st.rerun()

st.info("💡 **File Locations:** Models → `/models`, Metrics → `/models/metrics`, Plots → `/models/plots`, Logs → `/logs/app.log`")

# ---- Footer ----
st.markdown("---")
st.caption("© Network IDS Demo • Prepared for stakeholder review • Streamlit UI")