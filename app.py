"""
app.py
======
Streamlit UI for the FactChecker platform.
Imports all backend logic from factchecker_core.py.
CSS is loaded from styles.css.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
from scipy import sparse
from streamlit.errors import StreamlitSecretNotFoundError

# ── Backend logic ──────────────────────────────────────────────────────────────
from factchecker_core import (
    load_spacy_model,
    get_demo_google_claims,
    fetch_google_claims,
    process_and_map_google_claims,
    scrape_data_by_date_range,
    evaluate_models,
    run_google_benchmark,
    generate_humorous_critique,
    lexical_features,
    syntactic_features,
    discourse_features,
    pragmatic_features,
    PRAGMATIC_WORDS,
    N_SPLITS,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FactChecker: Adaptive Fact-Checking Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load & inject CSS ──────────────────────────────────────────────────────────
_CSS_PATH = os.path.join(os.path.dirname(__file__), "styles.css")

def _inject_css(path: str):
    try:
        with open(path, "r") as fh:
            css = fh.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"styles.css not found at {path}. Using default theme.")

_inject_css(_CSS_PATH)


def _get_google_api_key() -> str | None:
    """Read API key from env first, then Streamlit secrets if available."""
    env_key = os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key

    try:
        return st.secrets.get("GOOGLE_API_KEY")
    except StreamlitSecretNotFoundError:
        return None

# ── SpaCy – load at startup ────────────────────────────────────────────────────
@st.cache_resource
def _load_nlp():
    try:
        return load_spacy_model()
    except Exception as exc:
        st.error(
            f"SpaCy model 'en_core_web_sm' not found. "
            "Add the GitHub wheel URL to requirements.txt.\n\n"
            f"Details: {exc}"
        )
        st.stop()

_load_nlp()   # eagerly load; result cached by Streamlit

# ── Session-state defaults ─────────────────────────────────────────────────────
_DEFAULTS = {
    "scraped_df":              pd.DataFrame(),
    "df_results":              pd.DataFrame(),
    "trained_models":          {},
    "trained_vectorizer":      None,
    "google_benchmark_results": pd.DataFrame(),
    "google_df":               pd.DataFrame(),
    "selected_phase_run":      "Lexical & Morphological",
    "xai_loaded_model":        None,
    "xai_loaded_vectorizer":   None,
    "xai_loaded_phase":        "Lexical & Morphological",
}
for key, val in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def _render_kpi_strip():
    """Render quick platform metrics shown at the top of pages."""
    data_count = len(st.session_state["scraped_df"]) if not st.session_state["scraped_df"].empty else 0
    model_count = len(st.session_state["trained_models"])
    benchmark_count = (
        len(st.session_state["google_benchmark_results"])
        if not st.session_state["google_benchmark_results"].empty
        else 0
    )
    api_state = "Connected" if _get_google_api_key() else "Not Configured"

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-item">
                <span class="kpi-label">Claims Collected</span>
                <span class="kpi-value">{data_count}</span>
            </div>
            <div class="kpi-item">
                <span class="kpi-label">Models Trained</span>
                <span class="kpi-value">{model_count}</span>
            </div>
            <div class="kpi-item">
                <span class="kpi-label">Benchmark Rows</span>
                <span class="kpi-value">{benchmark_count}</span>
            </div>
            <div class="kpi-item">
                <span class="kpi-label">Google API</span>
                <span class="kpi-value kpi-state">{api_state}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _feature_pills(items: list[str]):
    pills = "".join([f'<span class="feature-pill">{item}</span>' for item in items])
    st.markdown(f'<div class="pill-wrap">{pills}</div>', unsafe_allow_html=True)


def _load_model_and_vectorizer(model_path: str, vectorizer_path: str):
    """Load persisted sklearn model and TF-IDF vectorizer from disk."""
    import os
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Full path tried: {os.path.abspath(model_path)}\n"
            f"Use relative paths from the app folder or absolute paths."
        )
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            f"Vectorizer file not found: {vectorizer_path}\n"
            f"Full path tried: {os.path.abspath(vectorizer_path)}"
        )
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def _transform_claim_for_phase(claim_text: str, selected_phase: str, vectorizer):
    """Transform a single claim using the same phase logic as training/benchmarking."""
    claim_series = pd.Series([str(claim_text)])

    if selected_phase == "Lexical & Morphological":
        if vectorizer is None:
            raise ValueError("Vectorizer is required for lexical features.")
        return vectorizer.transform(claim_series.apply(lexical_features))

    if selected_phase == "Syntactic":
        if vectorizer is None:
            raise ValueError("Vectorizer is required for syntactic features.")
        return vectorizer.transform(claim_series.apply(syntactic_features))

    if selected_phase == "Discourse":
        if vectorizer is None:
            raise ValueError("Vectorizer is required for discourse features.")
        return vectorizer.transform(claim_series.apply(discourse_features))

    if selected_phase == "Pragmatic":
        return pd.DataFrame(
            claim_series.apply(pragmatic_features).tolist(),
            columns=PRAGMATIC_WORDS,
        ).values

    raise ValueError(
        "SHAP text explanation is currently supported for TF-IDF phases: "
        "Lexical & Morphological, Syntactic, or Discourse."
    )


def _predict_probability(model, X_input) -> float:
    """Return probability for class 1 (True) with safe fallback. Handles sparse input."""
    # Convert sparse to dense if needed for predict_proba (some models may struggle with sparse)
    if sparse.issparse(X_input):
        X_use = X_input.toarray()
    else:
        X_use = X_input
    
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_use)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return float(proba[0, 1])
        return float(proba.ravel()[0])

    if hasattr(model, "decision_function"):
        score = float(np.ravel(model.decision_function(X_use))[0])
        # Convert decision score to [0,1] for consistent UX.
        return float(1.0 / (1.0 + np.exp(-score)))

    pred = int(model.predict(X_use)[0])
    return float(pred)


def _unwrap_linear_estimator(model):
    """Return underlying linear estimator (works for imblearn pipeline wrappers)."""
    est = model
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        est = model.named_steps["classifier"]
    return est


def _compute_shap_contributions(linear_estimator, X_input):
    """Compute SHAP values for one sparse TF-IDF sample (converts to dense for SHAP)."""
    # Convert sparse to dense for SHAP compatibility (sparse operations can fail in SHAP)
    if sparse.issparse(X_input):
        X_dense = X_input.toarray()
    else:
        X_dense = np.asarray(X_input)
    
    n_features = X_dense.shape[1]
    # Use dense background (zeros)
    background = np.zeros((1, n_features), dtype=float)
    
    explainer = shap.LinearExplainer(linear_estimator, background)
    shap_out = explainer(X_dense)

    values = shap_out.values
    if values.ndim == 3:
        # Binary classifiers may return shape [n_samples, n_features, n_outputs].
        values = values[0, :, 1]
    elif values.ndim == 2:
        values = values[0]
    else:
        values = np.ravel(values)
    return values


def _top_word_contributions(shap_values: np.ndarray, X_input, feature_names: np.ndarray, top_n: int = 12):
    """Return top positive and negative contributing words among present tokens."""
    X_csr = X_input.tocsr() if sparse.issparse(X_input) else sparse.csr_matrix(X_input)
    active_idx = X_csr.indices
    if active_idx.size == 0:
        return pd.DataFrame(columns=["word", "impact"]), pd.DataFrame(columns=["word", "impact"])

    active_words = feature_names[active_idx]
    active_impacts = shap_values[active_idx]
    contrib_df = pd.DataFrame({"word": active_words, "impact": active_impacts})

    pos_df = contrib_df[contrib_df["impact"] > 0].sort_values("impact", ascending=False).head(top_n)
    neg_df = contrib_df[contrib_df["impact"] < 0].sort_values("impact", ascending=True).head(top_n)
    return pos_df.reset_index(drop=True), neg_df.reset_index(drop=True)


def _plot_contributions(pos_df: pd.DataFrame, neg_df: pd.DataFrame):
    """Render top positive/negative SHAP contributions as horizontal bar chart."""
    plot_df = pd.concat([
        pos_df.assign(direction="Supports True"),
        neg_df.assign(direction="Supports False"),
    ], ignore_index=True)

    if plot_df.empty:
        return None

    plot_df = plot_df.sort_values("impact")
    colors = ["#0f8fbf" if x > 0 else "#d0871f" for x in plot_df["impact"]]

    fig, ax = plt.subplots(figsize=(10, max(4, len(plot_df) * 0.35)))
    ax.barh(plot_df["word"], plot_df["impact"], color=colors, alpha=0.9)
    ax.axvline(0, color="#5d6b7b", linewidth=1)
    ax.set_xlabel("SHAP impact on prediction")
    ax.set_ylabel("Token")
    ax.set_title("Top Contributing Words")
    plt.tight_layout()
    return fig

# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════════

st.sidebar.markdown("""
<div class="sidebar-brand">
    <h2>FactChecker</h2>
    <p>Adaptive Fact-Checking Platform</p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Data Collection", "Model Training", "Benchmark Testing", "Results & Analysis"],
    key="navigation",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
data_state = "Ready" if not st.session_state["scraped_df"].empty else "No Data"
model_state = "Trained" if st.session_state["trained_models"] else "Not Trained"
bench_state = "Complete" if not st.session_state["google_benchmark_results"].empty else "Pending"
st.sidebar.markdown(
    f"""
    <div class="status-stack">
        <div class="status-row"><span>Data</span><b>{data_state}</b></div>
        <div class="status-row"><span>Models</span><b>{model_state}</b></div>
        <div class="status-row"><span>Benchmark</span><b>{bench_state}</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Actions")
if st.sidebar.button("Clear All Data", key="sidebar_clear"):
    st.session_state.clear()
    st.rerun()

with st.sidebar.expander("Feature Descriptions"):
    st.markdown("""
**Lexical & Morphological**
- Word-level analysis, lemmatization, n-grams

**Syntactic**
- POS tags, grammar structure

**Semantic**
- Sentiment polarity & subjectivity

**Discourse**
- Sentence count & discourse markers

**Pragmatic**
- Modal verbs, emphasis markers
""")

# ════════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════════

def _header(title: str, subtitle: str, variant: str = "default"):
    header_class = "main-header main-header-light" if variant == "light" else "main-header"
    st.markdown(f"""
    <div class="{header_class}">
        <h1>{title}</h1>
        <h3>{subtitle}</h3>
    </div>
    """, unsafe_allow_html=True)


def _card_open():
    st.markdown('<div class="card">', unsafe_allow_html=True)


def _card_close():
    st.markdown('</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════

if page == "Dashboard":
    _header(
        "FactChecker Dashboard",
        "Adaptive Fact-Checking and Misinformation Detection",
        variant="light",
    )
    _render_kpi_strip()

    st.markdown(
        """
        <div class="focus-banner">
            <span class="focus-title">Mission Focus</span>
            <p>Detect misinformation faster by combining linguistic signals, balanced model training, and live benchmark testing in one control center.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _feature_pills([
        "Cross-Validated Training",
        "Live Fact-Check Benchmark",
        "Explainable NLP Phases",
        "Exportable Results",
    ])

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="card feature-card">
            <h3>Data Pipeline</h3>
            <p>High-integrity claim ingestion from Politifact archives with date-scoped scraping.</p>
            <ul>
                <li>Smart date-window extraction</li>
                <li>Rapid preview and validation</li>
                <li>Label distribution visibility</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card feature-card">
            <h3>Model Lab</h3>
            <p>Run comparative machine learning experiments with controlled evaluation.</p>
            <ul>
                <li>Five language-analysis phases</li>
                <li>Four baseline + advanced models</li>
                <li>K-Fold + SMOTE reliability</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="card feature-card">
            <h3>Reality Check</h3>
            <p>Validate your trained models against real or demo fact-check data streams.</p>
            <ul>
                <li>Google API or offline demo mode</li>
                <li>Ground-truth label mapping</li>
                <li>Training vs benchmark delta view</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.header("Launch Sequence")
    g1, g2 = st.columns(2)

    with g1:
        st.markdown("""
        <div class="card timeline-card">
        <h3>Workflow Roadmap</h3>
        <ol>
            <li><strong>Collect</strong>: build your claim dataset using date filters</li>
            <li><strong>Train</strong>: compare model families under a selected NLP phase</li>
            <li><strong>Benchmark</strong>: stress-test models on external claims</li>
            <li><strong>Decide</strong>: inspect trade-offs and champion model metrics</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)

    with g2:
        _card_open()
        st.subheader("Current Status")
        if not st.session_state["scraped_df"].empty:
            st.success(f"Data: {len(st.session_state['scraped_df'])} claims loaded")
        else:
            st.warning("Data: No data collected yet")
        if st.session_state["trained_models"]:
            st.success(f"Models: {len(st.session_state['trained_models'])} models trained")
        else:
            st.warning("Models: No models trained yet")
        if not st.session_state["google_benchmark_results"].empty:
            st.success("Benchmark: Testing complete")
        else:
            st.info("Benchmark: Ready for testing")
        _card_close()


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: DATA COLLECTION
# ════════════════════════════════════════════════════════════════════════════════

elif page == "Data Collection":
    _header("Data Collection", "Gather Training Data from Politifact Archives")
    _render_kpi_strip()

    col1, col2 = st.columns([2, 1])

    with col1:
        _card_open()
        st.subheader("Politifact Archive Scraper")

        min_date = pd.to_datetime("2007-01-01")
        max_date = pd.to_datetime("today").normalize()

        dc1, dc2 = st.columns(2)
        with dc1:
            start_date = st.date_input(
                "Start Date", min_value=min_date, max_value=max_date,
                value=pd.to_datetime("2023-01-01"),
            )
        with dc2:
            end_date = st.date_input(
                "End Date", min_value=min_date, max_value=max_date, value=max_date
            )

        if st.button("Scrape Politifact Data", key="scrape_btn", use_container_width=True):
            if start_date > end_date:
                st.error("Start date must be before end date.")
            else:
                status_ph = st.empty()
                with st.spinner("Scraping political claims…"):
                    scraped_df = scrape_data_by_date_range(
                        pd.to_datetime(start_date),
                        pd.to_datetime(end_date),
                        progress_callback=status_ph.text,
                    )
                if not scraped_df.empty:
                    st.session_state["scraped_df"] = scraped_df
                    st.markdown(
                        f'<div class="success-box">Successfully scraped {len(scraped_df)} claims!</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("No data found. Try adjusting the date range.")
        _card_close()

        if not st.session_state["scraped_df"].empty:
            _card_open()
            st.subheader("Data Preview")
            st.dataframe(st.session_state["scraped_df"].head(10), use_container_width=True)
            _card_close()

    with col2:
        _card_open()
        st.subheader("Data Statistics")
        if not st.session_state["scraped_df"].empty:
            df = st.session_state["scraped_df"]
            st.metric("Total Claims", len(df))
            st.subheader("Label Distribution")
            value_counts = df["label"].value_counts()
            for label, count in value_counts.items():
                st.write(f"**{label}**: {count}")
                st.progress(float(count) / float(len(df)))
        else:
            st.info("No data available. Scrape some data first!")
        _card_close()


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL TRAINING
# ════════════════════════════════════════════════════════════════════════════════

elif page == "Model Training":
    _header("Model Training", "Configure and Train Machine Learning Models")
    _render_kpi_strip()

    col1, col2 = st.columns([2, 1])

    with col1:
        _card_open()
        st.subheader("Training Configuration")

        if st.session_state["scraped_df"].empty:
            st.warning("Please collect data first from the Data Collection page!")
        else:
            PHASES = [
                "Lexical & Morphological",
                "Syntactic",
                "Semantic",
                "Discourse",
                "Pragmatic",
            ]
            PHASE_DESC = {
                "Lexical & Morphological": "Word-level analysis: lemmatization, stopword removal, n-grams",
                "Syntactic":              "Grammar structure: part-of-speech tags, sentence patterns",
                "Semantic":               "Meaning analysis: sentiment polarity, subjectivity scoring",
                "Discourse":              "Text structure: sentence count, discourse markers",
                "Pragmatic":              "Intent analysis: modal verbs, question marks, emphasis markers",
            }

            selected_phase = st.selectbox(
                "Feature Extraction Method:", PHASES, key="selected_phase"
            )
            st.caption(f"*{PHASE_DESC[selected_phase]}*")

            if st.button("Run Model Analysis", key="analyze_btn", use_container_width=True):
                log_ph = st.empty()
                with st.spinner(f"Training 4 models with {N_SPLITS}-Fold CV…"):
                    try:
                        df_results, trained_models, trained_vectorizer = evaluate_models(
                            st.session_state["scraped_df"],
                            selected_phase,
                            log_callback=log_ph.caption,
                        )
                        st.session_state["df_results"]         = df_results
                        st.session_state["trained_models"]     = trained_models
                        st.session_state["trained_vectorizer"] = trained_vectorizer
                        st.session_state["selected_phase_run"] = selected_phase
                        st.markdown(
                            '<div class="success-box">Analysis complete! '
                            'See Results & Analysis page.</div>',
                            unsafe_allow_html=True,
                        )
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")
        _card_close()

    with col2:
        _card_open()
        st.subheader("Model Information")
        _feature_pills([
            "Naive Bayes",
            "Decision Tree",
            "Logistic Regression",
            "SVM",
        ])
        st.markdown("""
**Available Models:**
- Naive Bayes
- Decision Tree
- Logistic Regression
- SVM

**Training Features:**
- 5-Fold Cross Validation
- SMOTE for class imbalance
- Multiple NLP phases
- Performance metrics
""")
        if st.session_state["trained_models"]:
            st.success(f"{len(st.session_state['trained_models'])} models trained")
            st.info(f"Last phase: {st.session_state.get('selected_phase_run', 'N/A')}")
        _card_close()


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: BENCHMARK TESTING
# ════════════════════════════════════════════════════════════════════════════════

elif page == "Benchmark Testing":
    _header("Benchmark Testing", "Validate Models with Real-World Fact Check Data")
    _render_kpi_strip()

    _card_open()
    st.subheader("Fact Check Benchmark")

    mc1, mc2 = st.columns(2)
    with mc1:
        use_demo = st.checkbox(
            "Use Demo Data (no API key needed)",
            value=True,
            help="Use built-in sample claims instead of live API",
        )
    with mc2:
        google_api_key = _get_google_api_key()
        if not use_demo:
            if not google_api_key:
                st.error("API Key not found in secrets.toml")
                st.info("Switch to Demo Mode or add GOOGLE_API_KEY to .streamlit/secrets.toml")
                st.code('GOOGLE_API_KEY = "your_google_fact_check_api_key"', language="toml")
            else:
                st.success("✅ API Key found!")

    bc1, bc2, bc3 = st.columns([2, 2, 1])

    with bc1:
        num_claims = st.slider(
            "Number of test claims:", min_value=5, max_value=50, value=10, step=5
        )

    with bc2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Run Benchmark Test", key="benchmark_btn", use_container_width=True):
            if not st.session_state.get("trained_models"):
                st.error("Please train models first in the Model Training page!")
            else:
                log_ph = st.empty()
                with st.spinner("Loading fact-check data…"):
                    if use_demo:
                        api_results = get_demo_google_claims()
                        source_label = "Demo Data"
                        st.success("✅ Demo data loaded successfully!")
                    else:
                        api_key = _get_google_api_key()
                        if not api_key:
                            st.error("API key missing. Add GOOGLE_API_KEY to .streamlit/secrets.toml")
                            st.stop()
                        try:
                            api_results = fetch_google_claims(
                                api_key, num_claims, progress_callback=log_ph.text
                            )
                        except Exception as exc:
                            st.error(f"Google API fetch failed: {exc}")
                            api_results = []
                        source_label = "Google Fact Check API"
                        if api_results:
                            st.success(f"✅ Fetched {len(api_results)} claims from Google API!")

                    st.caption(f"Data source: {source_label}")

                    google_df, stats = process_and_map_google_claims(api_results)
                    st.info(
                        f"Processed {stats.get('total', 0)} claims: "
                        f"{stats.get('true', 0)} True, "
                        f"{stats.get('false', 0)} False, "
                        f"{stats.get('discarded', 0)} ambiguous (discarded)"
                    )

                    if not google_df.empty:
                        try:
                            benchmark_df = run_google_benchmark(
                                google_df,
                                st.session_state["trained_models"],
                                st.session_state["trained_vectorizer"],
                                st.session_state["selected_phase_run"],
                            )
                            st.session_state["google_benchmark_results"] = benchmark_df
                            st.session_state["google_df"] = google_df

                            # Persist benchmark artifacts for reproducibility.
                            google_df.to_csv("google_claims_processed.csv", index=False)
                            benchmark_df.to_csv("google_benchmark_results.csv", index=False)

                            st.markdown(
                                f'<div class="success-box">✅ Benchmark complete! '
                                f'Tested on {len(google_df)} claims.</div>',
                                unsafe_allow_html=True,
                            )
                            st.caption(
                                "Saved: google_claims_processed.csv and "
                                "google_benchmark_results.csv"
                            )
                        except Exception as exc:
                            st.error(f"Benchmark failed: {exc}")
                    else:
                        st.warning("No claims were processed. Try different parameters.")

    with bc3:
        st.markdown("<br>", unsafe_allow_html=True)
        st.caption("Tests models against fact-check data")

    if not st.session_state["google_benchmark_results"].empty:
        st.subheader("Benchmark Results Preview")
        st.dataframe(st.session_state["google_benchmark_results"], use_container_width=True)

    _card_close()


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: RESULTS & ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════

elif page == "Results & Analysis":
    _header("Results & Analysis", "Comprehensive Performance Metrics and Insights")
    _render_kpi_strip()

    if st.session_state["df_results"].empty:
        st.warning("No results available. Please train models first in the Model Training page!")
    else:
        df_results = st.session_state["df_results"]

        # ── Metric cards ──────────────────────────────────────────────────────
        st.header("Model Performance Results")
        metric_cols = st.columns(4)
        for i, (_, row) in enumerate(df_results.iterrows()):
            with metric_cols[i]:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{row['Model']}</h3>
                    <h2>{row['Accuracy']:.1f}%</h2>
                    <p>F1: {row['F1-Score']:.3f} | Time: {row['Training Time (s)']}s</p>
                </div>
                """, unsafe_allow_html=True)

        # ── Charts ────────────────────────────────────────────────────────────
        st.markdown("---")
        viz1, viz2 = st.columns(2)

        with viz1:
            st.subheader("Performance Metrics")
            chart_metric = st.selectbox(
                "Select metric to visualise:",
                ["Accuracy", "F1-Score", "Precision", "Recall",
                 "Training Time (s)", "Inference Latency (ms)"],
                key="chart_metric",
            )
            st.bar_chart(df_results[["Model", chart_metric]].set_index("Model"))

        with viz2:
            st.subheader("Speed vs Accuracy Trade-off")
            fig, ax = plt.subplots(figsize=(8, 6))
            colors = ["#00a8e1", "#00c8ff", "#1a8cd8", "#2d9cdb"]
            for i, (_, row) in enumerate(df_results.iterrows()):
                ax.scatter(
                    row["Inference Latency (ms)"], row["Accuracy"],
                    s=200, alpha=0.7, color=colors[i], label=row["Model"],
                )
                ax.annotate(
                    row["Model"],
                    (row["Inference Latency (ms)"] + 5, row["Accuracy"]),
                    fontsize=9, alpha=0.8,
                )
            ax.set_xlabel("Inference Latency (ms)")
            ax.set_ylabel("Accuracy (%)")
            ax.set_title("Model Performance: Speed vs Accuracy")
            ax.grid(True, alpha=0.3)
            ax.legend()
            st.pyplot(fig)

        # ── Google benchmark comparison ────────────────────────────────────────
        if not st.session_state["google_benchmark_results"].empty:
            st.markdown("---")
            st.header("Fact Check Benchmark Results")
            g_results = st.session_state["google_benchmark_results"]

            st.subheader("Performance Comparison (Benchmark vs Training)")
            comp_cols = st.columns(4)
            for idx, (_, row) in enumerate(g_results.iterrows()):
                model_name    = row["Model"]
                g_acc         = row["Accuracy"]
                pt_row        = df_results[df_results["Model"] == model_name]
                delta         = (g_acc - pt_row["Accuracy"].values[0]) if not pt_row.empty else None
                with comp_cols[idx]:
                    if delta is not None:
                        st.metric(
                            label=model_name,
                            value=f"{g_acc:.1f}%",
                            delta=f"{delta:+.1f}%",
                            delta_color="normal" if delta >= 0 else "inverse",
                        )
                    else:
                        st.metric(label=model_name, value=f"{g_acc:.1f}%")

        # ── Humorous critique ─────────────────────────────────────────────────
        st.markdown("---")
        st.header("Model Performance Review")
        cr1, cr2 = st.columns([2, 1])

        with cr1:
            _card_open()
            critique_text = generate_humorous_critique(
                df_results, st.session_state["selected_phase_run"]
            )
            st.markdown(critique_text)
            _card_close()

        with cr2:
            _card_open()
            st.subheader("Winner's Circle")
            best = df_results.loc[df_results["F1-Score"].idxmax()]
            st.markdown(f"""
**Champion Model:**
**{best['Model']}**

**Performance:**
{best['Accuracy']:.1f}% Accuracy
{best['F1-Score']:.3f} F1-Score
{best['Inference Latency (ms)']}ms Inference

**Feature Set:**
{st.session_state['selected_phase_run']}
""")
            _card_close()

        st.markdown("---")
        st.header("Explain Individual Prediction (SHAP)")
        st.caption("Explain how top words drive True/False predictions for a single claim.")

        source = st.radio(
            "Model Source",
            ["Use Trained Session Model", "Load Joblib Files"],
            horizontal=True,
            key="xai_source",
        )

        active_model = None
        active_vectorizer = None
        active_phase = st.session_state.get("selected_phase_run", "Lexical & Morphological")

        if source == "Use Trained Session Model":
            trained_models = st.session_state.get("trained_models", {})
            candidate_models = [
                name for name in ["Logistic Regression", "SVM"]
                if trained_models.get(name) is not None
            ]

            if not candidate_models:
                st.warning("Train Logistic Regression or SVM first in Model Training.")
            elif st.session_state.get("trained_vectorizer") is None:
                st.warning(
                    "Current phase does not use TF-IDF vectorizer. "
                    "Run training with Lexical, Syntactic, or Discourse phase for SHAP text explanation."
                )
            else:
                selected_model_name = st.selectbox(
                    "Choose model",
                    candidate_models,
                    key="xai_model_choice",
                )
                active_model = trained_models[selected_model_name]
                active_vectorizer = st.session_state["trained_vectorizer"]
                active_phase = st.session_state.get("selected_phase_run", active_phase)

        else:
            st.info(
                "**Load Pre-trained Models** \n\n"
                "Use this section if you have previously saved trained models as joblib files. "
                "If you just want to explain models trained in this session, use the option above instead. \n\n"
                "**To save models from training:**\n"
                "```python\n"
                "import joblib\n"
                "joblib.dump(model, 'model.joblib')\n"
                "joblib.dump(vectorizer, 'vectorizer.joblib')\n"
                "```"
            )

            c1, c2 = st.columns(2)
            with c1:
                model_path = st.text_input(
                    "Model .joblib file path",
                    value="",
                    placeholder="e.g., ./model.joblib or /path/to/model.joblib",
                    key="xai_model_path",
                )
            with c2:
                vectorizer_path = st.text_input(
                    "Vectorizer .joblib file path",
                    value="",
                    placeholder="e.g., ./vectorizer.joblib or /path/to/vectorizer.joblib",
                    key="xai_vectorizer_path",
                )

            active_phase = st.selectbox(
                "Feature phase used during model training",
                ["Lexical & Morphological", "Syntactic", "Discourse"],
                key="xai_loaded_phase_choice",
            )

            if st.button("Load Artifacts", key="xai_load_artifacts", use_container_width=True):
                if not model_path.strip() or not vectorizer_path.strip():
                    st.error("❌ Please enter both model and vectorizer file paths.")
                else:
                    try:
                        loaded_model, loaded_vectorizer = _load_model_and_vectorizer(model_path, vectorizer_path)
                        st.session_state["xai_loaded_model"] = loaded_model
                        st.session_state["xai_loaded_vectorizer"] = loaded_vectorizer
                        st.session_state["xai_loaded_phase"] = active_phase
                        st.success("✅ Model and vectorizer loaded successfully!")
                    except FileNotFoundError as exc:
                        st.error(f"**File Not Found:**\n{exc}")
                    except Exception as exc:
                        st.error(f"**Load Error:** {str(exc)[:300]}")

            active_model = st.session_state.get("xai_loaded_model")
            active_vectorizer = st.session_state.get("xai_loaded_vectorizer")
            active_phase = st.session_state.get("xai_loaded_phase", active_phase)

        claim_text = st.text_area(
            "Enter a claim to explain",
            value="The government secretly manipulates election results using hidden software.",
            height=90,
            key="xai_claim_input",
        )

        if st.button("Explain Prediction", key="xai_explain_btn", use_container_width=True):
            if not claim_text.strip():
                st.warning("Please enter a claim.")
            elif active_model is None or active_vectorizer is None:
                st.warning("Load or train a compatible model/vectorizer first.")
            else:
                try:
                    X_claim = _transform_claim_for_phase(claim_text, active_phase, active_vectorizer)
                    y_pred = int(active_model.predict(X_claim)[0])
                    prob_true = _predict_probability(active_model, X_claim)

                    pred_label = "True" if y_pred == 1 else "False"
                    st.write(f"**Prediction:** {pred_label}")
                    st.write(f"**Probability (True):** {prob_true:.3f}")

                    linear_estimator = _unwrap_linear_estimator(active_model)
                    if not hasattr(linear_estimator, "coef_"):
                        st.warning(
                            "Selected model is not linear/coefficient-based. "
                            "Use Logistic Regression or linear SVM for SHAP word-level explanation."
                        )
                    else:
                        shap_values = _compute_shap_contributions(linear_estimator, X_claim)
                        feature_names = np.array(active_vectorizer.get_feature_names_out())
                        pos_df, neg_df = _top_word_contributions(shap_values, X_claim, feature_names)

                        p1, p2 = st.columns(2)
                        with p1:
                            st.subheader("Top Words Supporting True")
                            st.dataframe(pos_df, use_container_width=True)
                        with p2:
                            st.subheader("Top Words Supporting False")
                            st.dataframe(neg_df, use_container_width=True)

                        fig = _plot_contributions(pos_df, neg_df)
                        if fig is not None:
                            st.pyplot(fig)
                        else:
                            st.info("No active TF-IDF tokens found in this claim after preprocessing.")

                except Exception as exc:
                    st.error(f"Explanation failed: {exc}")

# ════════════════════════════════════════════════════════════════════════════════
# FOOTER
# ════════════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown("""
<div class="footer">
    <p class="footer-text">Made with <span class="footer-heart">❤️</span> by Abhishek</p>
</div>
""", unsafe_allow_html=True)
