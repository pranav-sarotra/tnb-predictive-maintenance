# ============================================================================
# TNB Transformer Predictive Maintenance — Streamlit Prototype
# ============================================================================
# Dataset: Smart Grid Monitoring Dataset (Kaggle - Ziya, 2024)
# Columns: Timestamp, Voltage(V), Current(A), Power Usage(kW), 
#           Frequency(Hz), Fault Indicator, FFT_1, FFT_2, FFT_3, FFT_4
# ============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score, accuracy_score,
    precision_score, recall_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────
st.set_page_config(
    page_title="TNB Transformer Predictive Maintenance",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ TNB Transformer Predictive Maintenance Dashboard")
st.markdown(
    "**Theme B: Predictive Maintenance & Asset Failure — "
    "Transformer Failure Prediction**"
)
st.markdown("---")

# ──────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────
@st.cache_data
def load_data():
    """Load the Smart Grid Monitoring Dataset."""
    df = pd.read_csv("smart_grid_monitoring.csv")
    
    # Standardise column names (remove spaces, special chars)
    df.columns = df.columns.str.strip()
    
    # Parse timestamp
    if 'Timestamp' in df.columns:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df = df.sort_values('Timestamp').reset_index(drop=True)
    
    return df

try:
    df_raw = load_data()
    st.success(
        f"Dataset loaded: **{df_raw.shape[0]:,}** rows × "
        f"**{df_raw.shape[1]}** columns  |  "
        f"Time range: {df_raw['Timestamp'].min()} → {df_raw['Timestamp'].max()}"
    )
except FileNotFoundError:
    st.error(
        "Dataset file not found. Place **smart_grid_monitoring.csv** "
        "in the same directory as this script."
    )
    st.stop()

# ──────────────────────────────────────────
# COLUMN NAME MAPPING (handle variations)
# ──────────────────────────────────────────
# Map possible column names to standardised names
COL_MAP = {}
for c in df_raw.columns:
    cl = c.lower().strip()
    if 'voltage' in cl:
        COL_MAP['voltage'] = c
    elif 'current' in cl and 'fft' not in cl:
        COL_MAP['current'] = c
    elif 'power' in cl:
        COL_MAP['power'] = c
    elif 'frequency' in cl or 'freq' in cl:
        COL_MAP['frequency'] = c
    elif 'fault' in cl:
        COL_MAP['fault'] = c
    elif 'fft_1' in cl or 'fft1' in cl:
        COL_MAP['fft1'] = c
    elif 'fft_2' in cl or 'fft2' in cl:
        COL_MAP['fft2'] = c
    elif 'fft_3' in cl or 'fft3' in cl:
        COL_MAP['fft3'] = c
    elif 'fft_4' in cl or 'fft4' in cl:
        COL_MAP['fft4'] = c

VOLTAGE = COL_MAP.get('voltage', 'Voltage (V)')
CURRENT = COL_MAP.get('current', 'Current (A)')
POWER   = COL_MAP.get('power', 'Power Usage (kW)')
FREQ    = COL_MAP.get('frequency', 'Frequency (Hz)')
FAULT   = COL_MAP.get('fault', 'Fault Indicator')
FFT1    = COL_MAP.get('fft1', 'FFT_1')
FFT2    = COL_MAP.get('fft2', 'FFT_2')
FFT3    = COL_MAP.get('fft3', 'FFT_3')
FFT4    = COL_MAP.get('fft4', 'FFT_4')

FAULT_LABELS = {0: 'No Fault', 1: 'Short Circuit', 2: 'Overload'}

# ──────────────────────────────────────────
# FEATURE ENGINEERING FUNCTION
# ──────────────────────────────────────────
@st.cache_data
def engineer_features(df):
    """Create engineered features from raw sensor readings."""
    fe = df.copy()
    
    # --- Time-based features ---
    fe['Hour'] = fe['Timestamp'].dt.hour
    fe['DayOfWeek'] = fe['Timestamp'].dt.dayofweek
    fe['IsWeekend'] = (fe['DayOfWeek'] >= 5).astype(int)
    
    # --- Rolling statistics (window = 6 hours) ---
    window = 6
    fe['Voltage_RollingMean'] = fe[VOLTAGE].rolling(window=window, min_periods=1).mean()
    fe['Voltage_RollingStd']  = fe[VOLTAGE].rolling(window=window, min_periods=1).std().fillna(0)
    fe['Current_RollingMean'] = fe[CURRENT].rolling(window=window, min_periods=1).mean()
    fe['Current_RollingStd']  = fe[CURRENT].rolling(window=window, min_periods=1).std().fillna(0)
    fe['Power_RollingMean']   = fe[POWER].rolling(window=window, min_periods=1).mean()
    fe['Power_RollingStd']    = fe[POWER].rolling(window=window, min_periods=1).std().fillna(0)
    fe['Freq_RollingMean']    = fe[FREQ].rolling(window=window, min_periods=1).mean()
    fe['Freq_RollingStd']     = fe[FREQ].rolling(window=window, min_periods=1).std().fillna(0)
    
    # --- Rate of change (difference from previous reading) ---
    fe['Voltage_Diff'] = fe[VOLTAGE].diff().fillna(0)
    fe['Current_Diff'] = fe[CURRENT].diff().fillna(0)
    fe['Power_Diff']   = fe[POWER].diff().fillna(0)
    fe['Freq_Diff']    = fe[FREQ].diff().fillna(0)
    
    # --- Interaction features ---
    fe['Voltage_Current_Ratio'] = fe[VOLTAGE] / (fe[CURRENT] + 1e-6)
    fe['Power_Freq_Interaction'] = fe[POWER] * fe[FREQ]
    
    # --- Deviation from nominal (Malaysia: 230V, 50Hz) ---
    fe['Voltage_DevFromNominal'] = abs(fe[VOLTAGE] - 230)
    fe['Freq_DevFrom50Hz']       = abs(fe[FREQ] - 50)
    
    # --- FFT aggregated features ---
    fe['FFT_Mean'] = fe[[FFT1, FFT2, FFT3, FFT4]].mean(axis=1)
    fe['FFT_Std']  = fe[[FFT1, FFT2, FFT3, FFT4]].std(axis=1)
    fe['FFT_Max']  = fe[[FFT1, FFT2, FFT3, FFT4]].max(axis=1)
    
    # --- Binary fault label (for binary classification view) ---
    fe['FaultBinary'] = (fe[FAULT] > 0).astype(int)
    
    return fe

df_eng = engineer_features(df_raw)

# ──────────────────────────────────────────
# SIDEBAR NAVIGATION
# ──────────────────────────────────────────
st.sidebar.title("🔌 Navigation")
page = st.sidebar.radio(
    "Select a page:",
    [
        "1. Data Exploration",
        "2. Feature Engineering",
        "3. Model Training & Evaluation",
        "4. Risk Scoring Dashboard",
        "5. Alert System"
    ]
)

# ══════════════════════════════════════════
# PAGE 1: DATA EXPLORATION
# ══════════════════════════════════════════
if page == "1. Data Exploration":
    st.header("📊 Data Exploration")
    
    # --- 1.1 Dataset Preview ---
    st.subheader("1.1 Dataset Preview")
    st.dataframe(df_raw.head(15), use_container_width=True)
    
    # --- 1.2 Summary Metrics ---
    st.subheader("1.2 Dataset Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{df_raw.shape[0]:,}")
    c2.metric("Features", f"{df_raw.shape[1]}")
    c3.metric("Missing Values", f"{df_raw.isnull().sum().sum():,}")
    c4.metric("Time Span (Days)",
              f"{(df_raw['Timestamp'].max() - df_raw['Timestamp'].min()).days}")
    
    # --- 1.3 Column Info ---
    st.subheader("1.3 Column Information")
    col_info = pd.DataFrame({
        'Column': df_raw.columns,
        'Data Type': [str(d) for d in df_raw.dtypes.values],
        'Non-Null': df_raw.notnull().sum().values,
        'Missing (%)': (df_raw.isnull().sum().values / len(df_raw) * 100).round(2),
        'Sample Value': [str(df_raw[c].iloc[0]) for c in df_raw.columns]
    })
    st.dataframe(col_info, use_container_width=True)
    
    # --- 1.4 Statistical Summary ---
    st.subheader("1.4 Descriptive Statistics")
    st.dataframe(df_raw.describe().round(4), use_container_width=True)
    
    # --- 1.5 Fault Indicator Distribution ---
    st.subheader("1.5 Fault Indicator Distribution (Target Variable)")
    
    fault_counts = df_raw[FAULT].value_counts().sort_index()
    fault_pct    = (fault_counts / len(df_raw) * 100).round(2)
    
    col_l, col_r = st.columns(2)
    
    with col_l:
        fault_summary = pd.DataFrame({
            'Fault Code': fault_counts.index,
            'Label': [FAULT_LABELS.get(i, f'Class {i}') for i in fault_counts.index],
            'Count': fault_counts.values,
            'Percentage (%)': fault_pct.values
        })
        st.dataframe(fault_summary, use_container_width=True)
    
    with col_r:
        fig_fault, ax_fault = plt.subplots(figsize=(6, 4))
        colors = ['#2ecc71', '#e74c3c', '#e67e22']
        bars = ax_fault.bar(
            [FAULT_LABELS.get(i, str(i)) for i in fault_counts.index],
            fault_counts.values,
            color=colors[:len(fault_counts)]
        )
        ax_fault.set_xlabel('Fault Type')
        ax_fault.set_ylabel('Count')
        ax_fault.set_title('Distribution of Fault Indicator')
        for bar, count in zip(bars, fault_counts.values):
            ax_fault.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                         f'{count:,}', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        st.pyplot(fig_fault)
    
    # --- 1.6 Time Series Visualisation ---
    st.subheader("1.6 Sensor Readings Over Time")
    sensor_col = st.selectbox(
        "Select sensor to plot:",
        [VOLTAGE, CURRENT, POWER, FREQ]
    )
    
    # Sample for performance (plot every Nth point)
    n_points = min(5000, len(df_raw))
    sample_idx = np.linspace(0, len(df_raw)-1, n_points, dtype=int)
    df_sample = df_raw.iloc[sample_idx]
    
    fig_ts, ax_ts = plt.subplots(figsize=(14, 4))
    
    # Colour by fault indicator
    for fault_val in sorted(df_sample[FAULT].unique()):
        mask = df_sample[FAULT] == fault_val
        label = FAULT_LABELS.get(fault_val, str(fault_val))
        ax_ts.scatter(
            df_sample.loc[mask, 'Timestamp'],
            df_sample.loc[mask, sensor_col],
            s=2, alpha=0.5, label=label
        )
    
    ax_ts.set_xlabel('Timestamp')
    ax_ts.set_ylabel(sensor_col)
    ax_ts.set_title(f'{sensor_col} Over Time (coloured by Fault Type)')
    ax_ts.legend(markerscale=5)
    plt.tight_layout()
    st.pyplot(fig_ts)
    
    # --- 1.7 Correlation Matrix ---
    st.subheader("1.7 Correlation Matrix")
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
    corr = df_raw[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                ax=ax_corr, square=True, linewidths=0.5,
                cbar_kws={'shrink': 0.8})
    ax_corr.set_title('Feature Correlation Matrix')
    plt.tight_layout()
    st.pyplot(fig_corr)
    
    # --- 1.8 Pairwise Distribution by Fault Type ---
    st.subheader("1.8 Sensor Distribution by Fault Type")
    
    fig_box, axes_box = plt.subplots(1, 4, figsize=(16, 4))
    sensors = [VOLTAGE, CURRENT, POWER, FREQ]
    
    for i, sensor in enumerate(sensors):
        df_raw.boxplot(column=sensor, by=FAULT, ax=axes_box[i])
        axes_box[i].set_title(sensor)
        axes_box[i].set_xlabel('Fault Indicator')
    
    plt.suptitle('Sensor Readings by Fault Type', y=1.02, fontsize=14)
    plt.tight_layout()
    st.pyplot(fig_box)


# ══════════════════════════════════════════
# PAGE 2: FEATURE ENGINEERING
# ══════════════════════════════════════════
elif page == "2. Feature Engineering":
    st.header("🔧 Feature Engineering")
    
    st.markdown("""
    Raw sensor readings are transformed into meaningful features that capture 
    degradation patterns, operational stress, and signal anomalies relevant 
    to transformer fault prediction.
    """)
    
    # --- 2.1 Engineered Features Table ---
    st.subheader("2.1 Engineered Features Summary")
    
    feature_table = pd.DataFrame({
        'Feature': [
            'Hour', 'DayOfWeek', 'IsWeekend',
            'Voltage_RollingMean (6h)', 'Voltage_RollingStd (6h)',
            'Current_RollingMean (6h)', 'Current_RollingStd (6h)',
            'Power_RollingMean (6h)', 'Power_RollingStd (6h)',
            'Freq_RollingMean (6h)', 'Freq_RollingStd (6h)',
            'Voltage_Diff', 'Current_Diff', 'Power_Diff', 'Freq_Diff',
            'Voltage_Current_Ratio', 'Power_Freq_Interaction',
            'Voltage_DevFromNominal', 'Freq_DevFrom50Hz',
            'FFT_Mean', 'FFT_Std', 'FFT_Max',
            'FaultBinary'
        ],
        'Category': [
            'Temporal', 'Temporal', 'Temporal',
            'Rolling Stats', 'Rolling Stats',
            'Rolling Stats', 'Rolling Stats',
            'Rolling Stats', 'Rolling Stats',
            'Rolling Stats', 'Rolling Stats',
            'Rate of Change', 'Rate of Change', 'Rate of Change', 'Rate of Change',
            'Interaction', 'Interaction',
            'Domain Knowledge', 'Domain Knowledge',
            'FFT Aggregate', 'FFT Aggregate', 'FFT Aggregate',
            'Target (derived)'
        ],
        'Rationale': [
            'Load patterns vary by hour (peak vs off-peak)',
            'Weekday/weekend affects industrial load profiles',
            'Binary weekend flag for simpler modelling',
            'Smoothed voltage trend — sustained deviation = stress',
            'Voltage volatility — instability precedes faults',
            'Smoothed current — sustained high load = overheating risk',
            'Current volatility — fluctuating load stresses insulation',
            'Smoothed power — tracks thermal loading on transformer',
            'Power volatility — erratic load patterns increase wear',
            'Smoothed frequency — grid instability indicator',
            'Frequency volatility — supply instability around transformer',
            'Sudden voltage change may indicate switching events or faults',
            'Rapid current change suggests load surges',
            'Power ramp rate — fast changes stress windings',
            'Frequency deviations may precede grid disturbances',
            'Impedance proxy — shifts indicate winding degradation',
            'Combined electrical-frequency stress indicator',
            'Distance from nominal 230V — Malaysia standard',
            'Distance from nominal 50Hz — frequency stability',
            'Average FFT magnitude — overall harmonic content',
            'FFT spread — diverse harmonics suggest distortion',
            'Peak FFT component — dominant harmonic magnitude',
            'Binary: 0 = No Fault, 1 = Any Fault (Short Circuit or Overload)'
        ]
    })
    st.dataframe(feature_table, use_container_width=True)
    
    # --- 2.2 Engineered Data Preview ---
    st.subheader("2.2 Engineered Dataset Preview")
    display_cols = [
        'Timestamp', VOLTAGE, CURRENT, POWER, FREQ, FAULT,
        'Hour', 'Voltage_RollingMean', 'Voltage_RollingStd',
        'Current_RollingMean', 'Voltage_Diff', 'Current_Diff',
        'Voltage_Current_Ratio', 'Voltage_DevFromNominal',
        'Freq_DevFrom50Hz', 'FFT_Mean', 'FFT_Std', 'FaultBinary'
    ]
    available = [c for c in display_cols if c in df_eng.columns]
    st.dataframe(df_eng[available].head(15), use_container_width=True)
    
    # --- 2.3 Feature Statistics ---
    st.subheader("2.3 Engineered Feature Statistics")
    eng_only = [c for c in df_eng.columns if c not in df_raw.columns and c != 'FaultBinary']
    if eng_only:
        st.dataframe(df_eng[eng_only].describe().round(4), use_container_width=True)
    
    # --- 2.4 Feature Correlation with Fault ---
    st.subheader("2.4 Feature Correlation with Fault Indicator")
    numeric_eng = df_eng.select_dtypes(include=[np.number]).columns.tolist()
    if FAULT in numeric_eng:
        corr_with_fault = df_eng[numeric_eng].corr()[FAULT].drop(FAULT).sort_values(
            key=abs, ascending=False
        ).head(15)
        
        fig_corrf, ax_corrf = plt.subplots(figsize=(10, 6))
        colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in corr_with_fault.values]
        corr_with_fault.plot(kind='barh', ax=ax_corrf, color=colors)
        ax_corrf.set_xlabel('Pearson Correlation with Fault Indicator')
        ax_corrf.set_title('Top 15 Features Correlated with Fault')
        ax_corrf.axvline(x=0, color='black', linewidth=0.5)
        plt.tight_layout()
        st.pyplot(fig_corrf)


# ══════════════════════════════════════════
# PAGE 3: MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════
elif page == "3. Model Training & Evaluation":
    st.header("🤖 Model Training & Evaluation")
    
    # --- Classification mode selection ---
    mode = st.radio(
        "Select classification mode:",
        ["Binary (Fault vs No Fault)", "Multiclass (No Fault / Short Circuit / Overload)"],
        horizontal=True
    )
    
    is_binary = mode.startswith("Binary")
    
    # --- Prepare features ---
    st.subheader("3.1 Data Preparation")
    
    feature_cols = [
        VOLTAGE, CURRENT, POWER, FREQ,
        FFT1, FFT2, FFT3, FFT4,
        'Hour', 'DayOfWeek', 'IsWeekend',
        'Voltage_RollingMean', 'Voltage_RollingStd',
        'Current_RollingMean', 'Current_RollingStd',
        'Power_RollingMean', 'Power_RollingStd',
        'Freq_RollingMean', 'Freq_RollingStd',
        'Voltage_Diff', 'Current_Diff', 'Power_Diff', 'Freq_Diff',
        'Voltage_Current_Ratio', 'Power_Freq_Interaction',
        'Voltage_DevFromNominal', 'Freq_DevFrom50Hz',
        'FFT_Mean', 'FFT_Std', 'FFT_Max'
    ]
    feature_cols = [c for c in feature_cols if c in df_eng.columns]
    
    X = df_eng[feature_cols].copy()
    
    if is_binary:
        y = df_eng['FaultBinary'].copy()
        target_names = ['No Fault', 'Fault']
    else:
        y = df_eng[FAULT].copy()
        target_names = ['No Fault', 'Short Circuit', 'Overload']
    
    # Handle any remaining NaN
    X = X.fillna(X.median())
    
    # Time-based split (avoid data leakage - last 20% as test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Training Samples", f"{len(X_train):,}")
    c2.metric("Test Samples", f"{len(X_test):,}")
    c3.metric("Features", f"{len(feature_cols)}")
    
    st.write(f"**Target distribution (training set):**")
    train_dist = y_train.value_counts().sort_index()
    for idx, count in train_dist.items():
        label = target_names[idx] if idx < len(target_names) else str(idx)
        st.write(f"  - {label} ({idx}): {count:,} ({count/len(y_train)*100:.1f}%)")
    
    # --- Train Models ---
    st.subheader("3.2 Model Training")
    
    with st.spinner("Training Random Forest Classifier..."):
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_prob = rf.predict_proba(X_test)
    
    with st.spinner("Training Gradient Boosting (XGBoost-style) Classifier..."):
        gb = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        )
        gb.fit(X_train, y_train)
        gb_pred = gb.predict(X_test)
        gb_prob = gb.predict_proba(X_test)
    
    st.success("Both models trained successfully.")
    
    # --- Classification Reports ---
    st.subheader("3.3 Classification Reports")
    
    col_l, col_r = st.columns(2)
    
    with col_l:
        st.markdown("#### Random Forest")
        st.code(classification_report(y_test, rf_pred, target_names=target_names))
        rf_acc = accuracy_score(y_test, rf_pred)
        rf_f1  = f1_score(y_test, rf_pred, average='weighted')
        st.metric("Accuracy", f"{rf_acc:.4f}")
        st.metric("Weighted F1", f"{rf_f1:.4f}")
    
    with col_r:
        st.markdown("#### Gradient Boosting")
        st.code(classification_report(y_test, gb_pred, target_names=target_names))
        gb_acc = accuracy_score(y_test, gb_pred)
        gb_f1  = f1_score(y_test, gb_pred, average='weighted')
        st.metric("Accuracy", f"{gb_acc:.4f}")
        st.metric("Weighted F1", f"{gb_f1:.4f}")
    
    # --- Confusion Matrices ---
    st.subheader("3.4 Confusion Matrices")
    fig_cm, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.heatmap(
        confusion_matrix(y_test, rf_pred), annot=True, fmt='d',
        cmap='Blues', ax=axes[0],
        xticklabels=target_names, yticklabels=target_names
    )
    axes[0].set_title('Random Forest')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    sns.heatmap(
        confusion_matrix(y_test, gb_pred), annot=True, fmt='d',
        cmap='Oranges', ax=axes[1],
        xticklabels=target_names, yticklabels=target_names
    )
    axes[1].set_title('Gradient Boosting')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    st.pyplot(fig_cm)
    
    # --- ROC Curves ---
    st.subheader("3.5 ROC Curves")
    
    if is_binary:
        rf_auc = roc_auc_score(y_test, rf_prob[:, 1])
        gb_auc = roc_auc_score(y_test, gb_prob[:, 1])
        
        fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
        rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob[:, 1])
        gb_fpr, gb_tpr, _ = roc_curve(y_test, gb_prob[:, 1])
        
        ax_roc.plot(rf_fpr, rf_tpr, linewidth=2,
                    label=f'Random Forest (AUC = {rf_auc:.3f})')
        ax_roc.plot(gb_fpr, gb_tpr, linewidth=2,
                    label=f'Gradient Boosting (AUC = {gb_auc:.3f})')
        ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random Baseline')
        ax_roc.set_xlabel('False Positive Rate')
        ax_roc.set_ylabel('True Positive Rate')
        ax_roc.set_title('ROC Curve — Binary Fault Detection')
        ax_roc.legend()
        ax_roc.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_roc)
        
    else:
        # Multiclass: one-vs-rest ROC
        y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
        
        rf_auc = roc_auc_score(y_test_bin, rf_prob, multi_class='ovr', average='weighted')
        gb_auc = roc_auc_score(y_test_bin, gb_prob, multi_class='ovr', average='weighted')
        
        fig_roc, axes_roc = plt.subplots(1, 2, figsize=(14, 5))
        
        for i, name in enumerate(target_names):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], rf_prob[:, i])
            auc_i = roc_auc_score(y_test_bin[:, i], rf_prob[:, i])
            axes_roc[0].plot(fpr, tpr, linewidth=2, label=f'{name} (AUC={auc_i:.3f})')
        axes_roc[0].plot([0, 1], [0, 1], 'k--', alpha=0.4)
        axes_roc[0].set_title(f'Random Forest ROC (Weighted AUC={rf_auc:.3f})')
        axes_roc[0].set_xlabel('FPR')
        axes_roc[0].set_ylabel('TPR')
        axes_roc[0].legend()
        axes_roc[0].grid(True, alpha=0.3)
        
        for i, name in enumerate(target_names):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], gb_prob[:, i])
            auc_i = roc_auc_score(y_test_bin[:, i], gb_prob[:, i])
            axes_roc[1].plot(fpr, tpr, linewidth=2, label=f'{name} (AUC={auc_i:.3f})')
        axes_roc[1].plot([0, 1], [0, 1], 'k--', alpha=0.4)
        axes_roc[1].set_title(f'Gradient Boosting ROC (Weighted AUC={gb_auc:.3f})')
        axes_roc[1].set_xlabel('FPR')
        axes_roc[1].set_ylabel('TPR')
        axes_roc[1].legend()
        axes_roc[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig_roc)
    
    # --- Feature Importance ---
    st.subheader("3.6 Feature Importance — Top 15")
    
    fig_fi, axes_fi = plt.subplots(1, 2, figsize=(16, 7))
    
    rf_imp = pd.Series(rf.feature_importances_, index=feature_cols)
    rf_imp.nlargest(15).sort_values().plot(
        kind='barh', ax=axes_fi[0], color='steelblue'
    )
    axes_fi[0].set_title('Random Forest — Top 15 Features')
    axes_fi[0].set_xlabel('Gini Importance')
    
    gb_imp = pd.Series(gb.feature_importances_, index=feature_cols)
    gb_imp.nlargest(15).sort_values().plot(
        kind='barh', ax=axes_fi[1], color='darkorange'
    )
    axes_fi[1].set_title('Gradient Boosting — Top 15 Features')
    axes_fi[1].set_xlabel('Importance')
    
    plt.tight_layout()
    st.pyplot(fig_fi)
    
    # --- Model Comparison Summary ---
    st.subheader("3.7 Model Comparison Summary")
    
    comparison = pd.DataFrame({
        'Metric': ['Accuracy', 'Weighted F1-Score', 'ROC-AUC (Weighted)', 'Role in System'],
        'Random Forest': [
            f"{rf_acc:.4f}",
            f"{rf_f1:.4f}",
            f"{rf_auc:.4f}",
            "Baseline model + explainability (feature importance for engineers)"
        ],
        'Gradient Boosting': [
            f"{gb_acc:.4f}",
            f"{gb_f1:.4f}",
            f"{gb_auc:.4f}",
            "Primary predictor (higher accuracy on complex patterns)"
        ]
    })
    st.dataframe(comparison, use_container_width=True)


# ══════════════════════════════════════════
# PAGE 4: RISK SCORING DASHBOARD
# ══════════════════════════════════════════
elif page == "4. Risk Scoring Dashboard":
    st.header("📈 Transformer Risk Scoring Dashboard")
    
    # --- Prepare full-dataset predictions ---
    feature_cols = [
        VOLTAGE, CURRENT, POWER, FREQ,
        FFT1, FFT2, FFT3, FFT4,
        'Hour', 'DayOfWeek', 'IsWeekend',
        'Voltage_RollingMean', 'Voltage_RollingStd',
        'Current_RollingMean', 'Current_RollingStd',
        'Power_RollingMean', 'Power_RollingStd',
        'Freq_RollingMean', 'Freq_RollingStd',
        'Voltage_Diff', 'Current_Diff', 'Power_Diff', 'Freq_Diff',
        'Voltage_Current_Ratio', 'Power_Freq_Interaction',
        'Voltage_DevFromNominal', 'Freq_DevFrom50Hz',
        'FFT_Mean', 'FFT_Std', 'FFT_Max'
    ]
    feature_cols = [c for c in feature_cols if c in df_eng.columns]
    
    X_all = df_eng[feature_cols].fillna(df_eng[feature_cols].median())
    y_all = df_eng['FaultBinary']
    
    # Train on full data for scoring (binary mode)
    with st.spinner("Generating risk scores..."):
        gb_full = GradientBoostingClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, random_state=42
        )
        gb_full.fit(X_all, y_all)
        
        fault_prob = gb_full.predict_proba(X_all)[:, 1]
        risk_scores = (fault_prob * 100).round(1)
    
    df_risk = df_eng.copy()
    df_risk['Risk_Score'] = risk_scores
    df_risk['Risk_Tier'] = pd.cut(
        risk_scores,
        bins=[-1, 39, 59, 79, 100],
        labels=['🟢 Normal', '🟡 Watch', '🟠 Warning', '🔴 Critical']
    )
    
    # --- KPI Cards ---
    st.subheader("Fleet Health Overview")
    k1, k2, k3, k4, k5 = st.columns(5)
    
    k1.metric("Total Readings", f"{len(df_risk):,}")
    k2.metric("🔴 Critical (>80)", f"{(risk_scores > 80).sum():,}")
    k3.metric("🟠 Warning (60-80)", f"{((risk_scores >= 60) & (risk_scores <= 80)).sum():,}")
    k4.metric("🟡 Watch (40-59)", f"{((risk_scores >= 40) & (risk_scores < 60)).sum():,}")
    k5.metric("Avg Risk Score", f"{risk_scores.mean():.1f}")
    
    st.markdown("---")
    
    # --- Risk Distribution ---
    col_l, col_r = st.columns(2)
    
    with col_l:
        st.subheader("Risk Score Distribution")
        fig_dist, ax_dist = plt.subplots(figsize=(8, 5))
        ax_dist.hist(risk_scores, bins=50, color='steelblue',
                     edgecolor='black', alpha=0.7)
        ax_dist.axvline(x=80, color='red', linestyle='--', linewidth=2,
                       label='Critical (80)')
        ax_dist.axvline(x=60, color='orange', linestyle='--', linewidth=2,
                       label='Warning (60)')
        ax_dist.axvline(x=40, color='gold', linestyle='--', linewidth=2,
                       label='Watch (40)')
        ax_dist.set_xlabel('Risk Score')
        ax_dist.set_ylabel('Count')
        ax_dist.set_title('Distribution of Risk Scores')
        ax_dist.legend()
        plt.tight_layout()
        st.pyplot(fig_dist)
    
    with col_r:
        st.subheader("Risk Tier Breakdown")
        tier_counts = df_risk['Risk_Tier'].value_counts()
        fig_pie, ax_pie = plt.subplots(figsize=(8, 5))
        pie_colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
        available_colors = pie_colors[:len(tier_counts)]
        ax_pie.pie(
            tier_counts.values, labels=tier_counts.index,
            autopct='%1.1f%%', colors=available_colors, startangle=90
        )
        ax_pie.set_title('Risk Tier Distribution')
        plt.tight_layout()
        st.pyplot(fig_pie)
    
    # --- Risk Score Over Time ---
    st.subheader("Risk Score Trend Over Time")
    
    # Resample to hourly averages for cleaner plot
    df_risk_ts = df_risk.set_index('Timestamp')
    hourly_risk = df_risk_ts['Risk_Score'].resample('6h').mean()
    
    fig_trend, ax_trend = plt.subplots(figsize=(14, 4))
    ax_trend.plot(hourly_risk.index, hourly_risk.values,
                  color='steelblue', linewidth=1)
    ax_trend.axhline(y=80, color='red', linestyle='--', alpha=0.7, label='Critical')
    ax_trend.axhline(y=60, color='orange', linestyle='--', alpha=0.7, label='Warning')
    ax_trend.fill_between(hourly_risk.index, 80, 100,
                          alpha=0.1, color='red')
    ax_trend.fill_between(hourly_risk.index, 60, 80,
                          alpha=0.1, color='orange')
    ax_trend.set_xlabel('Time')
    ax_trend.set_ylabel('Average Risk Score')
    ax_trend.set_title('Risk Score Trend (6-hour moving average)')
    ax_trend.legend()
    ax_trend.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_trend)
    
    # --- Highest Risk Readings ---
    st.subheader("🔴 Top 20 Highest-Risk Readings")
    top_cols = ['Timestamp', VOLTAGE, CURRENT, POWER, FREQ,
                FAULT, 'Risk_Score', 'Risk_Tier']
    top_cols = [c for c in top_cols if c in df_risk.columns]
    
    st.dataframe(
        df_risk[top_cols].nlargest(20, 'Risk_Score').reset_index(drop=True),
        use_container_width=True
    )
    
    # --- Risk vs Actual Fault Comparison ---
    st.subheader("Risk Score vs Actual Fault Status")
    fig_va, ax_va = plt.subplots(figsize=(10, 5))
    
    for fault_val in sorted(df_risk[FAULT].unique()):
        mask = df_risk[FAULT] == fault_val
        label = FAULT_LABELS.get(fault_val, str(fault_val))
        ax_va.hist(
            df_risk.loc[mask, 'Risk_Score'],
            bins=50, alpha=0.5, label=label
        )
    
    ax_va.set_xlabel('Risk Score')
    ax_va.set_ylabel('Count')
    ax_va.set_title('Risk Score Distribution by Actual Fault Type')
    ax_va.legend()
    ax_va.axvline(x=80, color='red', linestyle='--', linewidth=1.5)
    ax_va.axvline(x=60, color='orange', linestyle='--', linewidth=1.5)
    plt.tight_layout()
    st.pyplot(fig_va)


# ══════════════════════════════════════════
# PAGE 5: ALERT SYSTEM
# ══════════════════════════════════════════
elif page == "5. Alert System":
    st.header("🚨 Alert System & Threshold Configuration")
    
    # --- 5.1 Configurable Thresholds ---
    st.subheader("5.1 Alert Threshold Configuration")
    
    col_l, col_r = st.columns(2)
    
    with col_l:
        critical_t = st.slider("🔴 Critical Threshold", 50, 100, 80)
        warning_t  = st.slider("🟠 Warning Threshold", 30, 80, 60)
        watch_t    = st.slider("🟡 Watch Threshold", 10, 60, 40)
    
    with col_r:
        st.markdown("### Active Alert Rules")
        alert_rules = pd.DataFrame({
            'Tier': ['🔴 Critical', '🟠 Warning', '🟡 Watch', '🟢 Normal'],
            'Score Range': [
                f'> {critical_t}',
                f'{warning_t}–{critical_t}',
                f'{watch_t}–{warning_t}',
                f'< {watch_t}'
            ],
            'Response': [
                'Urgent field inspection within 48 hours',
                'Schedule maintenance within 7 days',
                'Add to next inspection cycle',
                'Continue routine monitoring'
            ],
            'Notification': [
                'SMS + Email + Dashboard',
                'Email + Dashboard',
                'Dashboard only',
                'None'
            ]
        })
        st.dataframe(alert_rules, use_container_width=True)
    
    # --- 5.2 Trend-Based Alerts ---
    st.subheader("5.2 Trend-Based Alert Rules")
    
    trend_rules = pd.DataFrame({
        'Alert Type': [
            'Rapid Escalation',
            'Sustained Increase'
        ],
        'Trigger Condition': [
            'Risk score increases > 20 points within 7-day window',
            'Risk score increases for 5+ consecutive daily scoring cycles'
        ],
        'Action': [
            'Immediate review — potential accelerating degradation',
            'Escalate to Warning tier regardless of absolute score'
        ],
        'Rationale': [
            'Catches fast-deteriorating equipment before threshold breach',
            'Identifies slow but persistent degradation trends'
        ]
    })
    st.dataframe(trend_rules, use_container_width=True)
    
    # --- 5.3 KPI Tracking ---
    st.subheader("5.3 KPI Tracking Targets")
    
    kpi_data = pd.DataFrame({
        'KPI': [
            'Unplanned Outages per Month',
            'Emergency Maintenance Cost',
            'Mean Time to Repair (MTTR)',
            'Model Recall (Failure Detection Rate)',
            'Model Precision (Alert Accuracy)',
            'False Alarm Rate',
            'ROC-AUC Score'
        ],
        'Baseline (Current)': [
            'X per month', 'RM Y per quarter', 'Z hours',
            '—', '—', '—', '—'
        ],
        'Target (Post-Deployment)': [
            'Reduce ≥ 25%', 'Reduce ≥ 20%', 'Reduce ≥ 15%',
            '≥ 0.85', '≥ 0.80', '≤ 10%', '≥ 0.88'
        ],
        'Tracking Frequency': [
            'Monthly', 'Quarterly', 'Monthly',
            'Per evaluation cycle', 'Per evaluation cycle',
            'Monthly', 'Per evaluation cycle'
        ],
        'Why It Matters': [
            'Core reliability indicator',
            'Direct cost savings',
            'Service restoration speed',
            'Missed failures → outages + safety risk',
            'False alarms → wasted resources + trust erosion',
            'Alarm fatigue reduces system adoption',
            'Overall discriminative performance of the model'
        ]
    })
    st.dataframe(kpi_data, use_container_width=True)
    
    # --- 5.4 Simulated Alert Log ---
    st.subheader("5.4 Simulated Alert Log (Sample)")
    
    alert_log = pd.DataFrame({
        'Timestamp': [
            '2024-01-15 08:00', '2024-01-15 14:00',
            '2024-01-16 02:00', '2024-01-16 10:00',
            '2024-01-17 06:00'
        ],
        'Reading ID': ['R-4521', 'R-4890', 'R-5102', 'R-5340', 'R-5612'],
        'Risk Score': [92.3, 74.5, 88.1, 55.2, 81.6],
        'Alert Tier': ['🔴 Critical', '🟠 Warning', '🔴 Critical',
                       '🟡 Watch', '🔴 Critical'],
        'Fault Type': ['Overload', 'Short Circuit', 'Overload',
                       'No Fault (predicted risk)', 'Overload'],
        'Action Taken': [
            'Field team dispatched',
            'Inspection scheduled for Jan 20',
            'Emergency inspection completed',
            'Added to watchlist',
            'Field team dispatched'
        ]
    })
    st.dataframe(alert_log, use_container_width=True)


# ──────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────
st.markdown("---")
st.caption(
    "ITS69304 — Data Analytics and Machine Learning | "
    "Group Assignment | Theme B: Predictive Maintenance & Asset Failure | "
    "TNB Transformer Failure Prediction Prototype"
)