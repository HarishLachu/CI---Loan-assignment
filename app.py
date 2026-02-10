import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import time
import gc
from io import BytesIO

# ML imports
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from catboost import CatBoostClassifier, Pool
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import lightgbm as lgb
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# Page configuration
st.set_page_config(
    page_title="Loan Prediction ML Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        background-color: #f0f2f6;
        border-radius: 5px 5px 0px 0px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ff4b4b;
        color: white;
    }
    h1 {
        color: #ff4b4b;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Session state initialization
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'features_created' not in st.session_state:
    st.session_state.features_created = False

# Utility Functions
@st.cache_data
def load_data(train_file, test_file, orig_file=None):
    """Load datasets"""
    df_train = pd.read_csv(train_file)
    df_test = pd.read_csv(test_file)
    df_orig = pd.read_csv(orig_file) if orig_file else None
    return df_train, df_test, df_orig

def data_info_table(df, df_name):
    """Create comprehensive data info table"""
    summary = pd.DataFrame({
        "DataType": df.dtypes,
        "Non-Null Count": df.notnull().sum(),
        "Unique Values": df.nunique(),
        "Missing Values": df.isnull().sum(),
        "Missing %": (df.isnull().sum() / len(df)) * 100
    })
    return summary

# Feature Engineering Functions
class TargetEncoder:
    def __init__(self, cols_to_encode, aggs=['mean'], cv=5, smooth=1.0, drop_original=False):
        self.cols_to_encode = cols_to_encode
        self.aggs = aggs
        self.cv = cv
        self.smooth = smooth
        self.drop_original = drop_original
        self.mappings_ = {}
        self.global_agg_stats_ = {}
        self.global_mean_for_smoothing_ = None

    def _calculate_global_mean_for_smoothing(self, y):
        return y.mean()

    def _calculate_global_agg_stats(self, y):
        global_agg_stats = {}
        for agg in self.aggs:
            if agg == 'mean':
                global_agg_stats[agg] = y.mean()
            elif agg == 'std':
                global_agg_stats[agg] = y.std()
            elif agg == 'min':
                global_agg_stats[agg] = y.min()
            elif agg == 'max':
                global_agg_stats[agg] = y.max()
            elif agg == 'median':
                global_agg_stats[agg] = y.median()
        return global_agg_stats

    def fit(self, X, y):
        self.global_mean_for_smoothing_ = self._calculate_global_mean_for_smoothing(y)
        self.global_agg_stats_ = self._calculate_global_agg_stats(y)

        for col in self.cols_to_encode:
            if col not in X.columns:
                continue
            self.mappings_[col] = {}
            temp_df = X[[col]].copy()
            temp_df['target'] = y
            
            for agg in self.aggs:
                if agg == 'mean':
                    agg_df = temp_df.groupby(col)['target'].agg(['mean', 'count'])
                    smoothed_mean = (agg_df['count'] * agg_df['mean'] + self.smooth * self.global_mean_for_smoothing_) / (agg_df['count'] + self.smooth)
                    self.mappings_[col][agg] = smoothed_mean
                else:
                    self.mappings_[col][agg] = temp_df.groupby(col)['target'].agg(agg)
        return self

    def transform(self, X):
        X_transformed = X.copy()
        
        for col in self.cols_to_encode:
            if col not in X.columns:
                continue
            for agg in self.aggs:
                new_col_name = f"TE_{col}_{agg}"
                fill_value = self.global_agg_stats_.get(agg, np.nan)
                X_transformed[new_col_name] = X_transformed[col].map(self.mappings_[col][agg]).fillna(fill_value)
                
            if self.drop_original:
                X_transformed = X_transformed.drop(columns=[col])

        return X_transformed

    def fit_transform(self, X, y):
        X_transformed = X.copy()
        
        self.global_mean_for_smoothing_ = self._calculate_global_mean_for_smoothing(y)
        self.global_agg_stats_ = self._calculate_global_agg_stats(y)

        kf = KFold(n_splits=self.cv, shuffle=True, random_state=42)

        for col in self.cols_to_encode:
            if col not in X.columns:
                continue
            for agg in self.aggs:
                new_col_name = f"TE_{col}_{agg}"
                X_transformed[new_col_name] = np.nan

        for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold = y.iloc[train_idx]

            fold_global_mean_for_smoothing = self._calculate_global_mean_for_smoothing(y_train_fold)

            for col in self.cols_to_encode:
                if col not in X.columns:
                    continue
                temp_df = X_train_fold[[col]].copy()
                temp_df['target'] = y_train_fold
                
                for agg in self.aggs:
                    new_col_name = f"TE_{col}_{agg}"
                    if agg == 'mean':
                        agg_df = temp_df.groupby(col)['target'].agg(['mean', 'count'])
                        smoothed_mean = (agg_df['count'] * agg_df['mean'] + self.smooth * fold_global_mean_for_smoothing) / (agg_df['count'] + self.smooth)
                        mapping = smoothed_mean
                    else:
                        mapping = temp_df.groupby(col)['target'].agg(agg)
                    
                    fill_value_for_agg = self.global_agg_stats_.get(agg, np.nan)
                    X_transformed.loc[val_idx, new_col_name] = X_val_fold[col].map(mapping).fillna(fill_value_for_agg)

        self.fit(X, y)

        if self.drop_original:
            X_transformed = X_transformed.drop(columns=self.cols_to_encode)

        return X_transformed

def create_advanced_features(df):
    """Create enhanced financial features"""
    df = df.copy()
    
    # Core affordability
    df['income_loan_ratio'] = df['annual_income'] / (df['loan_amount'] + 1)
    df['loan_to_income'] = df['loan_amount'] / (df['annual_income'] + 1)

    # Debt metrics
    df['total_debt'] = df['debt_to_income_ratio'] * df['annual_income']
    df['available_income'] = df['annual_income'] * (1 - df['debt_to_income_ratio'])
    df['debt_burden'] = df['debt_to_income_ratio'] * df['loan_amount']

    # Payment analysis
    df['monthly_payment'] = df['loan_amount'] * df['interest_rate'] / 1200
    df['payment_to_income'] = df['monthly_payment'] / (df['annual_income'] / 12 + 1)
    df['affordability'] = df['available_income'] / (df['loan_amount'] + 1)

    # Risk scoring
    df['default_risk'] = (df['debt_to_income_ratio'] * 0.40 +
                          (850 - df['credit_score']) / 850 * 0.35 +
                          df['interest_rate'] / 100 * 0.25)

    # Credit analysis
    df['credit_utilization'] = df['credit_score'] * (1 - df['debt_to_income_ratio'])
    df['credit_interest_product'] = df['credit_score'] * df['interest_rate'] / 100

    # Log transformations
    for col in ['annual_income', 'loan_amount']:
        df[f'{col}_log'] = np.log1p(df[col])

    # Grade parsing
    df['grade_letter'] = df['grade_subgrade'].str[0]
    df['grade_number'] = df['grade_subgrade'].str[1].astype(int)
    grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
    df['grade_rank'] = df['grade_letter'].map(grade_map)

    return df

def fix_dtypes_for_lgb(df, categorical_cols):
    """Fix datatypes for LightGBM"""
    df_fixed = df.copy()
    
    for col in categorical_cols:
        if col in df_fixed.columns:
            df_fixed[col] = df_fixed[col].astype('category')
            
    for col in df_fixed.select_dtypes(include='object').columns:
        try:
            df_fixed[col] = df_fixed[col].astype('category')
        except:
            df_fixed[col], _ = pd.factorize(df_fixed[col])
            df_fixed[col] = df_fixed[col].astype('int32')
                
    return df_fixed

# Main App
def main():
    st.title("💰 Loan Prediction ML Dashboard")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Quick mode toggle
        quick_mode = st.checkbox("⚡ Quick Mode (Faster Training)", value=True, 
                                help="Reduces iterations for faster training. Uncheck for best accuracy.")
        
        # Seeds configuration
        seed = st.number_input("Random Seed", value=42, min_value=1)
        n_splits = st.number_input("CV Splits", value=5 if quick_mode else 7, min_value=2, max_value=10,
                                   help="Fewer splits = faster training")
        
        if quick_mode:
            st.info("⚡ Quick Mode: ~60% faster training")
        
        st.markdown("---")
        st.header("📊 Navigation")
        
    # Main Tabs
    tabs = st.tabs([
        "📁 Data Upload & EDA",
        "🔧 Feature Engineering", 
        "🎯 Model Training",
        "📈 Performance Dashboard",
        "🔮 Predictions",
        "📊 Feature Importance"
    ])
    
    # ========================================================================
    # TAB 1: DATA UPLOAD & EDA
    # ========================================================================
    with tabs[0]:
        st.header("📁 Data Upload & Exploratory Data Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            train_file = st.file_uploader("Upload Training Data (CSV)", type=['csv'], key='train')
        with col2:
            test_file = st.file_uploader("Upload Test Data (CSV)", type=['csv'], key='test')
        with col3:
            orig_file = st.file_uploader("Upload Original Data (CSV - Optional)", type=['csv'], key='orig')
        
        if train_file and test_file:
            if st.button("🚀 Load Data", type="primary"):
                with st.spinner("Loading datasets..."):
                    df_train, df_test, df_orig = load_data(train_file, test_file, orig_file)
                    
                    st.session_state.df_train = df_train
                    st.session_state.df_test = df_test
                    st.session_state.df_orig = df_orig
                    st.session_state.data_loaded = True
                    
                    st.success("✅ Data loaded successfully!")
            
            if st.session_state.data_loaded:
                df_train = st.session_state.df_train
                df_test = st.session_state.df_test
                
                # Dataset Overview
                st.subheader("📊 Dataset Overview")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Training Samples", f"{df_train.shape[0]:,}")
                    st.metric("Training Features", df_train.shape[1])
                
                with col2:
                    st.metric("Test Samples", f"{df_test.shape[0]:,}")
                    st.metric("Test Features", df_test.shape[1])
                
                with col3:
                    if st.session_state.df_orig is not None:
                        st.metric("Original Samples", f"{st.session_state.df_orig.shape[0]:,}")
                
                # Data Preview
                st.subheader("🔍 Data Preview")
                preview_tabs = st.tabs(["Training Data", "Test Data", "Data Info"])
                
                with preview_tabs[0]:
                    st.dataframe(df_train.head(100), use_container_width=True)
                
                with preview_tabs[1]:
                    st.dataframe(df_test.head(100), use_container_width=True)
                
                with preview_tabs[2]:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Training Data Info**")
                        st.dataframe(data_info_table(df_train, "Train"), use_container_width=True)
                    with col2:
                        st.write("**Test Data Info**")
                        st.dataframe(data_info_table(df_test, "Test"), use_container_width=True)
                
                # Feature Analysis
                st.subheader("📈 Feature Analysis")
                
                target = 'loan_paid_back'
                excluded_features = ['id', target]
                
                numerical_features = [col for col in df_train.select_dtypes(include=np.number).columns 
                                    if col not in excluded_features]
                categorical_features = [col for col in df_train.select_dtypes(exclude=np.number).columns 
                                      if col not in excluded_features]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Numerical Features", len(numerical_features))
                with col2:
                    st.metric("Categorical Features", len(categorical_features))
                
                # Correlation Matrix
                if len(numerical_features) > 0:
                    st.subheader("🔥 Correlation Heatmap")
                    
                    fig, ax = plt.subplots(figsize=(12, 8))
                    correlation_matrix = df_train[numerical_features].corr()
                    sns.heatmap(correlation_matrix, annot=True, cmap='viridis', fmt=".2f", ax=ax)
                    plt.title('Correlation Matrix of Numerical Features')
                    st.pyplot(fig)
                    plt.close()
                
                # Distribution Analysis
                st.subheader("📊 Feature Distributions")
                
                analysis_type = st.radio("Select Analysis Type:", 
                                        ["Numerical Distributions", "Categorical Distributions", "Target Analysis"])
                
                if analysis_type == "Numerical Distributions":
                    selected_num_feature = st.selectbox("Select Numerical Feature:", numerical_features)
                    
                    fig = make_subplots(rows=1, cols=2, 
                                       subplot_titles=('Distribution (KDE)', 'Box Plot'))
                    
                    # KDE plot
                    fig.add_trace(
                        go.Violin(y=df_train[selected_num_feature], name='Train', 
                                 box_visible=True, meanline_visible=True),
                        row=1, col=1
                    )
                    fig.add_trace(
                        go.Violin(y=df_test[selected_num_feature], name='Test',
                                 box_visible=True, meanline_visible=True),
                        row=1, col=1
                    )
                    
                    # Box plot
                    fig.add_trace(
                        go.Box(y=df_train[selected_num_feature], name='Train'),
                        row=1, col=2
                    )
                    fig.add_trace(
                        go.Box(y=df_test[selected_num_feature], name='Test'),
                        row=1, col=2
                    )
                    
                    fig.update_layout(height=500, showlegend=True)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Statistics
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Training Statistics**")
                        st.write(df_train[selected_num_feature].describe())
                    with col2:
                        st.write("**Test Statistics**")
                        st.write(df_test[selected_num_feature].describe())
                
                elif analysis_type == "Categorical Distributions":
                    selected_cat_feature = st.selectbox("Select Categorical Feature:", categorical_features)
                    
                    # Count plot
                    fig = go.Figure()
                    
                    train_counts = df_train[selected_cat_feature].value_counts()
                    test_counts = df_test[selected_cat_feature].value_counts()
                    
                    fig.add_trace(go.Bar(x=train_counts.index, y=train_counts.values, 
                                        name='Train', marker_color='lightblue'))
                    fig.add_trace(go.Bar(x=test_counts.index, y=test_counts.values,
                                        name='Test', marker_color='orange'))
                    
                    fig.update_layout(
                        title=f'Distribution of {selected_cat_feature}',
                        xaxis_title=selected_cat_feature,
                        yaxis_title='Count',
                        barmode='group',
                        height=500
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                elif analysis_type == "Target Analysis":
                    if target in df_train.columns:
                        # Target distribution
                        target_counts = df_train[target].value_counts()
                        
                        fig = go.Figure(data=[go.Pie(labels=target_counts.index, 
                                                     values=target_counts.values,
                                                     hole=.3)])
                        fig.update_layout(title=f'Target Distribution ({target})', height=400)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Target vs Categorical Features
                        st.subheader("Target vs Categorical Features")
                        selected_cat = st.selectbox("Select Categorical Feature:", 
                                                   categorical_features, key='target_cat')
                        
                        avg_risk = df_train.groupby(selected_cat)[target].mean().sort_values()
                        
                        fig = go.Figure(data=[
                            go.Bar(x=avg_risk.index, y=avg_risk.values,
                                  marker_color='viridis')
                        ])
                        fig.update_layout(
                            title=f'Average {target} by {selected_cat}',
                            xaxis_title=selected_cat,
                            yaxis_title=f'Average {target}',
                            height=400
                        )
                        st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # TAB 2: FEATURE ENGINEERING
    # ========================================================================
    with tabs[1]:
        st.header("🔧 Feature Engineering")
        
        if not st.session_state.data_loaded:
            st.warning("⚠️ Please load data first in the 'Data Upload & EDA' tab")
        else:
            if st.button("🚀 Create All Features", type="primary"):
                with st.spinner("Creating features... This may take a while..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    df_train = st.session_state.df_train.copy()
                    df_test = st.session_state.df_test.copy()
                    df_orig = st.session_state.df_orig.copy() if st.session_state.df_orig is not None else None
                    
                    # Step 1: Advanced Features
                    status_text.text("Step 1/5: Creating advanced financial features...")
                    progress_bar.progress(20)
                    
                    df_train = create_advanced_features(df_train)
                    df_test = create_advanced_features(df_test)
                    
                    # Step 2: Define feature sets
                    status_text.text("Step 2/5: Defining feature sets...")
                    progress_bar.progress(40)
                    
                    TARGET = 'loan_paid_back'
                    BASE = [col for col in df_train.columns if col not in ['id', TARGET]]
                    
                    CATS_SPECIFIED = ['gender','marital_status','education_level',
                                     'employment_status','loan_purpose','grade_subgrade']
                    CATS = [c for c in CATS_SPECIFIED if c in BASE]
                    NUMS = [col for col in BASE if col not in CATS]
                    
                    # Step 3: Original-based features
                    status_text.text("Step 3/5: Creating original-based statistical features...")
                    progress_bar.progress(60)
                    
                    ORIG_STATS = []
                    if df_orig is not None and TARGET in df_orig.columns:
                        agg_funcs = ['mean', 'std', 'min', 'max', 'median']
                        
                        for col in BASE:
                            if col not in df_orig.columns:
                                continue
                            
                            stats_df = df_orig.groupby(col)[TARGET].agg(agg_funcs).reset_index()
                            new_stat_col_names = [f'orig_{func}_{col}' for func in agg_funcs]
                            stats_df.columns = [col] + new_stat_col_names
                            
                            df_train = df_train.merge(stats_df, on=col, how='left')
                            df_test = df_test.merge(stats_df, on=col, how='left')
                            
                            ORIG_STATS.extend(new_stat_col_names)
                            
                            counts_df = df_orig[col].value_counts().reset_index(name=f'orig_count_{col}')
                            counts_df.columns = [col, f'orig_count_{col}']
                            
                            df_train = df_train.merge(counts_df, on=col, how='left')
                            df_test = df_test.merge(counts_df, on=col, how='left')
                            
                            ORIG_STATS.append(f'orig_count_{col}')
                    
                    # Step 4: Quantile features
                    status_text.text("Step 4/5: Creating quantile features...")
                    progress_bar.progress(80)
                    
                    QFEAT = []
                    for col in ['annual_income', 'loan_amount', 'credit_score']:
                        if col in df_train.columns:
                            quantiles = np.percentile(df_train[col], np.arange(0, 101, 5))
                            qcol = f'{col}_quantile'
                            df_train[qcol] = np.digitize(df_train[col], quantiles)
                            df_test[qcol] = np.digitize(df_test[col], quantiles)
                            QFEAT.append(qcol)
                    
                    # Step 5: Rounding features
                    status_text.text("Step 5/5: Creating rounding features...")
                    progress_bar.progress(90)
                    
                    ROUND = []
                    rounding_levels = {'1s': 0, '10s': -1, '100s': -2}
                    
                    for col in ['annual_income', 'loan_amount']:
                        if col in df_train.columns:
                            for suffix, level in rounding_levels.items():
                                new_col = f"{col}_ROUND_{suffix}"
                                ROUND.append(new_col)
                                df_train[new_col] = df_train[col].round(level).astype(int)
                                df_test[new_col] = df_test[col].round(level).astype(int)
                    
                    # Create interaction features
                    INTER = []
                    INTER_3WAY = []
                    
                    # Store in session state
                    st.session_state.df_train_fe = df_train
                    st.session_state.df_test_fe = df_test
                    st.session_state.BASE = BASE
                    st.session_state.CATS = CATS
                    st.session_state.NUMS = NUMS
                    st.session_state.ORIG_STATS = ORIG_STATS
                    st.session_state.QFEAT = QFEAT
                    st.session_state.ROUND = ROUND
                    st.session_state.INTER = INTER
                    st.session_state.INTER_3WAY = INTER_3WAY
                    st.session_state.TARGET = TARGET
                    st.session_state.features_created = True
                    
                    progress_bar.progress(100)
                    status_text.text("✅ Feature engineering complete!")
                    
                    time.sleep(1)
                    st.success(f"✅ Created {len(BASE)} base features, {len(ORIG_STATS)} original stats, {len(QFEAT)} quantile features, {len(ROUND)} rounding features")
            
            if st.session_state.features_created:
                st.subheader("📊 Feature Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Base Features", len(st.session_state.BASE))
                with col2:
                    st.metric("Original Stats", len(st.session_state.ORIG_STATS))
                with col3:
                    st.metric("Quantile Features", len(st.session_state.QFEAT))
                with col4:
                    st.metric("Rounding Features", len(st.session_state.ROUND))
                
                # Show sample of engineered features
                st.subheader("🔍 Sample Engineered Features")
                st.dataframe(st.session_state.df_train_fe.head(20), use_container_width=True)
    
    # ========================================================================
    # TAB 3: MODEL TRAINING
    # ========================================================================
    with tabs[2]:
        st.header("🎯 Model Training")
        
        if not st.session_state.features_created:
            st.warning("⚠️ Please create features first in the 'Feature Engineering' tab")
        else:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                train_catboost = st.checkbox("Train CatBoost", value=True)
            with col2:
                train_xgboost = st.checkbox("Train XGBoost", value=True)
            with col3:
                train_lightgbm = st.checkbox("Train LightGBM", value=True)
            
            if st.button("🚀 Start Training", type="primary"):
                with st.spinner("Training models... This will take several minutes..."):
                    
                    # Prepare data
                    df_train = st.session_state.df_train_fe
                    df_test = st.session_state.df_test_fe
                    TARGET = st.session_state.TARGET
                    
                    ALL_FEATS = (st.session_state.BASE + st.session_state.ORIG_STATS + 
                               st.session_state.QFEAT + st.session_state.ROUND)
                    
                    X = df_train[ALL_FEATS].copy()
                    y = df_train[TARGET].copy()
                    Xt = df_test[ALL_FEATS].copy()
                    
                    CATS = st.session_state.CATS
                    
                    # Training progress
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Results storage
                    results = {}
                    
                    # CatBoost
                    if train_catboost:
                        status_text.text("Training CatBoost...")
                        progress_bar.progress(10)
                        
                        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                        
                        params_cat = {
                            'iterations': 1000,  # Reduced from 2500
                            'learning_rate': 0.03,  # Increased to compensate
                            'depth': 6,
                            'l2_leaf_reg': 3.5,
                            'random_strength': 2.0,
                            'bagging_temperature': 0.5,
                            'task_type': 'CPU',
                            'loss_function': 'Logloss',
                            'eval_metric': 'AUC',
                            'random_seed': seed,
                            'early_stopping_rounds': 100,  # Reduced from 150
                            'verbose': False
                        }
                        
                        # Identify categorical columns - include grade_letter
                        cat_cols = [c for c in CATS + ['grade_letter'] if c in X.columns]
                        
                        oof_cat = np.zeros(len(X))
                        test_cat = np.zeros(len(Xt))
                        fold_scores = []
                        
                        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
                            # Prepare data copies
                            X_train = X.iloc[tr].copy()
                            X_val = X.iloc[va].copy()
                            X_test = Xt.copy()
                            y_train = y.iloc[tr]
                            y_val = y.iloc[va]
                            
                            # Convert categorical columns to string type for CatBoost
                            for col in cat_cols:
                                if col in X_train.columns:
                                    X_train[col] = X_train[col].astype(str)
                                    X_val[col] = X_val[col].astype(str)
                                    X_test[col] = X_test[col].astype(str)
                            
                            # Get categorical feature indices
                            cat_indices = [X_train.columns.get_loc(c) for c in cat_cols if c in X_train.columns]
                            
                            train_pool = Pool(X_train, y_train, cat_features=cat_indices)
                            val_pool = Pool(X_val, y_val, cat_features=cat_indices)
                            test_pool = Pool(X_test, cat_features=cat_indices)
                            
                            model_cat = CatBoostClassifier(**params_cat)
                            model_cat.fit(train_pool, eval_set=val_pool)
                            
                            oof_cat[va] = model_cat.predict_proba(val_pool)[:, 1]
                            test_cat += model_cat.predict_proba(test_pool)[:, 1] / n_splits
                            
                            fold_score = roc_auc_score(y_val, oof_cat[va])
                            fold_scores.append(fold_score)
                            
                            progress_bar.progress(10 + (fold * 20 // n_splits))
                            
                            del train_pool, val_pool, test_pool, model_cat, X_train, X_val, X_test
                            gc.collect()
                        
                        cv_cat = roc_auc_score(y, oof_cat)
                        results['CatBoost'] = {
                            'cv_score': cv_cat,
                            'oof': oof_cat,
                            'test': test_cat,
                            'fold_scores': fold_scores
                        }
                        
                        progress_bar.progress(30)
                    
                    # XGBoost
                    if train_xgboost:
                        status_text.text("Training XGBoost...")
                        progress_bar.progress(35)
                        
                        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                        
                        params_xgb = {
                            'objective': 'binary:logistic',
                            'eval_metric': 'auc',
                            'max_depth': 6,
                            'min_child_weight': 5,
                            'colsample_bytree': 0.35,
                            'subsample': 0.70,
                            'reg_alpha': 1.2,
                            'reg_lambda': 4.5,
                            'learning_rate': 0.02,  # Increased from 0.008
                            'n_estimators': 2000,  # Reduced from 5000
                            'early_stopping_rounds': 150,  # Reduced from 250
                            'random_state': seed,
                            'n_jobs': -1,
                            'tree_method': 'hist'
                        }
                        
                        oof_xgb = np.zeros(len(X))
                        test_xgb = np.zeros(len(Xt))
                        fold_scores = []
                        
                        # Identify categorical columns - include grade_letter
                        xgb_cat_cols = [c for c in CATS + ['grade_letter'] if c in X.columns]
                        
                        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
                            X_train = X.iloc[tr].copy()
                            y_train = y.iloc[tr]
                            X_val = X.iloc[va].copy()
                            y_val = y.iloc[va]
                            Xt_copy = Xt.copy()
                            
                            # Convert categorical columns to 'category' dtype for XGBoost
                            for cat_col in xgb_cat_cols:
                                if cat_col in X_train.columns:
                                    # Ensure consistent categories across train, val, and test
                                    all_categories = pd.concat([
                                        X_train[cat_col].astype(str),
                                        X_val[cat_col].astype(str),
                                        Xt_copy[cat_col].astype(str)
                                    ]).unique()
                                    
                                    X_train[cat_col] = pd.Categorical(
                                        X_train[cat_col].astype(str), 
                                        categories=all_categories
                                    )
                                    X_val[cat_col] = pd.Categorical(
                                        X_val[cat_col].astype(str), 
                                        categories=all_categories
                                    )
                                    Xt_copy[cat_col] = pd.Categorical(
                                        Xt_copy[cat_col].astype(str), 
                                        categories=all_categories
                                    )
                            
                            model_xgb = XGBClassifier(**params_xgb, enable_categorical=True)
                            model_xgb.fit(X_train, y_train, 
                                        eval_set=[(X_val, y_val)], 
                                        verbose=False)
                            
                            oof_xgb[va] = model_xgb.predict_proba(X_val)[:, 1]
                            test_xgb += model_xgb.predict_proba(Xt_copy)[:, 1] / n_splits
                            
                            fold_score = roc_auc_score(y_val, oof_xgb[va])
                            fold_scores.append(fold_score)
                            
                            progress_bar.progress(35 + (fold * 25 // n_splits))
                            
                            del X_train, X_val, y_train, y_val, Xt_copy, model_xgb
                            gc.collect()
                        
                        cv_xgb = roc_auc_score(y, oof_xgb)
                        results['XGBoost'] = {
                            'cv_score': cv_xgb,
                            'oof': oof_xgb,
                            'test': test_xgb,
                            'fold_scores': fold_scores
                        }
                        
                        progress_bar.progress(60)
                    
                    # LightGBM
                    if train_lightgbm:
                        status_text.text("Training LightGBM...")
                        progress_bar.progress(65)
                        
                        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                        
                        params_lgb = {
                            'objective': 'binary',
                            'metric': 'auc',
                            'boosting_type': 'gbdt',
                            'learning_rate': 0.02,  # Increased from 0.008
                            'num_leaves': 32,
                            'max_depth': 6,
                            'min_child_samples': 20,
                            'subsample': 0.75,
                            'colsample_bytree': 0.35,
                            'reg_alpha': 1.2,
                            'reg_lambda': 5.5,
                            'random_state': seed,
                            'verbose': -1
                        }
                        
                        lgb_cat_cols = [c for c in CATS + ['grade_letter'] if c in X.columns]
                        
                        oof_lgb = np.zeros(len(X))
                        test_lgb = np.zeros(len(Xt))
                        fold_scores = []
                        
                        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
                            X_train = X.iloc[tr].copy()
                            y_train = y.iloc[tr]
                            X_val = X.iloc[va].copy()
                            y_val = y.iloc[va]
                            Xt_copy = Xt.copy()
                            
                            X_train = fix_dtypes_for_lgb(X_train, lgb_cat_cols)
                            X_val = fix_dtypes_for_lgb(X_val, lgb_cat_cols)
                            Xt_copy = fix_dtypes_for_lgb(Xt_copy, lgb_cat_cols)
                            
                            model_lgb = LGBMClassifier(**params_lgb, n_estimators=2000)  # Reduced from 5000
                            model_lgb.fit(
                                X_train, y_train,
                                eval_set=[(X_val, y_val)],
                                callbacks=[lgb.early_stopping(150, verbose=False)],  # Reduced from 200
                                categorical_feature=[c for c in lgb_cat_cols if c in X_train.columns]
                            )
                            
                            oof_lgb[va] = model_lgb.predict_proba(X_val)[:, 1]
                            test_lgb += model_lgb.predict_proba(Xt_copy)[:, 1] / n_splits
                            
                            fold_score = roc_auc_score(y_val, oof_lgb[va])
                            fold_scores.append(fold_score)
                            
                            progress_bar.progress(65 + (fold * 30 // n_splits))
                            
                            del X_train, X_val, y_train, y_val, Xt_copy, model_lgb
                            gc.collect()
                        
                        cv_lgb = roc_auc_score(y, oof_lgb)
                        results['LightGBM'] = {
                            'cv_score': cv_lgb,
                            'oof': oof_lgb,
                            'test': test_lgb,
                            'fold_scores': fold_scores
                        }
                        
                        progress_bar.progress(95)
                    
                    # Ensemble
                    status_text.text("Creating ensemble...")
                    
                    if len(results) > 1:
                        # Simple average
                        oof_ensemble = np.mean([r['oof'] for r in results.values()], axis=0)
                        test_ensemble = np.mean([r['test'] for r in results.values()], axis=0)
                        cv_ensemble = roc_auc_score(y, oof_ensemble)
                        
                        results['Ensemble'] = {
                            'cv_score': cv_ensemble,
                            'oof': oof_ensemble,
                            'test': test_ensemble,
                            'fold_scores': []
                        }
                    
                    progress_bar.progress(100)
                    status_text.text("✅ Training complete!")
                    
                    # Store results
                    st.session_state.training_results = results
                    st.session_state.models_trained = True
                    st.session_state.y_true = y
                    
                    time.sleep(1)
                    st.success("✅ All models trained successfully!")
                    
                    # Display results
                    st.subheader("📊 Training Results")
                    
                    results_df = pd.DataFrame({
                        'Model': list(results.keys()),
                        'CV Score': [r['cv_score'] for r in results.values()]
                    }).sort_values('CV Score', ascending=False)
                    
                    st.dataframe(results_df, use_container_width=True)
    
    # ========================================================================
    # TAB 4: PERFORMANCE DASHBOARD
    # ========================================================================
    with tabs[3]:
        st.header("📈 Model Performance Dashboard")
        
        if not st.session_state.models_trained:
            st.warning("⚠️ Please train models first in the 'Model Training' tab")
        else:
            results = st.session_state.training_results
            y_true = st.session_state.y_true
            
            # Model selector
            model_names = list(results.keys())
            selected_model = st.selectbox("Select Model:", model_names)
            
            if selected_model:
                model_result = results[selected_model]
                
                # Metrics
                st.subheader(f"🎯 {selected_model} Performance")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("CV Score (AUC)", f"{model_result['cv_score']:.5f}")
                
                with col2:
                    if model_result['fold_scores']:
                        avg_fold = np.mean(model_result['fold_scores'])
                        st.metric("Average Fold Score", f"{avg_fold:.5f}")
                
                with col3:
                    if model_result['fold_scores']:
                        std_fold = np.std(model_result['fold_scores'])
                        st.metric("Std Deviation", f"{std_fold:.5f}")
                
                # Fold scores visualization
                if model_result['fold_scores']:
                    st.subheader("📊 Fold-wise Performance")
                    
                    fold_df = pd.DataFrame({
                        'Fold': range(1, len(model_result['fold_scores']) + 1),
                        'Score': model_result['fold_scores']
                    })
                    
                    fig = px.bar(fold_df, x='Fold', y='Score', 
                               title=f'{selected_model} - Fold-wise AUC Scores',
                               color='Score', color_continuous_scale='viridis')
                    fig.add_hline(y=model_result['cv_score'], line_dash="dash", 
                                line_color="red", annotation_text="CV Average")
                    st.plotly_chart(fig, use_container_width=True)
                
                # ROC Curve (approximation)
                st.subheader("📈 ROC Curve")
                
                from sklearn.metrics import roc_curve
                
                fpr, tpr, _ = roc_curve(y_true, model_result['oof'])
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                        name=f'{selected_model} (AUC = {model_result["cv_score"]:.4f})',
                                        line=dict(color='blue', width=2)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                        name='Random (AUC = 0.5)',
                                        line=dict(color='red', dash='dash')))
                fig.update_layout(
                    title='ROC Curve',
                    xaxis_title='False Positive Rate',
                    yaxis_title='True Positive Rate',
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Prediction distribution
                st.subheader("📊 Prediction Distribution")
                
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=model_result['oof'], nbinsx=50,
                                          name='OOF Predictions',
                                          marker_color='lightblue'))
                fig.update_layout(
                    title='Distribution of OOF Predictions',
                    xaxis_title='Predicted Probability',
                    yaxis_title='Count',
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Model comparison
                if len(results) > 1:
                    st.subheader("🔄 Model Comparison")
                    
                    comparison_df = pd.DataFrame({
                        'Model': list(results.keys()),
                        'CV Score': [r['cv_score'] for r in results.values()]
                    }).sort_values('CV Score', ascending=False)
                    
                    fig = px.bar(comparison_df, x='Model', y='CV Score',
                               title='Model Performance Comparison',
                               color='CV Score', color_continuous_scale='viridis')
                    st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # TAB 5: PREDICTIONS
    # ========================================================================
    with tabs[4]:
        st.header("🔮 Predictions & Submission")
        
        if not st.session_state.models_trained:
            st.warning("⚠️ Please train models first in the 'Model Training' tab")
        else:
            results = st.session_state.training_results
            
            st.subheader("📥 Select Model for Submission")
            
            model_names = list(results.keys())
            selected_submission_model = st.selectbox("Choose Model:", model_names, key='submission_model')
            
            if selected_submission_model:
                test_predictions = results[selected_submission_model]['test']
                
                # Preview predictions
                st.subheader("🔍 Prediction Preview")
                
                df_test = st.session_state.df_test_fe
                preview_df = pd.DataFrame({
                    'id': df_test['id'].values[:100],
                    'loan_paid_back': test_predictions[:100]
                })
                
                st.dataframe(preview_df, use_container_width=True)
                
                # Statistics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Mean Prediction", f"{test_predictions.mean():.4f}")
                with col2:
                    st.metric("Min Prediction", f"{test_predictions.min():.4f}")
                with col3:
                    st.metric("Max Prediction", f"{test_predictions.max():.4f}")
                with col4:
                    st.metric("Std Deviation", f"{test_predictions.std():.4f}")
                
                # Prediction distribution
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=test_predictions, nbinsx=50,
                                          marker_color='lightgreen'))
                fig.update_layout(
                    title='Test Predictions Distribution',
                    xaxis_title='Predicted Probability',
                    yaxis_title='Count',
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Download submission
                st.subheader("💾 Download Submission File")
                
                submission_df = pd.DataFrame({
                    'id': df_test['id'].values,
                    'loan_paid_back': test_predictions
                })
                
                csv = submission_df.to_csv(index=False)
                
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f'submission_{selected_submission_model}.csv',
                    mime='text/csv',
                    type="primary"
                )
                
                # Download OOF predictions
                if 'oof' in results[selected_submission_model]:
                    st.subheader("💾 Download OOF Predictions")
                    
                    oof_df = pd.DataFrame({
                        'id': st.session_state.df_train_fe['id'].values,
                        'loan_paid_back': results[selected_submission_model]['oof']
                    })
                    
                    csv_oof = oof_df.to_csv(index=False)
                    
                    st.download_button(
                        label="📥 Download OOF CSV",
                        data=csv_oof,
                        file_name=f'oof_{selected_submission_model}.csv',
                        mime='text/csv'
                    )
    
    # ========================================================================
    # TAB 6: FEATURE IMPORTANCE
    # ========================================================================
    with tabs[5]:
        st.header("📊 Feature Importance Analysis")
        
        if not st.session_state.models_trained:
            st.warning("⚠️ Please train models first")
        else:
            st.info("📌 Feature importance visualization will be available after model training with importance extraction")
            
            # Placeholder for feature importance
            st.write("Feature importance analysis coming soon...")

if __name__ == "__main__":
    main()