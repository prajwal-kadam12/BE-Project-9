"""
Streamlit Web Application for Battery Health Monitoring

Interactive web interface for battery SOH prediction, RUL estimation,
CEEMDAN denoising visualization, and attention analysis.
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import logging
import warnings
from pathlib import Path
import sys
import os
import torch
import xml.etree.ElementTree as ET
from datetime import datetime
import re

# Suppress warnings for cleaner UI
warnings.filterwarnings('ignore')
logging.getLogger().setLevel(logging.ERROR)

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

try:
    from data.loader import BatteryDataLoader
    from preprocessing.preprocessing import BatteryPreprocessor, SlidingWindowGenerator
    from preprocessing.ceemdan import CEEMDANProcessor
    from models.palstm import PALSTM
    from evaluation.eval import BatteryEvaluator
    from models.baselines import BayesianBaseline
    from utils.mobile_diagnostics import AndroidDiagnostics, IPhoneDiagnostics
except ImportError as e:
    st.error(f"Import error: {e}")
    st.error("Please ensure all required modules are available in the Python path")
    st.stop()

# Page config
st.set_page_config(
    page_title="Battery Health Monitor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern web app layout
st.markdown("""
<style>
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Top Navigation Bar */
    .top-navbar {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 80px;
        background: linear-gradient(135deg, #17a2b8 0%, #10b981 100%);
        box-shadow: 0 4px 20px rgba(0,0,0,0.25);
        z-index: 999999;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 2rem;
        color: white;
    }
    
    .navbar-brand {
        font-size: 1.8rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        gap: 0.7rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .navbar-brand span:first-child {
        font-size: 2.2rem;
    }
    
    .navbar-right {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.95rem;
    }
    
    .navbar-item {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.5rem;
        padding: 0.6rem 0.9rem;
        border-radius: 10px;
        cursor: pointer;
        transition: all 0.3s ease;
        background: rgba(255,255,255,0.25);
        border: 2px solid rgba(255,255,255,0.4);
        position: relative;
        min-width: 45px;
        height: 45px;
    }
    
    .navbar-item:hover {
        background: rgba(255,255,255,0.35);
        transform: translateY(-3px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.2);
        border-color: rgba(255,255,255,0.5);
    }
    
    .navbar-item span:first-child {
        font-size: 1.6rem;
        filter: drop-shadow(0 2px 4px rgba(0,0,0,0.3));
    }
    
    .notification-badge {
        position: absolute;
        top: 2px;
        right: 2px;
        background: #ef4444;
        color: white;
        border-radius: 50%;
        width: 20px;
        height: 20px;
        font-size: 0.75rem;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        border: 2px solid white;
        box-shadow: 0 2px 6px rgba(0,0,0,0.3);
    }
    
    /* Main Content Padding for Top Navbar */
    .main .block-container {
        padding-top: 100px !important;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f9fafb 0%, #ffffff 100%);
        border-right: 1px solid #e5e7eb;
    }
    
    /* Main Content Area */
    .main {
        background: linear-gradient(135deg, #e0f2f1 0%, #b2dfdb 100%);
    }
    
    /* Page Title */
    .page-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #17a2b8 0%, #10b981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1.5rem;
        padding-bottom: 1rem;
        border-bottom: 3px solid #17a2b8;
    }
    
    /* Card Styling */
    .info-card {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        margin-bottom: 1.5rem;
        border: 1px solid rgba(23, 162, 184, 0.2);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .info-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    .card-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #0f766e;
        margin-bottom: 1rem;
    }
    
    /* Metric Cards Enhancement */
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
        color: #17a2b8;
    }
    
    /* Button Styling */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
</style>
""", unsafe_allow_html=True)


class BatteryMonitorApp:
    """Main Streamlit application class for battery health monitoring."""
    
    def __init__(self):
        """Initialize the application."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.preprocessor = None
        self.evaluator = BatteryEvaluator(figures_dir="temp_figures")
        
        # Initialize session state
        if 'uploaded_data' not in st.session_state:
            st.session_state.uploaded_data = None
        if 'processed_data' not in st.session_state:
            st.session_state.processed_data = None
        if 'model_loaded' not in st.session_state:
            st.session_state.model_loaded = False
        if 'current_page' not in st.session_state:
            st.session_state.current_page = 'Dashboard'
        if 'processing_options' not in st.session_state:
            st.session_state.processing_options = {
                'use_ceemdan': True,
                'scaler_type': 'minmax',
                'window_size': 15
            }
        if 'rul_params' not in st.session_state:
            st.session_state.rul_params = {
                'nominal_capacity': 2.0,
                'failure_threshold': 0.70
            }
        if 'show_notifications' not in st.session_state:
            st.session_state.show_notifications = False
        if 'show_user_info' not in st.session_state:
            st.session_state.show_user_info = False
    
    def _get_logo_base64(self, logo_path):
        """Convert logo image to base64 string."""
        import base64
        try:
            with open(logo_path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        except:
            return ""
    
    def get_battery_metrics(self, df):
        """
        Get battery health metrics from metadata or fallback to data analysis.
        
        Returns dict with:
        - design_capacity: Original battery capacity (Ah)
        - current_capacity: Latest measured capacity (Ah)
        - battery_health: Health percentage (0-100)
        - total_cycles: Total charge cycles
        - degradation: Capacity loss percentage
        - data_source: 'metadata' or 'estimated'
        """
        metadata = st.session_state.get('battery_metadata', {})
        
        # Check if dataframe is empty
        df_is_empty = df is None or len(df) == 0 or 'capacity' not in df.columns
        
        # Try to use metadata first (accurate for Windows reports)
        design_capacity = metadata.get('design_capacity_ah')
        current_capacity = metadata.get('full_charge_capacity_ah')
        
        # Validate metadata and fallback to dataframe if incomplete
        if design_capacity is None or design_capacity <= 0:
            if df_is_empty:
                # No data available, use safe defaults
                design_capacity = 1.0
                data_source = 'none'
            else:
                # Fallback: estimate design capacity from data
                design_capacity = df['capacity'].max()
                data_source = 'estimated'
        else:
            data_source = 'metadata'
        
        if current_capacity is None or current_capacity <= 0:
            if df_is_empty:
                # No data available, use safe defaults
                current_capacity = 0.0
            else:
                # Fallback: use last capacity reading from data
                current_capacity = df['capacity'].iloc[-1]
                if data_source == 'metadata':
                    data_source = 'partial_metadata'
        
        # Guard against division by zero
        if design_capacity <= 0:
            design_capacity = 1.0  # Prevent crash
            battery_health = 0.0
            degradation = 100.0
        else:
            battery_health = metadata.get('battery_health_pct', (current_capacity / design_capacity) * 100)
            degradation = ((design_capacity - current_capacity) / design_capacity) * 100
        
        # Get total cycles
        total_cycles = metadata.get('cycle_count')
        if total_cycles is None or total_cycles <= 0:
            if df_is_empty:
                total_cycles = 1  # Minimum 1 to prevent division by zero
            else:
                total_cycles = int(df['cycle'].iloc[-1]) if 'cycle' in df.columns else len(df)
        
        # Final safety check to prevent division by zero
        if total_cycles <= 0:
            total_cycles = 1
        
        return {
            'design_capacity': design_capacity,
            'current_capacity': current_capacity,
            'battery_health': battery_health,
            'total_cycles': total_cycles,
            'degradation': degradation,
            'data_source': data_source
        }
    
    def run(self):
        """Run the Streamlit application."""
        self.render_header()
        
        # Show dialogs if triggered
        self.show_notifications_dialog()
        self.show_user_info_dialog()
        
        self.render_sidebar()
        self.render_main_content()
    
    def render_header(self):
        """Render top navigation bar."""
        ist_time = pd.Timestamp.now(tz='Asia/Kolkata')
        current_time = ist_time.strftime('%H:%M')
        current_date = ist_time.strftime('%b %d')
        
        # Original navbar design with HTML
        st.markdown(f"""
        <div class="top-navbar">
            <div class="navbar-brand">
                <div style="display: flex; align-items: center; gap: 0.7rem;">
                    <div style="background: white; border-radius: 12px; padding: 0.3rem; display: flex; align-items: center; justify-content: center; width: 55px; height: 55px;">
                        <span style="font-size: 2.2rem;">🔋</span>
                    </div>
                    <div style="display: flex; flex-direction: column; line-height: 1.2;">
                        <span style="font-size: 1.8rem; color: white; font-weight: 700;">PowerInsight</span>
                        <span style="font-size: 0.85rem; opacity: 0.95; font-weight: 500; color: #fbbf24;">Battery Health Analytics</span>
                    </div>
                </div>
            </div>
            <div class="navbar-right">
                <div class="navbar-item" style="min-width: 120px;">
                    <span style="font-size: 1.2rem;">📅</span>
                    <span style="font-size: 0.9rem; font-weight: 500;">{current_date} • {current_time}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    
    def show_notifications_dialog(self):
        """Display notifications in a dialog/expander."""
        if st.session_state.show_notifications:
            st.markdown("---")
            st.markdown("### 🔔 Notifications")
            
            col1, col2 = st.columns([10, 1])
            with col2:
                if st.button("✖️", key="close_notifications"):
                    st.session_state.show_notifications = False
                    st.rerun()
            
            with col1:
                # Sample notifications
                notifications = [
                    {"icon": "✅", "title": "Data Uploaded Successfully", "desc": "Your battery data has been processed", "time": "2 min ago"},
                    {"icon": "⚠️", "title": "Battery Health Alert", "desc": "Current health is below 80%", "time": "1 hour ago"},
                    {"icon": "📊", "title": "Analysis Complete", "desc": "RUL prediction is ready to view", "time": "3 hours ago"}
                ]
                
                for notif in notifications:
                    st.markdown(f"""
                    <div style="background: white; padding: 1rem; margin: 0.5rem 0; border-radius: 10px; border-left: 4px solid #17a2b8;">
                        <div style="display: flex; align-items: center; gap: 0.5rem;">
                            <span style="font-size: 1.5rem;">{notif['icon']}</span>
                            <div>
                                <div style="font-weight: 600; color: #1f2937;">{notif['title']}</div>
                                <div style="font-size: 0.9rem; color: #6b7280;">{notif['desc']}</div>
                                <div style="font-size: 0.8rem; color: #9ca3af; margin-top: 0.2rem;">{notif['time']}</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("---")
    
    def show_user_info_dialog(self):
        """Display user information in a dialog/expander."""
        if st.session_state.show_user_info:
            st.markdown("---")
            st.markdown("### 👤 User Profile")
            
            col1, col2 = st.columns([10, 1])
            with col2:
                if st.button("✖️", key="close_user_info"):
                    st.session_state.show_user_info = False
                    st.rerun()
            
            with col1:
                # User information display
                st.markdown("""
                <div style="background: white; padding: 1.5rem; border-radius: 10px; margin-bottom: 1rem;">
                    <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem;">
                        <div style="background: linear-gradient(135deg, #17a2b8 0%, #10b981 100%); border-radius: 50%; width: 60px; height: 60px; display: flex; align-items: center; justify-content: center;">
                            <span style="font-size: 2rem; color: white;">👤</span>
                        </div>
                        <div>
                            <div style="font-size: 1.3rem; font-weight: 700; color: #1f2937;">Battery Monitor User</div>
                            <div style="color: #6b7280;">PowerInsight Platform</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # User stats
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Data Uploads", "1")
                with col_b:
                    data_available = st.session_state.uploaded_data is not None
                    st.metric("Active Sessions", "1" if data_available else "0")
                with col_c:
                    model_loaded = st.session_state.model_loaded
                    st.metric("Model Status", "Loaded" if model_loaded else "Not Loaded")
                
                st.markdown("#### Account Actions")
                col_x, col_y = st.columns(2)
                with col_x:
                    if st.button("⚙️ Go to Settings", key="user_goto_settings", use_container_width=True):
                        st.session_state.current_page = "Configuration"
                        st.session_state.show_user_info = False
                        st.rerun()
                with col_y:
                    if st.button("📊 Go to Dashboard", key="user_goto_dashboard", use_container_width=True):
                        st.session_state.current_page = "Dashboard"
                        st.session_state.show_user_info = False
                        st.rerun()
            
            st.markdown("---")
    
    def render_sidebar(self):
        """Render left sidebar navigation menu."""
        st.sidebar.title("📍 Navigation")
        
        # Main Menu Items
        menu_items = [
            ("📊 Dashboard", "Dashboard"),
            ("🔋 Battery Health Guide", "BatteryGuide"),
            ("📁 Battery Data", "Data"),
            ("📈 Analysis", "Analysis"),
            ("🔮 Predictions", "Predictions"),
            ("📱 Mobile Diagnostics", "MobileDiagnostics"),
            ("⚙️ Configuration", "Configuration")
        ]
        
        current_page = st.session_state.current_page
        
        for icon_label, page_name in menu_items:
            if st.sidebar.button(
                icon_label,
                key=f"nav_{page_name}",
                use_container_width=True,
                type="primary" if current_page == page_name else "secondary"
            ):
                st.session_state.current_page = page_name
                st.rerun()
        
        # Status section
        st.sidebar.markdown("### 📊 Status")
        
        status_col1, status_col2 = st.sidebar.columns(2)
        with status_col1:
            data_icon = "✅" if st.session_state.uploaded_data is not None else "❌"
            st.markdown(f"{data_icon} Data")
        with status_col2:
            model_icon = "✅" if st.session_state.model_loaded else "❌"
            st.markdown(f"{model_icon} Model")
    
    def render_back_button(self, target_page="Dashboard"):
        """Render a back button to navigate to previous page."""
        if st.button("⬅️ Back", key=f"back_to_{target_page}", use_container_width=False):
            st.session_state.current_page = target_page
            st.rerun()
        st.markdown("---")
    
    def render_main_content(self):
        """Render main content area based on current page selection."""
        current_page = st.session_state.current_page
        
        # Route to appropriate page
        if current_page == "Dashboard":
            self.render_dashboard_page()
        elif current_page == "BatteryGuide":
            self.render_battery_guide_page()
        elif current_page == "Data":
            self.render_data_page()
        elif current_page == "Analysis":
            self.render_analysis_page()
        elif current_page == "Predictions":
            self.render_predictions_page()
        elif current_page == "MobileDiagnostics":
            self.render_mobile_diagnostics_page()
        elif current_page == "Configuration":
            self.render_configuration_page()
        else:
            self.render_dashboard_page()
    
    def render_dashboard_page(self):
        """Render dashboard page with overview."""
        st.markdown('<div class="page-title">📊 Dashboard</div>', unsafe_allow_html=True)
        
        if st.session_state.uploaded_data is None:
            st.info("👋 Welcome! Please upload battery data or generate sample data from the sidebar to get started.")
            
            # Show getting started guide
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 🚀 Getting Started")
                st.markdown("""
                1. Upload your battery data CSV file
                2. Or generate sample data for testing
                3. Navigate to different sections using the sidebar
                4. Load a trained model for predictions
                """)
            
            with col2:
                st.markdown("### 📋 Features")
                st.markdown("""
                - **SOH Prediction**: State of Health estimation
                - **RUL Estimation**: Remaining Useful Life prediction  
                - **CEEMDAN Denoising**: Advanced signal processing
                - **Interactive Visualizations**: Explore your data
                """)
            
            # Battery Health Check Guide Card
            st.markdown("---")
            st.markdown("### 🔋 Need to Check Your Battery Health?")
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if st.button("📖 Open Battery Health Check Guide", use_container_width=True, type="primary"):
                    st.session_state.current_page = "BatteryGuide"
                    st.rerun()
                st.caption("Learn how to check your laptop/device battery health and collect data for prediction")
            
            return
        
        df = st.session_state.uploaded_data
        
        # Process data if needed
        if st.session_state.processed_data is None:
            with st.spinner("Processing data..."):
                self.process_data(df)
        
        # Get battery health metrics using centralized helper
        metrics = self.get_battery_metrics(df)
        design_capacity = metrics['design_capacity']
        current_capacity = metrics['current_capacity']
        battery_health = metrics['battery_health']
        total_cycles = metrics['total_cycles']
        degradation_pct = metrics['degradation']
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Cycles", total_cycles)
        
        with col2:
            st.metric("Design Capacity", f"{design_capacity:.3f} Ah",
                     help="Original battery capacity when new")
        
        with col3:
            st.metric("Current Capacity", f"{current_capacity:.3f} Ah",
                     help="Latest measured capacity")
        
        with col4:
            health_status = "Good" if battery_health > 80 else "Fair" if battery_health > 70 else "Poor"
            st.metric("Health", f"{health_status} ({battery_health:.1f}%)")
        
        st.markdown("---")
        
        # Main Chart
        st.markdown("### 📉 Capacity Trend")
        self.render_capacity_analysis()
        
        # Quick Stats
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Summary")
            degradation_ah = design_capacity - current_capacity
            st.write(f"**Total Degradation:** {degradation_ah:.3f} Ah ({degradation_pct:.1f}%)")
            # Guard against division by zero
            avg_per_cycle = degradation_ah / total_cycles if total_cycles > 0 else 0.0
            st.write(f"**Average per Cycle:** {avg_per_cycle:.4f} Ah")
            st.write(f"**Capacity Retention:** {battery_health:.1f}%")
        
        with col2:
            if st.session_state.model_loaded:
                st.markdown("### 🔮 Quick Prediction")
                predictions_data = self.generate_predictions()
                if predictions_data and 'rul_cycles' in predictions_data:
                    rul = predictions_data['rul_cycles']
                    st.metric("Estimated RUL", f"{rul} cycles")
                    if rul > 30:
                        st.write(f"Approximately {rul//30} month(s)")
                    else:
                        st.write(f"Approximately {rul} day(s)")
            else:
                st.info("💡 Load a model to see predictions")
    
    @staticmethod
    def estimate_mobile_lifespan(cycle_count, daily_cycles, max_cycles_rated, battery_health_pct):
        """
        Estimate how much battery life is left in days / months / years.

        Returns a dict with cycles_used, cycles_remaining, days_remaining,
        months_remaining, years_remaining, and total_expected_days.
        """
        cycle_count = max(0, int(cycle_count or 0))
        daily_cycles = max(0.1, float(daily_cycles or 1.0))
        max_cycles_rated = max(100, int(max_cycles_rated or 800))

        # Cycles left based on the rated max for the device
        cycles_remaining_by_rating = max(0, max_cycles_rated - cycle_count)

        # Cycles left based on health threshold (replace at ~70%)
        # Estimate degradation per cycle from current health
        if cycle_count > 10 and battery_health_pct is not None and battery_health_pct < 100:
            degradation_per_cycle = (100 - battery_health_pct) / cycle_count
            if degradation_per_cycle > 0:
                cycles_until_70 = max(0, (battery_health_pct - 70) / degradation_per_cycle)
            else:
                cycles_until_70 = cycles_remaining_by_rating
        else:
            cycles_until_70 = cycles_remaining_by_rating

        # Use the more conservative estimate
        cycles_remaining = int(min(cycles_remaining_by_rating, cycles_until_70))

        days_remaining = cycles_remaining / daily_cycles
        months_remaining = days_remaining / 30.44
        years_remaining = days_remaining / 365.25

        total_expected_days = max_cycles_rated / daily_cycles

        return {
            'cycles_used': cycle_count,
            'cycles_remaining': cycles_remaining,
            'max_cycles_rated': max_cycles_rated,
            'days_remaining': int(round(days_remaining)),
            'months_remaining': round(months_remaining, 1),
            'years_remaining': round(years_remaining, 2),
            'total_expected_days': int(round(total_expected_days)),
        }

    def render_mobile_lifespan_summary(self, platform, health_pct, cycle_count,
                                        daily_cycles, max_cycles_rated, age_days=None):
        """Show a unified results card for mobile battery health and lifespan."""
        # Status colour
        if health_pct >= 90:
            status, status_color, status_bg, status_emoji = "Excellent", "#065f46", "#d1fae5", "🟢"
        elif health_pct >= 80:
            status, status_color, status_bg, status_emoji = "Good", "#92400e", "#fef3c7", "🟡"
        elif health_pct >= 70:
            status, status_color, status_bg, status_emoji = "Fair", "#9a3412", "#fed7aa", "🟠"
        else:
            status, status_color, status_bg, status_emoji = "Poor", "#991b1b", "#fecaca", "🔴"

        st.markdown(
            f"""
            <div style="background: {status_bg}; padding: 1.5rem; border-radius: 10px; margin-bottom: 1rem;">
                <h3 style="margin: 0; color: {status_color};">{status_emoji} {platform} Battery Status: {status}</h3>
                <p style="margin: 0.5rem 0 0 0; color: {status_color}; font-size: 1.05rem;">
                    Health is at <strong>{health_pct:.1f}%</strong> after <strong>{cycle_count}</strong> charge cycles.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        life = self.estimate_mobile_lifespan(cycle_count, daily_cycles, max_cycles_rated, health_pct)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Battery Health", f"{health_pct:.1f}%")
        c2.metric("Cycles Used", f"{life['cycles_used']} / {life['max_cycles_rated']}")
        c3.metric("Cycles Remaining", life['cycles_remaining'])
        c4.metric("Avg / day", f"{daily_cycles:.2f} cycles")

        st.markdown("#### ⏳ Estimated Remaining Battery Life")
        l1, l2, l3 = st.columns(3)
        l1.metric("Days", life['days_remaining'])
        l2.metric("Months", life['months_remaining'])
        l3.metric("Years", life['years_remaining'])

        if age_days is not None and age_days > 0:
            age_years = age_days / 365.25
            st.caption(
                f"📅 Battery is approximately **{int(age_days)} days "
                f"(~{age_years:.1f} years)** old. Total expected lifetime at your "
                f"usage rate: ~{life['total_expected_days']} days "
                f"(~{life['total_expected_days']/365.25:.1f} years)."
            )
        else:
            st.caption(
                f"📅 Total expected lifetime at your usage rate: "
                f"~{life['total_expected_days']} days "
                f"(~{life['total_expected_days']/365.25:.1f} years)."
            )

        # Warnings
        if life['cycles_remaining'] <= 50:
            st.error("🚨 Battery is near end-of-life — plan for a replacement soon.")
        elif life['cycles_remaining'] <= 150:
            st.warning("⚠️ Battery has limited life left — start budgeting for a replacement.")

        return health_pct

    def render_mobile_diagnostics_page(self):
        """Render mobile device diagnostics page."""
        st.markdown('<div class="page-title">📱 Mobile Diagnostics</div>', unsafe_allow_html=True)
        self.render_back_button()

        st.markdown("""
        <div style="background: linear-gradient(135deg, #f6d365 0%, #fda085 100%);
                    padding: 2rem; border-radius: 10px; color: white; margin-bottom: 1.5rem;">
            <h2 style="margin: 0; color: white;">Mobile Battery Health Check</h2>
            <p style="margin: 0.5rem 0 0 0; color: #fff; font-size: 1.1rem;">
                Check your phone's battery health, estimate its remaining life in
                days/months/years, and get personalised care tips.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "🔌 **USB-only check.** Plug your phone into a laptop, run the small helper "
            "script we provide, then paste / upload its result here. The cloud server "
            "itself can't see your USB port — but the script does, so the result is real."
        )

        with st.expander("🛡️ Battery Care Tips (always available — no check needed)", expanded=False):
            st.markdown(
                """
                **✅ Do**
                - Keep charge between **20% and 80%** for daily use.
                - Use the **original charger** or a certified one with the right wattage.
                - Keep your phone **cool** — avoid hot cars, sun, and gaming while fast-charging.
                - Update the OS regularly — vendors improve charging behaviour.

                **⛔ Don't**
                - **Don't drain to 0%** repeatedly — deep discharges damage Li-ion cells.
                - **Don't leave it plugged in at 100% all night** every night if you can avoid it.
                - **Don't use cheap chargers / damaged cables** — voltage spikes shorten life.
                - **Don't ignore swelling, sudden shutdowns or heat** — get the battery checked.

                Run the USB scan below to get **personalised** advice for your device.
                """
            )

        # Track latest result so the care guidance below can adapt to it
        last_result = None

        tab1, tab2 = st.tabs(["🤖 Android (USB)", "🍎 iPhone (USB)"])

        with tab1:
            st.markdown("### 🤖 Android Battery Check (USB)")
            android_result = self._render_usb_scan_block(
                platform_key="android",
                instructions_md=(
                    "**Step 1 — Install ADB on the laptop your phone is plugged into:**\n"
                    "- **Windows:** download **Android Platform Tools** from "
                    "[developer.android.com](https://developer.android.com/tools/releases/platform-tools), "
                    "unzip it, and add the folder to your `PATH` (or just `cd` into it)\n"
                    "- **macOS:** `brew install android-platform-tools`\n"
                    "- **Linux:** `sudo apt install android-tools-adb`\n\n"
                    "**Step 2 — Enable USB Debugging on the phone:**\n"
                    "1. Settings → About phone → tap **Build number** 7 times to unlock Developer Options.\n"
                    "2. Settings → Developer options → turn on **USB debugging**.\n"
                    "3. Plug the phone into the laptop and tap **Allow** on the prompt.\n"
                    "4. Verify with `adb devices` — your phone should appear as `device`.\n\n"
                    "**Step 3 — Download and run the helper script:**\n"
                    "Use the **⬇️ Download** button below, save it next to where you'll run it, then:\n"
                    "```bash\n"
                    "python fetch_mobile_battery.py --android -o battery.json\n"
                    "```\n"
                    "**Step 4 — Bring the result back here:**\n"
                    "Either paste the JSON the script printed, or upload the saved `battery.json` "
                    "in the box below, then click **🔍 Analyse from USB scan**."
                ),
                default_brand="Samsung",
                rated_map={
                    "Samsung": 1000, "Google Pixel": 1000, "OnePlus": 1000,
                    "Xiaomi / Redmi": 800, "Motorola": 800,
                    "Nothing": 1000, "Other Android": 800,
                },
            )
            last_result = android_result if android_result is not None else last_result

        with tab2:
            st.markdown("### 🍎 iPhone Battery Check (USB)")
            iphone_result = self._render_usb_scan_block(
                platform_key="iphone",
                instructions_md=(
                    "**Step 1 — Prepare the laptop:**\n"
                    "- **Windows:** install **iTunes** from apple.com (it ships Apple's USB drivers)\n"
                    "- **macOS:** nothing extra needed\n"
                    "- **Linux:** `sudo apt install usbmuxd libimobiledevice-utils`\n"
                    "- Then on any OS: `pip install pymobiledevice3`\n\n"
                    "**Step 2 — Trust the computer:**\n"
                    "1. Plug the iPhone in with the original Lightning / USB-C cable.\n"
                    "2. Unlock the iPhone.\n"
                    "3. Tap **Trust this Computer** on the prompt and enter your passcode.\n\n"
                    "**Step 3 — Download and run the helper script:**\n"
                    "Use the **⬇️ Download** button below, save it next to where you'll run it, then:\n"
                    "```bash\n"
                    "python fetch_mobile_battery.py --iphone -o battery.json\n"
                    "```\n"
                    "**Step 4 — Bring the result back here:**\n"
                    "Either paste the JSON the script printed, or upload the saved `battery.json` "
                    "in the box below, then click **🔍 Analyse from USB scan**."
                ),
                default_brand="iPhone 11–14",
                rated_map={
                    "iPhone 15 / 16 (newer)": 1000,
                    "iPhone 11–14": 800,
                    "iPhone X / XR / XS": 500,
                    "iPhone 8 / SE / older": 500,
                },
            )
            last_result = iphone_result if iphone_result is not None else last_result

        # Auto-show battery care guidance, tailored to the latest result if any
        st.markdown("---")
        self.render_battery_care_guidance(last_result, None, device_type="mobile")

    def _render_usb_scan_block(self, platform_key, instructions_md,
                                default_brand, rated_map):
        """
        UI for the USB-scan workflow: show local-script instructions, accept
        the JSON output (paste or upload), parse it, and run the analysis.

        Returns the analysed health % (or None if nothing was parsed).
        """
        import json as _json

        st.warning(
            "🔒 The cloud server has no USB port. Run the small helper script "
            "**on the laptop your phone is plugged into**, then bring the result here."
        )

        with st.expander("📥 Step-by-step setup", expanded=True):
            st.markdown(instructions_md)

            # Show the script source so the user can copy if they don't have the repo
            try:
                script_path = Path(__file__).parent.parent / "tools" / "fetch_mobile_battery.py"
                if script_path.exists():
                    with open(script_path, "r", encoding="utf-8") as f:
                        st.download_button(
                            "⬇️ Download fetch_mobile_battery.py",
                            data=f.read(),
                            file_name="fetch_mobile_battery.py",
                            mime="text/x-python",
                            key=f"dl_script_{platform_key}",
                        )
            except Exception:
                pass

        st.markdown("#### 📋 Paste the script's JSON output")
        c_paste, c_upload = st.columns(2)
        with c_paste:
            pasted = st.text_area(
                "JSON result",
                height=180,
                placeholder='Paste the output of fetch_mobile_battery.py here...',
                key=f"usb_paste_{platform_key}",
            )
        with c_upload:
            uploaded = st.file_uploader(
                "…or upload battery.json",
                type=["json"],
                key=f"usb_upload_{platform_key}",
            )

        # Optional context the user can add for richer lifespan estimate
        st.markdown("#### 🛠️ Extra context (used for lifespan estimate)")
        c1, c2, c3 = st.columns(3)
        with c1:
            brand = st.selectbox(
                "Model family", list(rated_map.keys()),
                index=list(rated_map.keys()).index(default_brand),
                key=f"usb_brand_{platform_key}",
            )
        with c2:
            age_months = st.number_input(
                "Battery age (months)", min_value=0, max_value=120, value=12, step=1,
                key=f"usb_age_{platform_key}",
            )
        with c3:
            daily_cycles = st.number_input(
                "Avg cycles / day", min_value=0.1, max_value=5.0, value=1.0, step=0.1,
                key=f"usb_daily_{platform_key}",
            )

        if not st.button("🔍 Analyse from USB scan", type="primary",
                         key=f"btn_usb_analyse_{platform_key}"):
            return None

        # Parse the input
        raw = None
        if uploaded is not None:
            try:
                raw = _json.loads(uploaded.read().decode("utf-8"))
            except Exception as e:
                st.error(f"Could not read the uploaded file: {e}")
                return None
        elif pasted and pasted.strip():
            try:
                raw = _json.loads(pasted)
            except Exception as e:
                st.error(f"Pasted content isn't valid JSON: {e}")
                return None
        else:
            st.warning("Paste the JSON or upload the file before analysing.")
            return None

        if isinstance(raw, dict) and raw.get("error"):
            st.error(f"❌ Script reported an error: {raw['error']}")
            if raw.get("hint"):
                st.info(raw["hint"])
            return None

        # Pull out usable numbers regardless of platform
        computed = (raw or {}).get("computed", {}) or {}
        battery = (raw or {}).get("battery", {}) or {}
        device = (raw or {}).get("device", {}) or {}

        health_pct = computed.get("battery_health_pct")
        cycle_count = computed.get("cycle_count")

        # Last-resort fallback: try other common keys the script may expose
        if health_pct is None:
            for k in ("battery_health", "health", "maximum_capacity",
                      "appleraw_maxcapacity", "max_capacity"):
                v = battery.get(k)
                if v is not None:
                    try:
                        health_pct = float(v)
                        break
                    except Exception:
                        continue

        if health_pct is None:
            st.error(
                "🚫 The scan didn't include a battery-health value for this device. "
                "Some Android kernels and pre-iOS-17 iPhones don't expose this number "
                "over USB. The raw data is below — open it to confirm."
            )
            with st.expander("🔍 Raw scan data", expanded=True):
                st.json(raw)
            st.info(
                "👉 Try the scan on a different OS (e.g. macOS often gets more iPhone "
                "fields than Windows), or update your phone to the latest OS version "
                "and re-run the script. You can also read the values manually from "
                "your phone's Settings — see the **Battery Health Guide** in the sidebar."
            )
            return None

        cycle_count = int(cycle_count or 0)

        # Friendly device name
        platform_name = device.get("model") or device.get("device_name") or brand
        st.success(f"✅ Parsed scan from **{platform_name}**.")

        c_d, c_b = st.columns(2)
        with c_d:
            st.markdown("#### 📱 Device")
            st.json(device)
        with c_b:
            st.markdown("#### 🔋 Battery")
            st.json(battery)

        self.render_mobile_lifespan_summary(
            platform=platform_name,
            health_pct=float(health_pct),
            cycle_count=cycle_count,
            daily_cycles=daily_cycles,
            max_cycles_rated=rated_map[brand],
            age_days=age_months * 30.44,
        )
        return float(health_pct)

    def render_battery_care_guidance(self, battery_health=None, total_cycles=None, device_type="laptop"):
        """
        Auto-displayed precautions and care tips shown right after a battery check.

        The guidance adapts to the measured battery health so the user gets
        the most relevant advice for their battery's current condition.
        """
        st.markdown("### 🛡️ Battery Care & Precautions")

        # Status-aware headline message
        if battery_health is None:
            headline_bg = "#e0f2fe"
            headline_color = "#075985"
            headline_icon = "💡"
            headline_text = (
                "Follow these everyday precautions to keep your battery healthy and "
                "extend its remaining useful life."
            )
        elif battery_health >= 90:
            headline_bg = "#d1fae5"
            headline_color = "#065f46"
            headline_icon = "✅"
            headline_text = (
                f"Your battery is in excellent shape ({battery_health:.1f}%). "
                "Keep using these habits to preserve it for as long as possible."
            )
        elif battery_health >= 80:
            headline_bg = "#fef3c7"
            headline_color = "#92400e"
            headline_icon = "🟡"
            headline_text = (
                f"Battery health is good ({battery_health:.1f}%). A few small habit "
                "changes can noticeably slow further degradation."
            )
        elif battery_health >= 70:
            headline_bg = "#fed7aa"
            headline_color = "#9a3412"
            headline_icon = "🟠"
            headline_text = (
                f"Battery health is fair ({battery_health:.1f}%). Please follow the "
                "precautions below carefully to avoid faster wear."
            )
        else:
            headline_bg = "#fecaca"
            headline_color = "#991b1b"
            headline_icon = "🔴"
            headline_text = (
                f"Battery health is poor ({battery_health:.1f}%). Strict care is "
                "recommended, and you should plan for a replacement soon."
            )

        st.markdown(
            f"""
            <div style="background: {headline_bg}; padding: 1rem 1.25rem;
                        border-radius: 10px; margin-bottom: 1rem;
                        border-left: 5px solid {headline_color};">
                <p style="margin: 0; color: {headline_color}; font-size: 1.05rem;">
                    {headline_icon} {headline_text}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Core do/don't guidance — always shown
        col_do, col_dont = st.columns(2)

        with col_do:
            st.markdown("#### ✅ Do")
            st.markdown(
                """
- **Keep charge between 20% and 80%** for daily use.
- **Unplug once fully charged** if you sit at a desk all day, or enable a charge limit (e.g. 80%) in your laptop's battery settings.
- **Use the original or a certified charger** with the correct wattage.
- **Keep your laptop cool** — use it on a hard, flat surface so vents aren't blocked.
- **Update your OS and battery firmware** regularly; vendors often improve charging behavior.
- **Calibrate occasionally** (about once every 1–2 months): full charge → use down to ~10% → full charge again.
                """
            )

        with col_dont:
            st.markdown("#### ⛔ Don't")
            st.markdown(
                """
- **Don't leave it plugged in at 100% for days** while running heavy workloads.
- **Don't let it drain to 0%** repeatedly — deep discharges damage Li-ion cells.
- **Avoid extreme temperatures** (below 0°C / above 35°C, or hot cars and direct sun).
- **Don't use cheap or damaged chargers / cables** — voltage spikes shorten battery life.
- **Don't run heavy games / rendering on battery** for long periods if you can plug in.
- **Don't ignore swelling, heat, or sudden shutdowns** — stop using and get it checked.
                """
            )

        # Status-specific recommended action
        if battery_health is not None:
            st.markdown("#### 🎯 Recommended Action For You")
            if battery_health >= 90:
                st.success(
                    "Maintain your current habits. Re-check your battery every "
                    "1–2 months to track health over time."
                )
            elif battery_health >= 80:
                st.info(
                    "Enable an 80% charge limit if your laptop supports it, and "
                    "avoid keeping it plugged in 24/7. Re-check monthly."
                )
            elif battery_health >= 70:
                st.warning(
                    "Reduce heat exposure, stop charging overnight, and use a charge "
                    "limiter. Consider checking warranty status and pricing a "
                    "replacement battery."
                )
            else:
                st.error(
                    "Plan a battery replacement soon. In the meantime, keep the "
                    "laptop plugged in for heavy work, avoid full discharges, and "
                    "back up your data — aging batteries can fail suddenly."
                )

            if total_cycles is not None and total_cycles >= 500:
                st.info(
                    f"ℹ️ You're at **{total_cycles} charge cycles**. Most laptop "
                    "batteries are rated for 500–1000 cycles before noticeable "
                    "degradation — extra care will go a long way from here."
                )

        # Quick reference expander with deeper tips
        with st.expander("📚 More tips: storage, travel & long-term care"):
            st.markdown(
                """
**If you store the laptop unused for weeks:**
- Charge it to about **50%** before storing — not 0% and not 100%.
- Power it off and store in a **cool, dry place** (15–25°C is ideal).
- Top it back up to ~50% every **2–3 months**.

**Travel & flights:**
- Carry the laptop in **carry-on**, not checked baggage.
- Don't leave it in a hot car, by a window, or near a heater.

**Software-side care:**
- Lower screen brightness and turn off keyboard backlight when not needed.
- Close background apps and browser tabs you aren't using.
- Use **Battery Saver / Low Power mode** when below 20%.

**When to replace:**
- Battery health below **70–75%**, frequent shutdowns, very short runtime, or any **physical swelling** are clear signs it's time for a new battery.
                """
            )

    def render_data_page(self):
        """Render battery data page."""
        st.markdown('<div class="page-title">📁 Battery Data</div>', unsafe_allow_html=True)
        self.render_back_button()
        
        if st.session_state.uploaded_data is None:
            # Show upload instructions when no data
            st.markdown("""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 2rem; border-radius: 10px; color: white; margin-bottom: 2rem;">
                <h2 style="margin: 0; color: white;">🔋 Check Your Laptop Battery Health</h2>
                <p style="margin: 0.5rem 0 0 0; color: #f0f0f0; font-size: 1.1rem;">
                    Upload your Windows battery report and get instant health analysis!
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Simple 3-step guide
            st.markdown("## 📋 How It Works - 3 Simple Steps")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("""
                <div style="background: #f0f9ff; padding: 1.5rem; border-radius: 10px; text-align: center;">
                    <h3>⚡ Step 1</h3>
                    <p><strong>Generate Battery Report</strong></p>
                    <p style="font-size: 0.9rem;">Run command in CMD</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div style="background: #f0fdf4; padding: 1.5rem; border-radius: 10px; text-align: center;">
                    <h3>📤 Step 2</h3>
                    <p><strong>Upload HTML File</strong></p>
                    <p style="font-size: 0.9rem;">Upload battery-report.html</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown("""
                <div style="background: #fef3c7; padding: 1.5rem; border-radius: 10px; text-align: center;">
                    <h3>✅ Step 3</h3>
                    <p><strong>Get Results</strong></p>
                    <p style="font-size: 0.9rem;">See battery health instantly</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Detailed Windows Instructions
            st.markdown("### ⚡ Step 1: Generate Your Battery Report (Windows)")
            
            col_inst1, col_inst2 = st.columns([3, 2])
            
            with col_inst1:
                st.markdown("""
                **📝 Instructions (English):**
                1. Press **Windows key** and type `cmd`
                2. Right-click on **Command Prompt** → **"Run as Administrator"**
                3. Copy and run this command:
                """)
                
                cmd_command = "powercfg /batteryreport"
                st.code(cmd_command, language="bash")
                
                st.markdown("""
                4. Windows will create `battery-report.html`
                5. Find it in: `C:\\Users\\<YourName>\\battery-report.html`
                6. Upload that file below!
                """)
            
            with col_inst2:
                st.markdown("""
                **📝 निर्देश (हिंदी):**
                1. **Windows key** दबाएं और `cmd` टाइप करें
                2. **Command Prompt** पर राइट-क्लिक → **"Run as Administrator"**
                3. यह command चलाएं:
                """)
                st.code(cmd_command, language="bash")
                st.markdown("""
                4. `battery-report.html` बनेगी
                5. Location: `C:\\Users\\<YourName>\\`
                6. वह file यहाँ upload करें!
                """)
            
            st.markdown("---")
            
            # Upload section
            st.markdown("### 📤 Step 2: Upload Your Battery Report")
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("**Upload your battery-report.html file here:**")
                
                uploaded_file_main = st.file_uploader(
                    "Drag and drop your battery-report.html file or click Browse",
                    type=['html', 'htm', 'xml', 'csv', 'txt', 'data', 'xlsx', 'xls', 'json'],
                    help="Primary: battery-report.html from Windows | Also accepts: CSV, Excel, JSON",
                    key="main_data_uploader"
                )
                
                if uploaded_file_main is not None:
                    loaded_data = self.load_uploaded_data(uploaded_file_main)
                    if loaded_data is not None:
                        st.session_state.uploaded_data = loaded_data
                        st.success("✅ Data loaded successfully!")
                        st.rerun()
                
                st.success("✅ **After upload, you'll instantly get:**")
                st.markdown("""
                - 🔋 **Battery Health %** - Current vs Design capacity
                - 📊 **Condition Status** - Excellent/Good/Fair/Poor (color-coded)
                - 📈 **Usage Patterns** - Degradation trends over time
                - 🔮 **Remaining Life** - Predicted battery lifespan
                - ⚡ **Cycle Count** - Total charge-discharge cycles
                """)
            
            with col2:
                st.markdown("### ℹ️ Need Help?")
                st.info("""
                **Can't find battery-report.html?**
                
                Look in:
                `C:\\Users\\YourName\\`
                
                It will be named:
                `battery-report.html`
                """)
                
                st.info("""
                **Alternative:** You can also upload CSV files with battery data in format:
                ```
                cycle,capacity
                1,2.00
                2,1.98
                ```
                """)
            
            st.markdown("---")
            
            # De-emphasize sample data
            with st.expander("🧪 Advanced: Try Sample Data (Testing Only)", expanded=False):
                st.warning("⚠️ **Note:** This generates synthetic/fake data for testing the app interface only. For your real laptop battery health, use the Windows battery report above!")
                if st.button("Generate Sample Data (Demo Purpose)", use_container_width=True):
                    sample_data = self.generate_sample_data()
                    st.session_state.uploaded_data = sample_data
                    st.success("Sample data generated! (This is NOT your real battery data)")
                    st.rerun()

            st.markdown("---")

            # How to read battery numbers manually on each OS
            st.markdown("### 🔍 How to Read Your Battery Numbers Manually")
            st.caption(
                "Even without uploading the report, here's how to see your laptop battery's "
                "design capacity, full-charge capacity and cycle count yourself."
            )
            os_tab1, os_tab2, os_tab3 = st.tabs(["🪟 Windows", "🍎 macOS", "🐧 Linux"])
            with os_tab1:
                st.markdown(
                    """
                    1. Press **Win + R**, type `cmd`, press **Ctrl + Shift + Enter** (Run as administrator).
                    2. Type:
                       ```bat
                       powercfg /batteryreport /output "%USERPROFILE%\\battery-report.html"
                       ```
                    3. Open `battery-report.html` from your user folder.
                    4. Look at the **Installed batteries** section:
                       - **Design Capacity** — what your battery was rated for when new
                       - **Full Charge Capacity** — what it actually holds today
                       - **Cycle Count** — how many full charges it has done
                    5. **Battery Health %** = (Full Charge Capacity ÷ Design Capacity) × 100
                    """
                )
            with os_tab2:
                st.markdown(
                    """
                    1. Hold **Option ⌥** and click the **Apple menu → System Information**.
                    2. In the sidebar choose **Power**.
                    3. Under **Battery Information** read:
                       - **Cycle Count**
                       - **Condition** (Normal / Service Recommended)
                       - **Maximum Capacity** *(macOS Sonoma+: also shown in System Settings → Battery → Battery Health → ⓘ)*
                    4. Or open Terminal and run:
                       ```bash
                       system_profiler SPPowerDataType | grep -E "Cycle Count|Condition|Maximum Capacity"
                       ```
                    """
                )
            with os_tab3:
                st.markdown(
                    """
                    1. Open a terminal.
                    2. Run:
                       ```bash
                       upower -i $(upower -e | grep BAT) | grep -E "energy-full|energy-full-design|capacity|cycle"
                       ```
                    3. Read:
                       - **energy-full-design** — design capacity
                       - **energy-full** — current full-charge capacity
                       - **capacity** — % health (Linux already calculates it)
                       - **cycle-count** — total cycles
                    4. Or install **GNOME Power Statistics**: `sudo apt install gnome-power-manager`.
                    """
                )

            st.markdown("---")

            # Always show care guidance — even before any data is uploaded
            self.render_battery_care_guidance(None, None, device_type="laptop")

            return
        
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        # Calculate instant battery health analysis using metadata when available
        metadata = st.session_state.get('battery_metadata', {})
        
        if metadata and 'design_capacity_ah' in metadata:
            # Use metadata design capacity (correct for Windows reports and CSV)
            design_capacity = metadata['design_capacity_ah']
            current_capacity = metadata['full_charge_capacity_ah']
            battery_health = metadata.get('battery_health_pct', (current_capacity / design_capacity) * 100)
            total_cycles = metadata.get('cycle_count', int(df['cycle'].iloc[-1]) if 'cycle' in df.columns else len(df))
        else:
            # Fallback to old method for backward compatibility (sample data, etc.)
            design_capacity = df['capacity'].max()  # Use max as design capacity estimate
            current_capacity = df['capacity'].iloc[-1]
            battery_health = (current_capacity / design_capacity) * 100
            total_cycles = len(df)
            st.warning("⚠️ Design capacity estimated from data. For accurate results, upload a Windows battery report.")
        
        # Status determination
        if battery_health >= 90:
            status = "Excellent"
            status_color = "🟢"
            status_bg = "#d1fae5"
        elif battery_health >= 80:
            status = "Good"
            status_color = "🟡"
            status_bg = "#fef3c7"
        elif battery_health >= 70:
            status = "Fair"
            status_color = "🟠"
            status_bg = "#fed7aa"
        else:
            status = "Poor"
            status_color = "🔴"
            status_bg = "#fecaca"
        
        # Instant Analysis Summary
        st.markdown("### ⚡ Instant Battery Analysis")
        st.markdown(f"""
        <div style="background: {status_bg}; padding: 1.5rem; border-radius: 10px; margin-bottom: 1rem;">
            <h3 style="margin: 0; color: #1f2937;">{status_color} Battery Status: {status}</h3>
            <p style="margin: 0.5rem 0 0 0; color: #4b5563; font-size: 1.1rem;">
                Your battery health is at <strong>{battery_health:.1f}%</strong> after <strong>{total_cycles}</strong> charge cycles
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Battery Health", f"{battery_health:.1f}%", 
                     help="Current capacity vs original capacity")
        
        with col2:
            st.metric("Current Capacity", f"{current_capacity:.3f} Ah",
                     help="Latest capacity measurement")
        
        with col3:
            st.metric("Total Cycles", total_cycles,
                     help="Number of charge cycles recorded")
        
        with col4:
            degradation = ((design_capacity - current_capacity) / design_capacity) * 100
            st.metric("Degradation", f"{degradation:.1f}%",
                     delta=f"-{degradation:.1f}%", delta_color="inverse",
                     help="Total capacity loss")
        
        st.markdown("---")
        
        # Battery Care Guidance & Precautions (auto-shown after every check)
        self.render_battery_care_guidance(battery_health, total_cycles)
        
        st.markdown("---")
        
        # Data Info
        st.markdown("### 📊 Dataset Information")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            st.metric("Cycle Range", f"{df['cycle'].iloc[0]} - {df['cycle'].iloc[-1]}")
        
        st.markdown("---")
        
        # Data Preview
        st.markdown("### 📋 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("---")
        
        # Raw vs Denoised Comparison
        if processed_df is not None:
            st.markdown("### 🔧 Signal Processing Comparison")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Raw Signal**")
                fig_raw = go.Figure()
                fig_raw.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=df['capacity'],
                    mode='lines+markers',
                    name='Raw',
                    line=dict(color='#3b82f6', width=2),
                    marker=dict(size=3)
                ))
                fig_raw.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=350
                )
                st.plotly_chart(fig_raw, use_container_width=True)
                st.metric("Std Dev", f"{df['capacity'].std():.4f} Ah")
            
            with col2:
                st.markdown("**Denoised Signal (CEEMDAN)**")
                fig_denoised = go.Figure()
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=processed_df['capacity_denoised'],
                    mode='lines',
                    name='Denoised',
                    line=dict(color='#10b981', width=3)
                ))
                fig_denoised.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=350
                )
                st.plotly_chart(fig_denoised, use_container_width=True)
                st.metric("Std Dev", f"{processed_df['capacity_denoised'].std():.4f} Ah")
        
        st.markdown("---")
        
        # Statistical Summary
        st.markdown("### 📈 Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
    
    def render_analysis_page(self):
        """Render analysis page."""
        st.markdown('<div class="page-title">📈 Analysis</div>', unsafe_allow_html=True)
        self.render_back_button()
        
        if st.session_state.uploaded_data is None:
            st.warning("⚠️ No data loaded. Please upload or collect data from the sidebar.")
            return
        
        df = st.session_state.uploaded_data
        
        if st.session_state.processed_data is None:
            with st.spinner("Processing data..."):
                self.process_data(df)
        
        processed_df = st.session_state.processed_data
        
        # Get battery health metrics using centralized helper
        metrics = self.get_battery_metrics(df)
        design_capacity = metrics['design_capacity']
        current_capacity = metrics['current_capacity']
        battery_health = metrics['battery_health']
        total_cycles = metrics['total_cycles']
        degradation = metrics['degradation']
        
        # Show warning if using estimated values
        if metrics['data_source'] == 'estimated':
            st.info("ℹ️ Design capacity estimated from data. For accurate results, upload a Windows battery report.")
        
        # Wear Level = 100 - Battery Health
        wear_level = 100 - battery_health
        
        # Calculate Discharge Rate = Δ% / ΔTime
        df_copy = df.copy()
        df_copy['health_pct'] = (df_copy['capacity'] / design_capacity) * 100
        df_copy['cycle_diff'] = df_copy['cycle'].diff()
        df_copy['health_diff'] = df_copy['health_pct'].diff()
        # Avoid division by zero
        df_copy['discharge_rate'] = np.where(
            df_copy['cycle_diff'] != 0,
            df_copy['health_diff'] / df_copy['cycle_diff'],
            0
        )
        avg_discharge_rate = df_copy['discharge_rate'].replace([np.inf, -np.inf], 0).mean()
        
        # Display Key Metrics
        st.markdown("### 🔋 Battery Health Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Battery Health %", f"{battery_health:.1f}%", 
                     help="(Current Capacity / Design Capacity) × 100")
        
        with col2:
            st.metric("Wear Level", f"{wear_level:.1f}%",
                     help="100 - Battery Health %")
        
        with col3:
            st.metric("Discharge Rate", f"{abs(avg_discharge_rate):.3f}%/cycle",
                     help="Average capacity loss per cycle")
        
        with col4:
            health_status = "Good" if battery_health > 80 else "Fair" if battery_health > 70 else "Poor"
            color = "🟢" if battery_health > 80 else "🟡" if battery_health > 70 else "🔴"
            st.metric("Status", f"{color} {health_status}")
        
        st.markdown("---")
        
        # Trend Charts
        st.markdown("### 📊 Trend Analysis")
        
        # Battery % vs Time (Cycle)
        st.markdown("#### Battery Health % vs Cycle")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=df_copy['cycle'],
            y=df_copy['health_pct'],
            mode='lines+markers',
            name='Health %',
            line=dict(color='#2563eb', width=2),
            marker=dict(size=4)
        ))
        fig1.add_hline(y=80, line_dash="dash", line_color="green", 
                      annotation_text="Good Threshold (80%)", annotation_position="right")
        fig1.add_hline(y=70, line_dash="dash", line_color="orange",
                      annotation_text="Fair Threshold (70%)", annotation_position="right")
        fig1.update_layout(
            xaxis_title="Cycle Number",
            yaxis_title="Battery Health (%)",
            template='plotly_white',
            height=400,
            hovermode='x unified'
        )
        st.plotly_chart(fig1, use_container_width=True)
        
        # Discharge Rate vs Time
        st.markdown("#### Discharge Rate vs Cycle")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df_copy['cycle'][1:],  # Skip first row (NaN)
            y=df_copy['discharge_rate'][1:].abs(),
            mode='lines',
            name='Discharge Rate',
            line=dict(color='#dc2626', width=2),
            fill='tozeroy',
            fillcolor='rgba(220, 38, 38, 0.1)'
        ))
        fig2.update_layout(
            xaxis_title="Cycle Number",
            yaxis_title="Discharge Rate (%/cycle)",
            template='plotly_white',
            height=400,
            hovermode='x unified'
        )
        st.plotly_chart(fig2, use_container_width=True)
        
        # Battery % vs Time (if we have time data, use cycles as proxy)
        st.markdown("#### Capacity vs Cycle")
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=df['cycle'],
            y=df['capacity'],
            mode='lines+markers',
            name='Capacity',
            line=dict(color='#10b981', width=2),
            marker=dict(size=4)
        ))
        fig3.update_layout(
            xaxis_title="Cycle Number",
            yaxis_title="Capacity (Ah)",
            template='plotly_white',
            height=400,
            hovermode='x unified'
        )
        st.plotly_chart(fig3, use_container_width=True)
        
        st.markdown("---")
        
        # Data Quality
        st.markdown("### 🔧 Data Quality & Preprocessing")
        self.render_data_quality_section()
        
        st.markdown("---")
        
        # Statistical Analysis
        st.markdown("### 📊 Statistical Analysis")
        self.render_statistical_summary()
    
    def render_predictions_page(self):
        """Render predictions page."""
        st.markdown('<div class="page-title">🔮 Predictions</div>', unsafe_allow_html=True)
        self.render_back_button()
        
        if st.session_state.uploaded_data is None:
            st.warning("⚠️ No data loaded. Please upload or collect data from the sidebar.")
            return
        
        # Add explanation section
        with st.expander("ℹ️ How Battery Life Prediction Works", expanded=True):
            st.markdown("""
            ### 🔋 Understanding Battery Health Prediction
            
            This system predicts **how long your battery will last** (Remaining Useful Life) based on:
            
            #### 📊 Key Concepts:
            
            **1. Charge Cycles:**
            - Each complete 0% → 100% charge counts as **1 cycle**
            - Example: Charging from 50% → 100% = 0.5 cycles
            
            **2. Battery Health Ratio:**
            - Compares current capacity vs original (design) capacity
            - Formula: **Health % = (Current Capacity / Original Capacity) × 100**
            
            #### 💡 Example:
            - **Original Capacity:** 5001 mAh (when new)
            - **Current Capacity:** 4000 mAh (after use)
            - **Battery Health:** 80% (4000 ÷ 5001 × 100)
            - **Cycles Completed:** 300 cycles
            - **Predicted RUL:** ~70% of life remaining
            
            #### 🎯 What This Page Shows:
            - Current battery health percentage
            - Future health prediction based on your usage pattern
            - Estimated remaining cycles before battery reaches 70% threshold (end of useful life)
            - Time remaining in months/days
            """)
        
        st.markdown("---")
        
        df = st.session_state.uploaded_data
        
        # Get battery health metrics using centralized helper
        metrics = self.get_battery_metrics(df)
        design_capacity = metrics['design_capacity']
        
        # Calculate health percentage for regression
        df_pred = df.copy()
        df_pred['health_pct'] = (df_pred['capacity'] / design_capacity) * 100
        
        # Prepare data for regression
        X = df_pred['cycle'].values.reshape(-1, 1)
        y = df_pred['health_pct'].values
        
        # Import regression models
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.metrics import r2_score, mean_squared_error
        
        st.markdown("### 📈 Battery Health Prediction Using Regression")
        
        # Regression type selection
        col1, col2 = st.columns([1, 3])
        with col1:
            regression_type = st.selectbox(
                "Regression Type",
                options=["Linear", "Polynomial (Degree 2)", "Polynomial (Degree 3)"],
                help="Choose regression model for health prediction"
            )
        
        # Perform regression based on selection
        if regression_type == "Linear":
            model = LinearRegression()
            model.fit(X, y)
            y_pred = model.predict(X)
            formula = f"Health = {model.coef_[0]:.4f} × Cycle + {model.intercept_:.2f}"
        else:
            degree = 2 if "Degree 2" in regression_type else 3
            poly = PolynomialFeatures(degree=degree)
            X_poly = poly.fit_transform(X)
            model = LinearRegression()
            model.fit(X_poly, y)
            y_pred = model.predict(X_poly)
            
            if degree == 2:
                formula = f"Health = {model.coef_[2]:.6f} × Cycle² + {model.coef_[1]:.4f} × Cycle + {model.intercept_:.2f}"
            else:
                formula = f"Health = {model.coef_[3]:.8f} × Cycle³ + {model.coef_[2]:.6f} × Cycle² + {model.coef_[1]:.4f} × Cycle + {model.intercept_:.2f}"
        
        # Calculate R² and RMSE
        r2 = r2_score(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R² Score", f"{r2:.4f}", help="Model fit quality (1.0 = perfect)")
        with col2:
            st.metric("RMSE", f"{rmse:.2f}%", help="Prediction error")
        with col3:
            current_health = df_pred['health_pct'].iloc[-1]
            st.metric("Current Health", f"{current_health:.1f}%")
        
        # Display formula
        st.info(f"**Prediction Formula:** {formula}")
        
        # Future predictions
        st.markdown("### 🔮 Future Health Prediction")
        
        future_cycles = st.slider(
            "Predict health for next N cycles",
            min_value=10,
            max_value=200,
            value=50,
            step=10
        )
        
        # Generate future predictions
        last_cycle = df_pred['cycle'].iloc[-1]
        future_X = np.arange(last_cycle + 1, last_cycle + 1 + future_cycles).reshape(-1, 1)
        
        if regression_type == "Linear":
            future_y = model.predict(future_X)
        else:
            future_X_poly = poly.transform(future_X)
            future_y = model.predict(future_X_poly)
        
        # Plot predictions
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=df_pred['cycle'],
            y=df_pred['health_pct'],
            mode='markers',
            name='Actual Health',
            marker=dict(color='#2563eb', size=6)
        ))
        
        # Fitted line
        fig.add_trace(go.Scatter(
            x=df_pred['cycle'],
            y=y_pred,
            mode='lines',
            name='Fitted Model',
            line=dict(color='#10b981', width=3)
        ))
        
        # Future predictions
        fig.add_trace(go.Scatter(
            x=future_X.flatten(),
            y=future_y,
            mode='lines+markers',
            name='Future Prediction',
            line=dict(color='#f59e0b', width=2, dash='dash'),
            marker=dict(size=4)
        ))
        
        # Failure threshold
        fig.add_hline(y=70, line_dash="dot", line_color="red",
                     annotation_text="Failure Threshold (70%)", annotation_position="right")
        
        fig.update_layout(
            xaxis_title="Cycle Number",
            yaxis_title="Battery Health (%)",
            template='plotly_white',
            height=500,
            hovermode='x unified',
            showlegend=True
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Estimate RUL
        failure_threshold = 70
        rul_cycles = None
        
        for i, health in enumerate(future_y):
            if health <= failure_threshold:
                rul_cycles = i + 1
                break
        
        st.markdown("### ⏱️ Remaining Useful Life (RUL) Estimation")
        
        # Current battery status indicator
        current_pct = df_pred['health_pct'].iloc[-1]
        current_capacity = df_pred['capacity'].iloc[-1]
        
        if current_pct >= 90:
            status_color = "🟢"
            status_text = "Excellent"
        elif current_pct >= 80:
            status_color = "🟡"
            status_text = "Good"
        elif current_pct >= 70:
            status_color = "🟠"
            status_text = "Fair"
        else:
            status_color = "🔴"
            status_text = "Poor"
        
        st.info(f"{status_color} **Current Battery Status:** {status_text} ({current_pct:.1f}% health, {current_capacity:.3f} Ah capacity)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔄 Cycles Remaining")
            if rul_cycles:
                st.success(f"**Estimated RUL:** {rul_cycles} cycles")
                st.write(f"Your battery will reach the {failure_threshold}% health threshold (end of useful life) in approximately **{rul_cycles} charge cycles**")
                
                # Add time estimation
                if rul_cycles > 0:
                    days_estimate = rul_cycles  # Assuming 1 cycle per day
                    if days_estimate > 365:
                        years = days_estimate / 365
                        st.write(f"⏰ **Time Estimate:** ~{years:.1f} years")
                    elif days_estimate > 30:
                        months = days_estimate / 30
                        st.write(f"⏰ **Time Estimate:** ~{months:.1f} months")
                    else:
                        st.write(f"⏰ **Time Estimate:** ~{days_estimate} days")
            else:
                st.info(f"✅ Battery health will remain above {failure_threshold}% for the next {future_cycles} cycles")
        
        with col2:
            st.markdown("#### 📉 Degradation Analysis")
            # Calculate discharge rate with safety checks
            df_pred['health_diff'] = df_pred['health_pct'].diff()
            df_pred['cycle_diff'] = df_pred['cycle'].diff()
            df_pred['discharge_rate'] = np.where(
                df_pred['cycle_diff'] != 0,
                df_pred['health_diff'] / df_pred['cycle_diff'],
                0
            )
            avg_discharge_rate = abs(df_pred['discharge_rate'].replace([np.inf, -np.inf], 0).mean())
            
            if avg_discharge_rate > 0 and current_pct > failure_threshold:
                st.metric("Average Degradation", f"{avg_discharge_rate:.3f}%/cycle",
                         help="How much health is lost per charge cycle")
                
                # Show calculation
                with st.expander("📊 See Calculation"):
                    st.write(f"**Formula:** RUL = (Current Health - Threshold) ÷ Degradation Rate")
                    st.code(f"""
RUL = ({current_pct:.1f}% - {failure_threshold}%) ÷ {avg_discharge_rate:.3f}%/cycle
    = {(current_pct - failure_threshold):.1f}% ÷ {avg_discharge_rate:.3f}%/cycle
    = {int((current_pct - failure_threshold) / avg_discharge_rate)} cycles
                    """)
            else:
                if current_pct <= failure_threshold:
                    st.warning("⚠️ Battery health already below threshold")
                else:
                    st.info("ℹ️ Insufficient data for degradation analysis")
        
        st.markdown("---")
        
        # If PA-LSTM model is loaded, show its predictions too
        if st.session_state.model_loaded:
            st.markdown("### 🧠 PA-LSTM Neural Network Predictions")
            
            if st.session_state.processed_data is None:
                with st.spinner("Processing data..."):
                    self.process_data(st.session_state.uploaded_data)
            
            st.info("🔬 Advanced predictions using PA-LSTM model with attention mechanism")
            self.render_predictions_section()
    
    def render_configuration_page(self):
        """Render configuration page."""
        st.markdown('<div class="page-title">⚙️ Configuration</div>', unsafe_allow_html=True)
        self.render_back_button()
        
        st.markdown("### 🔧 Processing Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            use_ceemdan = st.checkbox(
                "Apply CEEMDAN Denoising",
                value=True,
                help="Apply Complete Ensemble Empirical Mode Decomposition with Adaptive Noise"
            )
            
            scaler_type = st.selectbox(
                "Normalization Method",
                options=['minmax', 'standard', 'robust'],
                index=0,
                help="Choose normalization method for features"
            )
        
        with col2:
            window_size = st.slider(
                "Window Size",
                min_value=5,
                max_value=30,
                value=15,
                help="Size of sliding window for sequence prediction"
            )
        
        # Store processing options in session state
        st.session_state.processing_options = {
            'use_ceemdan': use_ceemdan,
            'scaler_type': scaler_type,
            'window_size': window_size
        }
        
        st.markdown("---")
        
        # RUL Parameters
        st.markdown("### 🎯 RUL Estimation Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            nominal_capacity = st.number_input(
                "Nominal Capacity (Ah)",
                min_value=0.1,
                max_value=10.0,
                value=2.0,
                step=0.1,
                help="Nominal battery capacity in Ampere-hours"
            )
        
        with col2:
            failure_threshold = st.slider(
                "Failure Threshold (%)",
                min_value=50,
                max_value=90,
                value=70,
                help="Capacity threshold for end-of-life (% of nominal capacity)"
            ) / 100
        
        st.session_state.rul_params = {
            'nominal_capacity': nominal_capacity,
            'failure_threshold': failure_threshold
        }
        
        st.markdown("---")
        
        # System Information
        st.markdown("### 💻 System Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"""
            **Device:** {self.device}  
            **PyTorch Version:** {torch.__version__}  
            **Data Loaded:** {'✅ Yes' if st.session_state.uploaded_data is not None else '❌ No'}
            """)
        
        with col2:
            st.info(f"""
            **Model Loaded:** {'✅ Yes' if st.session_state.model_loaded else '❌ No'}  
            **Data Processed:** {'✅ Yes' if st.session_state.processed_data is not None else '❌ No'}  
            **Current Page:** {st.session_state.current_page}
            """)
    
    def render_battery_guide_page(self):
        """Render battery health check guide page."""
        st.markdown('<div class="page-title">🔋 Battery Health Check Guide</div>', unsafe_allow_html=True)
        self.render_back_button()
        
        st.markdown("""
        This comprehensive guide will help you check your laptop or device battery health and collect data 
        for accurate battery life predictions. Follow these steps to monitor and analyze your battery performance.
        """)
        
        st.markdown("---")
        
        # Step 1
        with st.expander("⚡ Step 1: Understand What You Want to Measure", expanded=True):
            st.markdown("""
            Before starting, know what information is useful for predicting battery life:
            
            - **Battery percentage**: How full it is now
            - **Charging status**: Whether the laptop is charging or not
            - **Estimated time remaining**: Until battery runs out
            - **Number of charge cycles**: Total charging cycles completed
            - **Battery capacity**: How much charge it can hold (new vs current)
            - **Battery temperature**: Operating temperature of the battery
            
            These are the main factors that affect battery health and remaining useful life.
            """)
        
        # Step 2
        with st.expander("🔍 Step 2: Check Battery Health Manually (Using System Tools)"):
            st.markdown("### On Windows:")
            st.code("""
1. Press the Windows key and type "cmd"
2. Right-click on Command Prompt → select "Run as Administrator"
3. Type this command and press Enter:
   powercfg /batteryreport
4. The system will create a file named "battery-report.html"
5. Find it in your C:\\Users\\<YourName> folder
6. Open that file in your browser
            """, language="text")
            
            st.markdown("### On macOS:")
            st.code("""
1. Click the Apple menu → System Settings
2. Go to Battery
3. Click "Battery Health" or hold Option and click the battery icon in menu bar
4. Check the battery condition and cycle count
            """, language="text")
            
            st.markdown("### On Linux:")
            st.code("""
# Using terminal commands
upower -i /org/freedesktop/UPower/devices/battery_BAT0

# Or install a GUI tool
sudo apt install gnome-power-manager
            """, language="bash")
            
            st.info("""
            **What you'll see in the report:**
            - Battery design capacity vs current full charge capacity
            - Number of charge cycles
            - Battery life estimates over time
            """)
        
        # Step 3
        with st.expander("📅 Step 3: Record Data Over Time"):
            st.markdown("""
            To predict battery life accurately, you need to collect data for several days or weeks.
            
            **Keep track of:**
            - Date and time
            - Battery percentage
            - Whether it's charging or not
            - Estimated time remaining
            - Temperature (if available)
            - Cycle count (from the battery report)
            
            **How to store:**
            Store this information in a simple table or spreadsheet (Excel or Google Sheets).
            """)
            
            # Sample data table
            st.markdown("**Example Data Format:**")
            sample_data = pd.DataFrame({
                'Date/Time': ['2024-10-09 10:00', '2024-10-09 11:00', '2024-10-09 12:00'],
                'Battery %': [100, 85, 70],
                'Charging': ['No', 'No', 'No'],
                'Time Left (min)': [240, 180, 120],
                'Cycle Count': [150, 150, 150],
                'Capacity (mWh)': [45001, 45001, 45001],
                'Temperature (°C)': [35, 38, 40]
            })
            st.dataframe(sample_data, use_container_width=True)
        
        # Step 4
        with st.expander("🧠 Step 4: Observe Battery Usage Pattern"):
            st.markdown("""
            During your normal laptop use:
            
            ✅ **Note how quickly** the battery percentage drops while working
            
            ✅ **Note how long** it takes to charge fully
            
            ✅ **Observe if** the battery drains faster than before
            
            ✅ **Track usage patterns**: What applications drain battery most
            
            This will help you understand battery degradation trends over time.
            """)
        
        # Step 5
        with st.expander("🗂️ Step 5: Collect More Technical Data (Optional but Useful)"):
            st.markdown("""
            You can gather more detailed data for your machine learning model using system tools:
            
            - **Battery voltage**: Measured using hardware sensors (available in many laptops)
            - **Battery temperature**: Available through hardware info tools like:
              - Windows: HWMonitor, BatteryInfoView
              - macOS: coconutBattery
              - Linux: sensors command
            - **Power usage**: Some systems show how much power (in watts) your laptop uses while discharging
            
            You can note this data manually every few hours or use monitoring software to log it automatically.
            """)
        
        # Step 6
        with st.expander("📊 Step 6: Analyze and Interpret"):
            st.markdown("""
            After collecting enough data:
            
            1. **Check discharge rate**: How quickly the battery percentage drops
            2. **Observe capacity decrease**: How the full charge capacity decreases over time
            3. **Calculate efficiency**: How many minutes of use you get per 1% of battery drop
            4. **Look for patterns**: When battery drains fastest (heavy usage vs idle)
            
            These trends show whether your battery is healthy or degrading rapidly.
            """)
        
        # Step 7
        with st.expander("💡 Step 7: Format Your Data for Analysis", expanded=False):
            st.markdown("""
            ### 📝 Converting Your Data to CSV Format
            
            After collecting battery data, you need to format it as a CSV file:
            
            **Required Format:**
            Your CSV file MUST have these 2 columns:
            - `cycle`: Charge cycle number (1, 2, 3, ...)
            - `capacity`: Battery capacity in Ah (Amp-hours)
            
            **How to convert:**
            1. Open Excel or Google Sheets
            2. Create two columns: `cycle` and `capacity`
            3. Fill in your data:
               - Cycle: Number each charging cycle (1, 2, 3, 4...)
               - Capacity: Convert mWh to Ah by dividing by voltage
                 - Example: 45001 mWh ÷ 11.4V = 3.95 Ah
            4. Save as CSV file
            
            **Example CSV:**
            ```
            cycle,capacity
            1,2.00
            2,1.98
            3,1.97
            4,1.95
            5,1.93
            ```
            
            **Quick Tip:** If you don't know the exact capacity, use battery percentage:
            - If your battery was designed for 50Wh, and it's at 80% health
            - Capacity ≈ 50Wh ÷ voltage × (80/100)
            """)
            
            # Download example CSV template
            example_csv = "cycle,capacity\n1,2.00\n2,1.98\n3,1.97\n4,1.95\n5,1.93\n10,1.85\n20,1.70\n30,1.60"
            st.download_button(
                label="📥 Download CSV Template",
                data=example_csv,
                file_name="battery_data_template.csv",
                mime="text/csv",
                help="Download this template and fill in your battery data"
            )
        
        # Step 8
        with st.expander("📤 Step 8: Upload & Get Analysis"):
            st.markdown("""
            ### Upload Your Data and Get Instant Results
            
            **Where to Upload:**
            1. Go to **📁 Battery Data** page (click in the left sidebar)
            2. You'll see an upload section at the top
            3. Click "Browse files" and select your CSV file
            4. Your data will be automatically analyzed!
            
            **What You'll Get:**
            - ✅ **Battery Health %**: Current health status
            - ✅ **Condition Status**: Excellent/Good/Fair/Poor
            - ✅ **Usage Analysis**: How your battery has been used
            - ✅ **Future Lifetime**: Predicted remaining cycles and time
            - ✅ **Visual Charts**: Degradation trends and predictions
            
            **Then go to:**
            - **📈 Analysis** page: See detailed health metrics
            - **🔮 Predictions** page: Get RUL (Remaining Useful Life) predictions
            """)
        
        # Step 9
        with st.expander("✅ Step 9: Monitor and Maintain"):
            st.markdown("""
            **Best practices for battery health:**
            
            🔋 **Avoid full discharge**: Try to keep battery between 20-80%
            
            🌡️ **Keep cool**: Avoid high temperatures (above 35°C/95°F)
            
            ⚡ **Calibrate occasionally**: Full discharge to 0% and charge to 100% once a month
            
            🔌 **Unplug when full**: Don't keep it plugged in at 100% constantly
            
            📊 **Regular monitoring**: Check battery health monthly using this guide
            """)
        
        st.markdown("---")
        
        # Ready to Check Your Battery Section
        st.markdown("### 🔋 Ready to Analyze Your Battery Health?")
        
        st.info("""
        **Now that you understand how to collect battery data, use PowerInsight's built-in tools:**
        
        ✅ Upload your battery data CSV file  
        ✅ Get instant State of Health (SOH) predictions  
        ✅ View Remaining Useful Life (RUL) estimates  
        ✅ Analyze battery performance with interactive visualizations  
        """)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("📊 Go to Battery Data Upload", use_container_width=True, type="primary", key="goto_battery_data"):
                st.session_state.current_page = "Battery Data"
                st.rerun()
        
        st.markdown("---")
        
        # Back to Dashboard button
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("🏠 Back to Dashboard", use_container_width=True, type="primary"):
                st.session_state.current_page = "Dashboard"
                st.rerun()
    
    def render_executive_summary(self):
        """Render executive summary with key metrics."""
        df = st.session_state.uploaded_data
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Cycles", len(df))
        
        with col2:
            initial_cap = df['capacity'].iloc[0]
            st.metric("Initial Capacity", f"{initial_cap:.3f} Ah")
        
        with col3:
            current_cap = df['capacity'].iloc[-1]
            st.metric("Current Capacity", f"{current_cap:.3f} Ah")
        
        with col4:
            capacity_retention = (current_cap / initial_cap) * 100
            health_status = "Good" if capacity_retention > 80 else "Fair" if capacity_retention > 70 else "Poor"
            st.metric("Health Status", f"{health_status} ({capacity_retention:.1f}%)")
        
        # Quick summary text
        st.markdown(f"""
        **Battery Overview:**  
        This battery has completed **{len(df)} charge-discharge cycles**. 
        The capacity has degraded from **{initial_cap:.3f} Ah** to **{current_cap:.3f} Ah**, 
        representing a **{capacity_retention:.1f}%** capacity retention.
        """)
    
    def render_capacity_analysis(self):
        """Render capacity degradation analysis with chart."""
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        # Main capacity chart
        fig = go.Figure()
        
        # Raw capacity data
        fig.add_trace(go.Scatter(
            x=df['cycle'],
            y=df['capacity'],
            mode='lines+markers',
            name='Measured Capacity',
            line=dict(color='#2563eb', width=2),
            marker=dict(size=4)
        ))
        
        # Add denoised if available
        if processed_df is not None and 'capacity_denoised' in processed_df.columns:
            fig.add_trace(go.Scatter(
                x=df['cycle'],
                y=processed_df['capacity_denoised'],
                mode='lines',
                name='Denoised (CEEMDAN)',
                line=dict(color='#10b981', width=2, dash='dot')
            ))
        
        # Add predictions if model loaded
        if st.session_state.model_loaded and processed_df is not None:
            predictions_data = self.generate_predictions()
            if predictions_data and 'soh_predictions' in predictions_data:
                pred_cycles = np.arange(
                    df['cycle'].iloc[-1] + 1,
                    df['cycle'].iloc[-1] + 1 + len(predictions_data['soh_predictions'])
                )
                
                fig.add_trace(go.Scatter(
                    x=pred_cycles,
                    y=predictions_data['soh_predictions'],
                    mode='lines+markers',
                    name='Predicted SOH',
                    line=dict(color='#f59e0b', width=2, dash='dash'),
                    marker=dict(size=4)
                ))
                
                # Failure threshold line
                rul_params = st.session_state.rul_params
                failure_capacity = rul_params['nominal_capacity'] * rul_params['failure_threshold']
                fig.add_hline(
                    y=failure_capacity,
                    line_dash="dot",
                    line_color="#ef4444",
                    annotation_text="Failure Threshold",
                    annotation_position="right"
                )
        
        fig.update_layout(
            xaxis_title="Cycle Number",
            yaxis_title="Capacity (Ah)",
            template='plotly_white',
            height=450,
            hovermode='x unified',
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_data_quality_section(self):
        """Render data quality and preprocessing information."""
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Data Information:**")
            st.write(f"- Total data points: {len(df)}")
            st.write(f"- Cycle range: {df['cycle'].iloc[0]} to {df['cycle'].iloc[-1]}")
            st.write(f"- Data columns: {', '.join(df.columns)}")
        
        with col2:
            st.markdown("**Preprocessing Applied:**")
            opts = st.session_state.processing_options
            st.write(f"- CEEMDAN Denoising: {'Yes' if opts.get('use_ceemdan') else 'No'}")
            st.write(f"- Normalization: {opts.get('scaler_type', 'N/A').title()}")
            st.write(f"- Window size: {opts.get('window_size', 'N/A')} cycles")
        
        # Show comparison if denoised
        if processed_df is not None and 'capacity_denoised' in processed_df.columns:
            st.markdown("**Denoising Performance:**")
            
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                raw_std = df['capacity'].std()
                st.metric("Raw Data Std Dev", f"{raw_std:.4f} Ah")
            
            with col_b:
                denoised_std = processed_df['capacity_denoised'].std()
                st.metric("Denoised Std Dev", f"{denoised_std:.4f} Ah")
            
            with col_c:
                noise_reduction = ((raw_std - denoised_std) / raw_std) * 100
                st.metric("Noise Reduction", f"{noise_reduction:.1f}%")
    
    def render_predictions_section(self):
        """Render predictions and RUL estimation section."""
        if st.session_state.processed_data is None:
            st.warning("Data processing required for predictions.")
            return
        
        predictions_data = self.generate_predictions()
        
        if not predictions_data:
            st.error("Unable to generate predictions.")
            return
        
        # RUL Display
        if 'rul_cycles' in predictions_data:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                rul_cycles = predictions_data['rul_cycles']
                st.metric("Remaining Useful Life", f"{rul_cycles} cycles")
            
            with col2:
                if rul_cycles > 30:
                    estimated_time = f"~{rul_cycles//30} months"
                else:
                    estimated_time = f"~{rul_cycles} days"
                st.metric("Estimated Time", estimated_time)
            
            with col3:
                if 'capacity_at_failure' in predictions_data:
                    st.metric("Capacity at EOL", f"{predictions_data['capacity_at_failure']:.3f} Ah")
        
        # SOH Predictions chart
        if 'soh_predictions' in predictions_data:
            st.markdown("**SOH Prediction Chart:**")
            self.render_soh_predictions(predictions_data)
        
        # Model performance
        if 'evaluation' in predictions_data:
            st.markdown("**Model Performance:**")
            self.render_model_comparison(predictions_data)
    
    def render_statistical_summary(self):
        """Render statistical summary of the data."""
        df = st.session_state.uploaded_data
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Capacity Statistics:**")
            summary_df = pd.DataFrame({
                'Metric': ['Mean', 'Std Dev', 'Min', 'Max', 'Range'],
                'Value': [
                    f"{df['capacity'].mean():.3f} Ah",
                    f"{df['capacity'].std():.3f} Ah",
                    f"{df['capacity'].min():.3f} Ah",
                    f"{df['capacity'].max():.3f} Ah",
                    f"{df['capacity'].max() - df['capacity'].min():.3f} Ah"
                ]
            })
            st.table(summary_df)
        
        with col2:
            # Additional sensor stats if available
            sensor_cols = [col for col in df.columns if col in ['voltage_mean', 'current_mean', 'temperature']]
            if sensor_cols:
                st.markdown("**Additional Sensor Data:**")
                for col_name in sensor_cols:
                    st.write(f"- {col_name.replace('_', ' ').title()}: {df[col_name].mean():.2f} (avg)")
    
    def render_workflow_banner(self):
        """Render workflow progress banner."""
        df = st.session_state.uploaded_data
        has_data = df is not None
        has_processed = st.session_state.processed_data is not None
        has_model = st.session_state.model_loaded
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if has_data:
                st.success("✅ Data Uploaded")
            else:
                st.info("📁 Upload Data")
        
        with col2:
            if has_processed:
                st.success("✅ Data Processed")
            else:
                st.info("⚙️ Process Data")
        
        with col3:
            if has_model:
                st.success("✅ Model Loaded")
            else:
                st.info("🧠 Load Model")
        
        with col4:
            if has_data and has_processed and has_model:
                st.success("✅ Ready for Predictions")
            else:
                st.info("🎯 Make Predictions")
        
        st.markdown("---")
    
    def render_overview_dashboard(self):
        """Render overview dashboard with key metrics."""
        df = st.session_state.uploaded_data
        
        # Hero section with key metrics
        st.markdown("### 📊 Battery Health Overview")
        
        # Top KPI metrics
        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
        
        with kpi_col1:
            st.metric("Total Cycles", len(df), help="Total charge-discharge cycles recorded")
        
        with kpi_col2:
            initial_cap = df['capacity'].iloc[0]
            st.metric("Initial Capacity", f"{initial_cap:.3f} Ah", help="Battery capacity at start")
        
        with kpi_col3:
            current_cap = df['capacity'].iloc[-1]
            degradation = initial_cap - current_cap
            st.metric("Current Capacity", f"{current_cap:.3f} Ah", 
                     delta=f"-{degradation:.3f} Ah", delta_color="inverse",
                     help="Latest measured capacity")
        
        with kpi_col4:
            capacity_retention = (current_cap / initial_cap) * 100
            health_color = "🟢" if capacity_retention > 80 else "🟡" if capacity_retention > 70 else "🔴"
            st.metric("Health Status", f"{health_color} {capacity_retention:.1f}%", 
                     help="Current capacity relative to initial")
        
        with kpi_col5:
            avg_degradation = degradation / len(df)
            st.metric("Avg. Degradation", f"{avg_degradation:.4f} Ah/cycle", 
                     help="Average capacity loss per cycle")
        
        st.markdown("---")
        
        # Main visualization - Capacity trajectory
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### 📉 Capacity Degradation Trajectory")
            
            fig = go.Figure()
            
            # Historical capacity
            fig.add_trace(go.Scatter(
                x=df['cycle'],
                y=df['capacity'],
                mode='lines+markers',
                name='Measured Capacity',
                line=dict(color='#3b82f6', width=3),
                marker=dict(size=5),
                fill='tozeroy',
                fillcolor='rgba(59, 130, 246, 0.1)'
            ))
            
            # Add predictions if model is loaded
            if st.session_state.model_loaded and st.session_state.processed_data is not None:
                predictions_data = self.generate_predictions()
                if predictions_data and 'soh_predictions' in predictions_data:
                    pred_cycles = np.arange(
                        df['cycle'].iloc[-1] + 1,
                        df['cycle'].iloc[-1] + 1 + len(predictions_data['soh_predictions'])
                    )
                    
                    fig.add_trace(go.Scatter(
                        x=pred_cycles,
                        y=predictions_data['soh_predictions'],
                        mode='lines+markers',
                        name='Predicted SOH',
                        line=dict(color='#f59e0b', width=3, dash='dash'),
                        marker=dict(size=5)
                    ))
                    
                    # Failure threshold
                    rul_params = st.session_state.rul_params
                    failure_capacity = rul_params['nominal_capacity'] * rul_params['failure_threshold']
                    fig.add_hline(
                        y=failure_capacity,
                        line_dash="dot",
                        line_color="#ef4444",
                        annotation_text=f"Failure Threshold",
                        annotation_position="right"
                    )
            
            fig.update_layout(
                xaxis_title="Cycle Number",
                yaxis_title="Capacity (Ah)",
                template='plotly_white',
                height=400,
                hovermode='x unified',
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 🎯 Quick Actions")
            
            # Action buttons
            if not st.session_state.get('processed_data'):
                if st.button("🔧 Process Data", use_container_width=True, type="primary"):
                    self.process_data(df)
                    st.rerun()
            else:
                st.success("✅ Data processed")
            
            if not st.session_state.model_loaded:
                st.info("💡 Load a model from the sidebar to generate predictions")
            else:
                st.success("✅ Model ready")
                
                # Show RUL if available
                if st.session_state.processed_data is not None:
                    predictions_data = self.generate_predictions()
                    if predictions_data and 'rul_cycles' in predictions_data:
                        st.markdown("### ⏱️ RUL Estimation")
                        
                        rul_cycles = predictions_data['rul_cycles']
                        st.metric("Remaining Cycles", f"{rul_cycles}", 
                                 help="Estimated cycles until failure threshold")
                        
                        if rul_cycles > 30:
                            st.metric("Estimated Time", f"~{rul_cycles//30} months")
                        else:
                            st.metric("Estimated Time", f"~{rul_cycles} days")
            
            # Quick stats
            st.markdown("#### 📊 Statistics")
            st.metric("Data Points", len(df))
            st.metric("Cycle Range", f"{df['cycle'].iloc[0]} - {df['cycle'].iloc[-1]}")
            if 'temperature' in df.columns:
                avg_temp = df['temperature'].mean()
                st.metric("Avg. Temperature", f"{avg_temp:.1f}°C")
    
    def render_data_insights_tab(self):
        """Render data insights tab with detailed visualizations."""
        df = st.session_state.uploaded_data
        
        st.markdown("### 📈 Detailed Data Analysis")
        
        # Process data if not already done
        if st.session_state.processed_data is None:
            self.process_data(df)
        
        # Raw vs Denoised comparison
        processed_df = st.session_state.processed_data
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Raw Capacity Signal")
            fig_raw = go.Figure()
            fig_raw.add_trace(go.Scatter(
                x=df['cycle'],
                y=df['capacity'],
                mode='lines+markers',
                name='Raw Capacity',
                line=dict(color='#6366f1', width=2),
                marker=dict(size=4)
            ))
            fig_raw.update_layout(
                xaxis_title="Cycle",
                yaxis_title="Capacity (Ah)",
                template='plotly_white',
                height=350
            )
            st.plotly_chart(fig_raw, use_container_width=True)
            
            # Statistics
            with st.expander("📊 Raw Data Statistics"):
                stat_col1, stat_col2 = st.columns(2)
                with stat_col1:
                    st.metric("Mean", f"{df['capacity'].mean():.3f} Ah")
                    st.metric("Min", f"{df['capacity'].min():.3f} Ah")
                with stat_col2:
                    st.metric("Std Dev", f"{df['capacity'].std():.3f} Ah")
                    st.metric("Max", f"{df['capacity'].max():.3f} Ah")
        
        with col2:
            st.markdown("#### 🔧 CEEMDAN Denoised Signal")
            if processed_df is not None:
                fig_denoised = go.Figure()
                
                # Raw data (lighter)
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=df['capacity'],
                    mode='lines',
                    name='Raw',
                    line=dict(color='lightblue', width=1),
                    opacity=0.5
                ))
                
                # Denoised data
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=processed_df['capacity_denoised'],
                    mode='lines',
                    name='Denoised',
                    line=dict(color='#10b981', width=3)
                ))
                
                fig_denoised.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=350
                )
                st.plotly_chart(fig_denoised, use_container_width=True)
                
                # CEEMDAN stats
                with st.expander("🔧 Denoising Performance"):
                    if hasattr(self.preprocessor, 'get_preprocessing_info'):
                        info = self.preprocessor.get_preprocessing_info()
                        if 'ceemdan' in info:
                            ceemdan_info = info['ceemdan']
                            noise_reduction = ceemdan_info.get('noise_reduction', 0) * 100
                            st.metric("Noise Reduction", f"{noise_reduction:.1f}%")
                            st.metric("IMFs Used", ceemdan_info.get('num_imfs', 'N/A'))
            else:
                st.info("Process data to see denoised signal")
        
        # Additional sensor data
        sensor_cols = [col for col in df.columns if col in ['voltage_mean', 'current_mean', 'temperature']]
        if sensor_cols:
            st.markdown("---")
            st.markdown("#### 🌡️ Additional Sensor Data")
            
            for col_name in sensor_cols:
                with st.expander(f"📊 {col_name.replace('_', ' ').title()}"):
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df['cycle'],
                        y=df[col_name],
                        mode='lines',
                        name=col_name.title(),
                        line=dict(width=2),
                        fill='tozeroy'
                    ))
                    fig.update_layout(
                        xaxis_title="Cycle",
                        yaxis_title=col_name.replace('_', ' ').title(),
                        template='plotly_white',
                        height=250
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    def render_model_intelligence_tab(self):
        """Render model intelligence tab with predictions and analysis."""
        if not st.session_state.model_loaded:
            st.info("🧠 Please load a model from the sidebar to view predictions and model analysis.")
            return
        
        if st.session_state.processed_data is None:
            st.warning("⚠️ Please process the data first (visit the Overview Dashboard tab).")
            return
        
        st.markdown("### 🧠 Model Intelligence & Predictions")
        
        # Generate predictions
        predictions_data = self.generate_predictions()
        
        if not predictions_data:
            st.error("Unable to generate predictions. Please check your data and model.")
            return
        
        # SOH Predictions section
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### 🔮 State of Health Predictions")
            self.render_soh_predictions(predictions_data)
        
        with col2:
            st.markdown("#### ⏱️ RUL Estimation")
            if 'rul_cycles' in predictions_data:
                rul_cycles = predictions_data['rul_cycles']
                
                # Large RUL display
                st.markdown(f"""
                <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; color: white;'>
                    <h1 style='margin: 0; font-size: 3em;'>{rul_cycles}</h1>
                    <p style='margin: 5px 0 0 0; font-size: 1.2em;'>Cycles Remaining</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("")
                
                # Time estimate
                if rul_cycles > 30:
                    estimated_time = f"{rul_cycles//30} month(s)"
                else:
                    estimated_time = f"{rul_cycles} day(s)"
                
                st.metric("Estimated Time", estimated_time)
                
                if 'capacity_at_failure' in predictions_data:
                    st.metric("Capacity at EoL", f"{predictions_data['capacity_at_failure']:.3f} Ah")
        
        st.markdown("---")
        
        # Attention analysis
        if 'attention_weights' in predictions_data and predictions_data['attention_weights'] is not None:
            with st.expander("🧠 Attention Mechanism Analysis", expanded=True):
                self.render_attention_analysis(predictions_data)
        
        # Model performance
        with st.expander("📈 Model Performance Details"):
            self.render_model_comparison(predictions_data)
    
    def render_settings_help_tab(self):
        """Render settings and help tab."""
        st.markdown("### ⚙️ Settings & Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔧 Processing Settings")
            
            # Show current settings
            if 'processing_options' in st.session_state:
                opts = st.session_state.processing_options
                st.info(f"""
                **Current Configuration:**
                - CEEMDAN Denoising: {'✅ Enabled' if opts.get('use_ceemdan') else '❌ Disabled'}
                - Normalization: {opts.get('scaler_type', 'N/A').title()}
                - Window Size: {opts.get('window_size', 'N/A')} cycles
                """)
            
            st.markdown("*Adjust these settings in the sidebar*")
        
        with col2:
            st.markdown("#### 🎯 RUL Parameters")
            
            if 'rul_params' in st.session_state:
                params = st.session_state.rul_params
                st.info(f"""
                **Current Parameters:**
                - Nominal Capacity: {params.get('nominal_capacity', 'N/A')} Ah
                - Failure Threshold: {params.get('failure_threshold', 'N/A') * 100:.0f}%
                """)
            
            st.markdown("*Adjust these parameters in the sidebar*")
        
        # Help section
        st.markdown("---")
        self.render_help_section()
    
    def render_welcome_screen(self):
        """Render welcome screen with sample data option."""
        st.markdown('<div class="section-header"><h2>Welcome to Battery Health Monitor</h2></div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            This application provides comprehensive battery health monitoring using advanced neural networks:
            
            - **SOH Prediction**: State of Health estimation using PA-LSTM with attention
            - **RUL Estimation**: Remaining Useful Life prediction through iterative forecasting
            - **CEEMDAN Denoising**: Advanced signal processing for noise reduction
            - **Interactive Visualizations**: Attention weights, degradation curves, and more
            
            To get started:
            1. Upload your battery cycle data (CSV format)
            2. Select a trained model from the sidebar
            3. Configure processing options
            4. View predictions and analysis
            """)
        
        with col2:
            st.info("📊 **Data Format**\n\nYour CSV should contain:\n- `cycle`: Cycle number\n- `capacity`: Discharge capacity\n- Optional: voltage, current, temperature")
        
        # Generate sample data option
        if st.button("Generate Sample Data for Demo", type="primary"):
            sample_data = self.generate_sample_data()
            st.session_state.uploaded_data = sample_data
            st.success("Sample data generated! Check the analysis below.")
            st.rerun()
    
    def render_data_analysis(self):
        """Render data analysis section."""
        st.markdown('<div class="section-header"><h2>📊 Data Analysis</h2></div>', unsafe_allow_html=True)
        
        df = st.session_state.uploaded_data
        
        # Data overview
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Cycles", len(df))
        with col2:
            st.metric("Initial Capacity", f"{df['capacity'].iloc[0]:.3f} Ah")
        with col3:
            st.metric("Final Capacity", f"{df['capacity'].iloc[-1]:.3f} Ah")
        with col4:
            capacity_retention = (df['capacity'].iloc[-1] / df['capacity'].iloc[0]) * 100
            st.metric("Capacity Retention", f"{capacity_retention:.1f}%")
        
        # Process data
        self.process_data(df)
        
        # Visualizations
        self.render_data_visualizations(df)
    
    def render_data_visualizations(self, df):
        """Render data visualization charts."""
        # Raw vs Denoised comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Raw Capacity Data")
            fig_raw = go.Figure()
            fig_raw.add_trace(go.Scatter(
                x=df['cycle'],
                y=df['capacity'],
                mode='lines+markers',
                name='Raw Capacity',
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=4)
            ))
            fig_raw.update_layout(
                xaxis_title="Cycle",
                yaxis_title="Capacity (Ah)",
                template='plotly_white',
                height=400
            )
            st.plotly_chart(fig_raw, use_container_width=True)
        
        with col2:
            st.subheader("🔧 CEEMDAN Denoised")
            if st.session_state.processed_data is not None:
                processed_df = st.session_state.processed_data
                fig_denoised = go.Figure()
                
                # Raw data (lighter)
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=df['capacity'],
                    mode='lines',
                    name='Raw',
                    line=dict(color='lightblue', width=1),
                    opacity=0.6
                ))
                
                # Denoised data
                fig_denoised.add_trace(go.Scatter(
                    x=df['cycle'],
                    y=processed_df['capacity_denoised'],
                    mode='lines',
                    name='Denoised',
                    line=dict(color='#ff7f0e', width=2)
                ))
                
                fig_denoised.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Capacity (Ah)",
                    template='plotly_white',
                    height=400
                )
                st.plotly_chart(fig_denoised, use_container_width=True)
            else:
                st.info("Process data first to see denoised signal")
        
        # Additional sensor data if available
        sensor_cols = [col for col in df.columns if col in ['voltage_mean', 'current_mean', 'temperature']]
        if sensor_cols:
            st.subheader("📊 Additional Sensor Data")
            
            sensor_fig = make_subplots(
                rows=len(sensor_cols), cols=1,
                subplot_titles=[col.replace('_', ' ').title() for col in sensor_cols],
                vertical_spacing=0.05
            )
            
            colors = ['#2E86AB', '#A23B72', '#F18F01']
            
            for i, col in enumerate(sensor_cols):
                sensor_fig.add_trace(
                    go.Scatter(
                        x=df['cycle'],
                        y=df[col],
                        mode='lines',
                        name=col.replace('_', ' ').title(),
                        line=dict(color=colors[i % len(colors)])
                    ),
                    row=i+1, col=1
                )
            
            sensor_fig.update_layout(
                height=150*len(sensor_cols),
                template='plotly_white',
                showlegend=False
            )
            
            st.plotly_chart(sensor_fig, use_container_width=True)
    
    def render_predictions(self):
        """Render predictions section."""
        st.markdown('<div class="section-header"><h2>🎯 Predictions & Analysis</h2></div>', unsafe_allow_html=True)
        
        if st.session_state.processed_data is None:
            st.warning("Please process the data first.")
            return
        
        # Generate predictions
        predictions_data = self.generate_predictions()
        
        if predictions_data:
            # SOH Predictions
            self.render_soh_predictions(predictions_data)
            
            # RUL Estimation
            self.render_rul_estimation(predictions_data)
            
            # Attention Analysis
            if 'attention_weights' in predictions_data:
                self.render_attention_analysis(predictions_data)
            
            # Model comparison
            self.render_model_comparison(predictions_data)
    
    def render_soh_predictions(self, predictions_data):
        """Render SOH predictions."""
        st.subheader("🔮 State of Health Predictions")
        
        df = st.session_state.uploaded_data
        processed_df = st.session_state.processed_data
        
        # Create prediction visualization
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=df['cycle'],
            y=processed_df['capacity_denoised'],
            mode='lines+markers',
            name='Historical SOH',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=4)
        ))
        
        # Predictions
        if 'soh_predictions' in predictions_data:
            pred_cycles = np.arange(
                df['cycle'].iloc[-1] + 1,
                df['cycle'].iloc[-1] + 1 + len(predictions_data['soh_predictions'])
            )
            
            fig.add_trace(go.Scatter(
                x=pred_cycles,
                y=predictions_data['soh_predictions'],
                mode='lines+markers',
                name='Predicted SOH',
                line=dict(color='#ff7f0e', width=2, dash='dash'),
                marker=dict(size=4)
            ))
        
        # Failure threshold
        rul_params = st.session_state.rul_params
        failure_capacity = rul_params['nominal_capacity'] * rul_params['failure_threshold']
        
        fig.add_hline(
            y=failure_capacity,
            line_dash="dot",
            line_color="red",
            annotation_text=f"Failure Threshold ({failure_capacity:.2f} Ah)"
        )
        
        fig.update_layout(
            title="SOH Prediction and Degradation Trajectory",
            xaxis_title="Cycle",
            yaxis_title="State of Health (Ah)",
            template='plotly_white',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Prediction metrics
        if 'next_soh' in predictions_data:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Next Cycle SOH",
                    f"{predictions_data['next_soh']:.3f} Ah",
                    delta=f"{predictions_data['next_soh'] - df['capacity'].iloc[-1]:.3f}"
                )
            
            with col2:
                degradation_rate = predictions_data.get('degradation_rate', 0)
                st.metric(
                    "Degradation Rate",
                    f"{degradation_rate:.4f} Ah/cycle"
                )
            
            with col3:
                current_retention = (df['capacity'].iloc[-1] / rul_params['nominal_capacity']) * 100
                st.metric(
                    "Current Retention",
                    f"{current_retention:.1f}%"
                )
    
    def render_rul_estimation(self, predictions_data):
        """Render RUL estimation results."""
        st.subheader("⏱️ Remaining Useful Life Estimation")
        
        if 'rul_cycles' in predictions_data:
            rul_cycles = predictions_data['rul_cycles']
            
            # RUL metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Estimated RUL", f"{rul_cycles} cycles")
            
            with col2:
                # Estimate days (assuming daily cycles)
                estimated_days = rul_cycles
                if estimated_days > 30:
                    st.metric("Estimated Time", f"{estimated_days//30:.0f} months")
                else:
                    st.metric("Estimated Time", f"{estimated_days} days")
            
            with col3:
                confidence = predictions_data.get('rul_confidence', 'Medium')
                st.metric("Confidence", confidence)
            
            with col4:
                remaining_capacity = predictions_data.get('capacity_at_failure', 0)
                st.metric("Capacity at EoL", f"{remaining_capacity:.3f} Ah")
            
            # RUL trajectory
            if 'rul_trajectory' in predictions_data:
                rul_fig = go.Figure()
                
                trajectory = predictions_data['rul_trajectory']
                future_cycles = np.arange(1, len(trajectory) + 1)
                
                rul_fig.add_trace(go.Scatter(
                    x=future_cycles,
                    y=trajectory,
                    mode='lines+markers',
                    name='RUL Trajectory',
                    line=dict(color='#2ca02c', width=2),
                    marker=dict(size=4)
                ))
                
                # Mark failure point
                if rul_cycles < len(trajectory):
                    rul_fig.add_vline(
                        x=rul_cycles,
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"EoL at cycle {rul_cycles}"
                    )
                
                rul_fig.update_layout(
                    title="RUL Degradation Trajectory",
                    xaxis_title="Future Cycles",
                    yaxis_title="Predicted Capacity (Ah)",
                    template='plotly_white',
                    height=400
                )
                
                st.plotly_chart(rul_fig, use_container_width=True)
        else:
            st.warning("RUL estimation not available. Please check model predictions.")
    
    def render_attention_analysis(self, predictions_data):
        """Render attention weights analysis."""
        st.subheader("🧠 Attention Mechanism Analysis")
        
        attention_weights = predictions_data.get('attention_weights')
        if attention_weights is not None:
            # Average attention across samples
            if len(attention_weights.shape) > 1:
                avg_attention = np.mean(attention_weights, axis=0)
            else:
                avg_attention = attention_weights
            
            # Create attention heatmap
            timesteps = [f'T-{i}' for i in range(len(avg_attention)-1, -1, -1)]
            
            attention_fig = go.Figure(data=go.Heatmap(
                z=avg_attention.reshape(1, -1),
                x=timesteps,
                y=['Attention Weight'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Weight")
            ))
            
            attention_fig.update_layout(
                title="Attention Weights Distribution",
                xaxis_title="Time Steps (Most Recent → Oldest)",
                template='plotly_white',
                height=200
            )
            
            st.plotly_chart(attention_fig, use_container_width=True)
            
            # Attention insights
            max_attention_idx = np.argmax(avg_attention)
            max_attention_timestep = len(avg_attention) - max_attention_idx
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"🎯 **Most Important Timestep**: T-{max_attention_timestep} (Weight: {avg_attention[max_attention_idx]:.3f})")
            
            with col2:
                attention_entropy = -np.sum(avg_attention * np.log(avg_attention + 1e-8))
                if attention_entropy < 1.0:
                    focus_level = "High Focus"
                elif attention_entropy < 2.0:
                    focus_level = "Medium Focus"
                else:
                    focus_level = "Distributed"
                
                st.info(f"🔍 **Attention Pattern**: {focus_level} (Entropy: {attention_entropy:.2f})")
        else:
            st.info("Attention weights not available for this model.")
    
    def render_model_comparison(self, predictions_data):
        """Render model comparison section."""
        st.subheader("📈 Model Performance")
        
        # Model info
        if hasattr(self.model, 'get_model_info'):
            model_info = self.model.get_model_info()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Hidden Size", model_info.get('hidden_size', 'N/A'))
            
            with col2:
                st.metric("Layers", model_info.get('num_layers', 'N/A'))
            
            with col3:
                st.metric("Parameters", f"{model_info.get('total_parameters', 0):,}")
            
            with col4:
                st.metric("Attention Type", model_info.get('attention_type', 'N/A').title())
        
        # Quick baseline comparison if available
        if st.checkbox("Compare with Baseline"):
            self.render_baseline_comparison()
    
    def render_baseline_comparison(self):
        """Render baseline model comparison."""
        with st.spinner("Training baseline model for comparison..."):
            try:
                # Quick baseline using Bayesian Ridge
                processed_df = st.session_state.processed_data
                window_size = st.session_state.processing_options['window_size']
                
                # Create sliding windows for baseline
                from preprocessing.preprocessing import SlidingWindowGenerator
                window_gen = SlidingWindowGenerator(window_size=window_size)
                X, y = window_gen.generate_sequences(processed_df, target_column='capacity_denoised')
                
                # Split for quick evaluation
                split_idx = int(0.8 * len(X))
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                
                # Train simple baseline
                baseline = BayesianBaseline(method='bayesian_ridge', window_size=window_size)
                baseline.fit(X_train, y_train)
                
                # Make predictions
                baseline_pred = baseline.predict(X_test)
                
                # Get PA-LSTM predictions on same test set
                if hasattr(self.model, 'eval'):
                    self.model.eval()
                    with torch.no_grad():
                        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(self.device)
                        palstm_pred = self.model(X_test_tensor).cpu().numpy().flatten()
                else:
                    palstm_pred = np.random.randn(len(y_test))  # Fallback
                
                # Calculate metrics
                from sklearn.metrics import mean_squared_error, r2_score
                
                baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
                palstm_rmse = np.sqrt(mean_squared_error(y_test, palstm_pred))
                
                baseline_r2 = r2_score(y_test, baseline_pred)
                palstm_r2 = r2_score(y_test, palstm_pred)
                
                # Display comparison
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("PA-LSTM (Attention)")
                    st.metric("RMSE", f"{palstm_rmse:.4f}")
                    st.metric("R²", f"{palstm_r2:.4f}")
                
                with col2:
                    st.subheader("Bayesian Ridge (Baseline)")
                    st.metric("RMSE", f"{baseline_rmse:.4f}", delta=f"{baseline_rmse - palstm_rmse:.4f}")
                    st.metric("R²", f"{baseline_r2:.4f}", delta=f"{baseline_r2 - palstm_r2:.4f}")
                
                # Performance improvement
                if palstm_rmse < baseline_rmse:
                    improvement = ((baseline_rmse - palstm_rmse) / baseline_rmse) * 100
                    st.success(f"🎉 PA-LSTM shows {improvement:.1f}% improvement in RMSE over baseline!")
                else:
                    degradation = ((palstm_rmse - baseline_rmse) / baseline_rmse) * 100
                    st.warning(f"⚠️ PA-LSTM RMSE is {degradation:.1f}% higher than baseline.")
                
            except Exception as e:
                st.error(f"Error in baseline comparison: {e}")
    
    def render_help_section(self):
        """Render help and tips section."""
        with st.expander("ℹ️ How to Use & Battery Life Tips"):
            st.markdown("""
            ## 📖 How to Use This Application
            
            ### Data Upload
            1. **CSV Format**: Upload a CSV file with columns 'cycle' and 'capacity'
            2. **Optional Columns**: voltage_mean, current_mean, temperature for enhanced analysis
            3. **Sample Data**: Use "Generate Sample Data" button for demonstration
            
            ### Model Selection
            1. Choose from available trained models in the sidebar
            2. Models are automatically loaded with their optimal hyperparameters
            3. PA-LSTM models include attention mechanisms for better predictions
            
            ### Processing Options
            - **CEEMDAN Denoising**: Reduces measurement noise using advanced signal decomposition
            - **Window Size**: Number of historical cycles used for prediction (5-30 recommended)
            - **Normalization**: Feature scaling method (MinMax recommended for capacity data)
            
            ### Understanding Results
            - **SOH Prediction**: Next-cycle capacity and degradation trajectory
            - **RUL Estimation**: Cycles remaining until 70% capacity retention
            - **Attention Weights**: Which historical timesteps are most important for prediction
            - **Failure Threshold**: Configurable end-of-life criterion (default: 70% of nominal capacity)
            
            ---
            
            ## 🔋 Tips to Increase Battery Life
            
            ### Charging Practices
            - **Avoid Deep Discharge**: Don't let battery drop below 20%
            - **Partial Charging**: Charge to 80-90% for daily use
            - **Slow Charging**: Use lower current rates when possible
            - **Temperature Control**: Charge at room temperature (20-25°C)
            
            ### Usage Guidelines
            - **Avoid High Temperatures**: Keep battery below 35°C during operation
            - **Regular Use**: Don't store battery fully charged for extended periods
            - **Balanced Cycles**: Occasional full charge-discharge cycles for calibration
            - **Storage**: Store at 50-60% charge in cool, dry place
            
            ### Monitoring Signs
            - **Capacity Drop**: >20% reduction indicates aging
            - **Voltage Sag**: Significant voltage drop under load
            - **Temperature Rise**: Unusual heating during charging/use
            - **Cycle Count**: Track total charge-discharge cycles
            
            ### When to Replace
            - Capacity retention below 70% of nominal
            - Significant swelling or physical damage  
            - Unable to hold charge for normal usage period
            - Safety concerns (overheating, unusual behavior)
            """)
    
    def parse_windows_battery_report(self, file_content) -> pd.DataFrame:
        """Parse Windows battery report HTML/XML and extract battery data using regex."""
        try:
            # Helper function to sanitize and convert numeric strings
            def sanitize_number(text_value):
                """Remove commas, spaces, and units from numeric strings, then convert to float/int."""
                if text_value is None:
                    return None
                cleaned = re.sub(r'[,\s]', '', str(text_value))
                cleaned = re.sub(r'[a-zA-Z]+', '', cleaned)
                try:
                    return float(cleaned) if '.' in cleaned else int(cleaned)
                except (ValueError, AttributeError):
                    return None
            
            # Decode if bytes
            if isinstance(file_content, bytes):
                text = file_content.decode('utf-8', errors='ignore')
            else:
                text = file_content
            
            # Extract battery information using regex patterns
            design_capacity = None
            full_charge = None
            cycle_count = None
            voltage = None
            
            # Debug expander to show what we're looking for
            with st.expander("🔍 Debug: Parsing Details", expanded=False):
                st.write("Looking for battery data in the file...")
            
            # Pattern 1: Try to find DesignCapacity in XML tags (now accepts commas/spaces)
            design_match = re.search(r'<DesignCapacity[^>]*>([\d,\.\s]+)</DesignCapacity>', text, re.IGNORECASE)
            if design_match:
                design_capacity = sanitize_number(design_match.group(1))
                if design_capacity:
                    with st.expander("🔍 Debug: Parsing Details", expanded=False):
                        st.success(f"Found DesignCapacity in XML: {design_capacity} mWh")
            
            # Pattern 2: Try to find FullChargeCapacity in XML tags (now accepts commas/spaces)
            charge_match = re.search(r'<FullChargeCapacity[^>]*>([\d,\.\s]+)</FullChargeCapacity>', text, re.IGNORECASE)
            if charge_match:
                full_charge = sanitize_number(charge_match.group(1))
                if full_charge:
                    with st.expander("🔍 Debug: Parsing Details", expanded=False):
                        st.success(f"Found FullChargeCapacity in XML: {full_charge} mWh")
            
            # Pattern 3: Try to find CycleCount in XML tags (now accepts commas/spaces)
            cycle_match = re.search(r'<CycleCount[^>]*>([\d,\.\s]+)</CycleCount>', text, re.IGNORECASE)
            if cycle_match:
                cycle_count = sanitize_number(cycle_match.group(1))
                if cycle_count:
                    with st.expander("🔍 Debug: Parsing Details", expanded=False):
                        st.success(f"Found CycleCount in XML: {cycle_count}")
            
            # Pattern 4: Try to find Voltage (multiple patterns, now accepts commas/spaces)
            voltage_patterns = [
                r'<Voltage[^>]*>([\d,\.\s]+)</Voltage>',
                r'<DesignVoltage[^>]*>([\d,\.\s]+)</DesignVoltage>',
                r'Voltage="([\d,\.\s]+)"'
            ]
            for pattern in voltage_patterns:
                voltage_match = re.search(pattern, text, re.IGNORECASE)
                if voltage_match:
                    raw_voltage = sanitize_number(voltage_match.group(1))
                    if raw_voltage:
                        voltage = float(raw_voltage) / 1000
                        with st.expander("🔍 Debug: Parsing Details", expanded=False):
                            st.success(f"Found Voltage: {voltage}V")
                        break
            
            # Alternative patterns if above don't work - look in HTML tables
            if design_capacity is None or full_charge is None:
                with st.expander("🔍 Debug: Parsing Details", expanded=False):
                    st.info("XML tags not found, trying HTML table patterns...")
                
                # More comprehensive HTML table patterns for design capacity (now accepts commas/spaces)
                design_patterns = [
                    r'DESIGN CAPACITY.*?([\d,\.\s]{4,})\s*mWh',
                    r'Design[- ]?Capacity[:\s]+([\d,\.\s]{4,})',
                    r'<td[^>]*>\s*DESIGN CAPACITY\s*</td>\s*<td[^>]*>\s*([\d,\.\s]{4,})',
                    r'Design.*?Capacity.*?</td>\s*<td[^>]*>\s*([\d,\.\s]{4,})',
                    r'DESIGN\s+CAPACITY\s+</th>.*?<td[^>]*>([\d,\.\s]{4,})',
                    r'>Design capacity<.*?>([\d,\.\s]{4,})\s*mWh',
                    r'Design capacity.*?([\d,\.\s]{4,})\s*mW',
                ]
                
                for pattern in design_patterns:
                    design_alt = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                    if design_alt:
                        design_capacity = sanitize_number(design_alt.group(1))
                        if design_capacity:
                            with st.expander("🔍 Debug: Parsing Details", expanded=False):
                                st.success(f"Found DesignCapacity in HTML table: {design_capacity} mWh")
                            break
                
                # More comprehensive patterns for full charge capacity (now accepts commas/spaces)
                charge_patterns = [
                    r'FULL CHARGE CAPACITY.*?([\d,\.\s]{4,})\s*mWh',
                    r'Full[- ]?Charge[- ]?Capacity[:\s]+([\d,\.\s]{4,})',
                    r'<td[^>]*>\s*FULL CHARGE CAPACITY\s*</td>\s*<td[^>]*>\s*([\d,\.\s]{4,})',
                    r'Full.*?Charge.*?Capacity.*?</td>\s*<td[^>]*>\s*([\d,\.\s]{4,})',
                    r'FULL\s+CHARGE\s+CAPACITY\s+</th>.*?<td[^>]*>([\d,\.\s]{4,})',
                    r'>Full charge capacity<.*?>([\d,\.\s]{4,})\s*mWh',
                    r'Full charge capacity.*?([\d,\.\s]{4,})\s*mW',
                ]
                
                for pattern in charge_patterns:
                    charge_alt = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                    if charge_alt:
                        full_charge = sanitize_number(charge_alt.group(1))
                        if full_charge:
                            with st.expander("🔍 Debug: Parsing Details", expanded=False):
                                st.success(f"Found FullChargeCapacity in HTML table: {full_charge} mWh")
                            break
            
            # Try to extract from Recent Usage or Battery Capacity History tables
            if design_capacity is None or full_charge is None:
                with st.expander("🔍 Debug: Parsing Details", expanded=False):
                    st.info("Looking in Battery Capacity History and Recent Usage sections...")
                
                # Look for recent/latest battery capacity data (now accepts commas/spaces)
                recent_patterns = [
                    r'<tr[^>]*>\s*<td[^>]*>.*?</td>\s*<td[^>]*>([\d,\.\s]{4,})</td>\s*<td[^>]*>([\d,\.\s]{4,})</td>',
                    r'([\d,\.\s]{4,})\s*mWh.*?([\d,\.\s]{4,})\s*mWh',
                ]
                
                for pattern in recent_patterns:
                    matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
                    if matches:
                        # Take the first match as it's usually the most recent
                        if len(matches[0]) >= 2:
                            try:
                                val1 = sanitize_number(matches[0][0])
                                val2 = sanitize_number(matches[0][1])
                                if val1 and val2:
                                    # Larger value is likely design, smaller is current
                                    if design_capacity is None:
                                        design_capacity = max(val1, val2)
                                    if full_charge is None:
                                        full_charge = min(val1, val2)
                                    with st.expander("🔍 Debug: Parsing Details", expanded=False):
                                        st.success(f"Found capacity data in history table: Design={design_capacity}, Current={full_charge}")
                                    break
                            except:
                                continue
            
            # Try to find cycle count in tables if not found in XML (now accepts commas/spaces)
            if cycle_count is None:
                cycle_patterns = [
                    r'CYCLE COUNT.*?([\d,\.\s]+)',
                    r'Cycle[- ]?Count[:\s]+([\d,\.\s]+)',
                    r'<td[^>]*>\s*CYCLE COUNT\s*</td>\s*<td[^>]*>\s*([\d,\.\s]+)',
                ]
                
                for pattern in cycle_patterns:
                    cycle_alt = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                    if cycle_alt:
                        cycle_count = sanitize_number(cycle_alt.group(1))
                        if cycle_count:
                            with st.expander("🔍 Debug: Parsing Details", expanded=False):
                                st.success(f"Found CycleCount in HTML table: {cycle_count}")
                            break
            
            if design_capacity and full_charge:
                # Use voltage if found, otherwise estimate based on capacity range
                if voltage is None:
                    # Estimate voltage based on typical battery capacity ranges
                    if design_capacity < 30000:
                        voltage = 7.6  # Typical for smaller batteries
                    elif design_capacity < 60000:
                        voltage = 11.1  # Typical for medium batteries
                    else:
                        voltage = 14.8  # Typical for larger batteries
                    st.warning(f"⚠️ Voltage not found in report, using estimated voltage: {voltage}V")
                else:
                    st.success(f"✅ Voltage parsed from report: {voltage}V")
                
                # Convert mWh to Ah
                design_wh = design_capacity / 1000
                current_wh = full_charge / 1000
                design_ah = design_wh / voltage
                current_ah = current_wh / voltage
                
                # Use cycle count if available, otherwise default to 1
                if cycle_count is None or cycle_count == 0:
                    cycle_count = 1
                    st.info(f"ℹ️ Cycle count not found, using default: {cycle_count}")
                else:
                    st.success(f"✅ Cycle count: {cycle_count}")
                
                # Create simple DataFrame with single data point
                df = pd.DataFrame({
                    'cycle': [cycle_count],
                    'capacity': [current_ah]
                })
                
                # Create metadata dict with design capacity and other extracted values
                metadata = {
                    'design_capacity_ah': design_ah,
                    'full_charge_capacity_ah': current_ah,
                    'design_capacity_mwh': design_capacity,
                    'full_charge_capacity_mwh': full_charge,
                    'voltage': voltage,
                    'cycle_count': cycle_count,
                    'battery_health_pct': (current_ah/design_ah)*100,
                    'source': 'windows_battery_report',
                    'voltage_estimated': (voltage in [7.6, 11.1, 14.8])  # True if voltage was estimated
                }
                
                st.success(f"✅ Successfully parsed Windows battery report!")
                st.info(f"📊 Extracted data: Cycle {cycle_count}, Capacity {current_ah:.4f} Ah ({current_wh:.2f} Wh), Health {(current_ah/design_ah)*100:.1f}%")
                
                return df, metadata
            else:
                st.error("❌ Could not extract capacity data from battery report")
                
                # Show what we found/didn't find
                with st.expander("🔍 Debug Information - What was found?", expanded=True):
                    st.write("**Search Results:**")
                    if design_capacity is not None:
                        st.success(f"✅ Design Capacity: {design_capacity} mWh")
                    else:
                        st.error("❌ Design Capacity: Not found")
                    
                    if full_charge is not None:
                        st.success(f"✅ Full Charge Capacity: {full_charge} mWh")
                    else:
                        st.error("❌ Full Charge Capacity: Not found")
                    
                    if cycle_count is not None:
                        st.success(f"✅ Cycle Count: {cycle_count}")
                    else:
                        st.warning("⚠️ Cycle Count: Not found (will use default)")
                    
                    st.write("\n**File Preview (first 500 characters):**")
                    st.code(text[:500], language="html")
                
                st.info("💡 Please make sure this is a valid Windows battery report file (generated by 'powercfg /batteryreport')")
                st.info("📝 If you have a regular CSV file with battery data (cycle,capacity columns), rename it to remove any HTML/XML markers")
                return None, None
                
        except Exception as e:
            st.error(f"❌ Error parsing battery report: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            return None, None
    
    def load_uploaded_data(self, uploaded_file) -> pd.DataFrame:
        """Load and validate uploaded data from any file format."""
        try:
            # Show file info
            file_ext = uploaded_file.name.split('.')[-1].lower()
            st.info(f"📁 File: {uploaded_file.name} ({uploaded_file.size} bytes) | Type: {file_ext.upper()}")
            
            df = None
            
            # Try to parse based on file extension
            if file_ext in ['csv', 'txt', 'data']:
                # CSV/Text files - try to parse first, then check if it's HTML
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding='utf-8')
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding='latin-1')
                except Exception as e:
                    # If CSV parsing fails, check if it's HTML
                    uploaded_file.seek(0)
                    first_bytes = uploaded_file.read(200).decode('utf-8', errors='ignore').lower()
                    uploaded_file.seek(0)
                    
                    if '<!doctype' in first_bytes or '<html' in first_bytes or '<?xml version' in first_bytes:
                        st.info("🔍 Detected Windows Battery Report inside .csv file - attempting to parse...")
                        uploaded_file.seek(0)
                        file_content = uploaded_file.read()
                        
                        # Try to parse as battery report
                        df, metadata = self.parse_windows_battery_report(file_content)
                        
                        if df is not None:
                            # Store metadata in session state
                            st.session_state['battery_metadata'] = metadata
                            st.warning("⚠️ Note: Battery report contains only a single data point. For better predictions, run laptop_battery_diagnostics.py regularly to build history!")
                            return df
                        else:
                            return None
                    
                    # Try tab-separated as last resort
                    try:
                        uploaded_file.seek(0)
                        df = pd.read_csv(uploaded_file, sep='\t', encoding='utf-8')
                    except:
                        raise e
                    
            elif file_ext in ['xlsx', 'xls']:
                # Excel files
                st.info("📊 Detected Excel file - reading first sheet...")
                df = pd.read_excel(uploaded_file, engine='openpyxl' if file_ext == 'xlsx' else None)
                
            elif file_ext == 'json':
                # JSON files
                st.info("📋 Detected JSON file - parsing...")
                uploaded_file.seek(0)
                data = uploaded_file.read()
                import json
                json_data = json.loads(data)
                if isinstance(json_data, list):
                    df = pd.DataFrame(json_data)
                elif isinstance(json_data, dict):
                    df = pd.DataFrame([json_data])
                    
            elif file_ext in ['html', 'htm', 'xml']:
                # HTML/XML files (Windows battery report) - try to parse directly!
                st.info("🔍 Detected Windows Battery Report - attempting to parse...")
                uploaded_file.seek(0)
                file_content = uploaded_file.read()
                
                # Try to parse the battery report
                df, metadata = self.parse_windows_battery_report(file_content)
                
                if df is not None:
                    # Store metadata in session state
                    st.session_state['battery_metadata'] = metadata
                    st.warning("⚠️ Note: Battery report contains only a single data point. For better predictions, run laptop_battery_diagnostics.py regularly to build history!")
                    return df
                else:
                    return None
                
            elif file_ext in ['pdf', 'doc', 'docx']:
                # PDF/Word files
                st.warning(f"⚠️ {file_ext.upper()} files are not directly supported for battery data.")
                st.markdown("""
                ### 💡 Suggested Solutions:
                
                **Option 1: Use the Battery Diagnostics Script**
                ```bash
                python laptop_battery_diagnostics.py
                ```
                This will generate a proper CSV file for you!
                
                **Option 2: Convert manually**
                - Extract the data from your PDF/DOC
                - Create a CSV file with these columns: `cycle`, `capacity`
                - Upload the CSV file
                
                **Example CSV format:**
                ```
                cycle,capacity
                1,2.00
                2,1.98
                3,1.95
                ```
                """)
                return None
            else:
                st.warning(f"⚠️ Unknown file format: {file_ext}")
                st.info("Trying to parse as CSV...")
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file)
            
            # If we got a dataframe, validate it
            if df is not None:
                # Show preview
                st.write("**📋 Preview (first 5 rows):**")
                st.dataframe(df.head(), use_container_width=True)
                
                # Check if columns exist (case-insensitive and flexible mapping)
                df.columns = [col.strip().lower() for col in df.columns]
                
                # Flexible column mapping - handle different naming conventions
                column_mapping = {}
                
                # Find cycle column (various names)
                cycle_names = ['cycle', 'cycles', 'cycle_count', 'cyclecount', 'cycle_number', 'iteration']
                for col in df.columns:
                    if any(name in col for name in cycle_names):
                        column_mapping['cycle'] = col
                        break
                
                # Find capacity column (various names)
                capacity_names = ['capacity', 'cap', 'charge', 'ah', 'mah', 'current_capacity', 'full_charge']
                for col in df.columns:
                    if any(name in col for name in capacity_names):
                        column_mapping['capacity'] = col
                        break
                
                # If direct cycle/capacity columns exist, use them
                if 'cycle' in df.columns:
                    column_mapping['cycle'] = 'cycle'
                if 'capacity' in df.columns:
                    column_mapping['capacity'] = 'capacity'
                
                # Apply mapping
                if len(column_mapping) == 2:
                    df = df.rename(columns={v: k for k, v in column_mapping.items()})
                    st.success(f"✅ Detected columns: cycle='{column_mapping['cycle']}', capacity='{column_mapping['capacity']}'")
                else:
                    st.error(f"❌ Could not find required columns in your file")
                    st.info(f"💡 Your file has these columns: {list(df.columns)}")
                    st.markdown("""
                    ### Required format:
                    - Column 1: `cycle` (charge cycle number)
                    - Column 2: `capacity` (battery capacity in Ah)
                    
                    **Use laptop_battery_diagnostics.py to generate the correct format!**
                    """)
                    return None
                
                # Basic validation
                if len(df) < 10:
                    st.warning(f"⚠️ Only {len(df)} data point(s) found. For better predictions, collect more data over time!")
                    if len(df) == 1:
                        st.info("💡 This appears to be a single battery snapshot. You can still view current battery health, but predictions require historical data (10+ points).")
                    else:
                        st.info(f"💡 Run laptop_battery_diagnostics.py {10 - len(df)} more times to reach 10 data points for predictions!")
                    # Don't return None - allow single data points for health check
                
                if df['capacity'].isna().all():
                    st.error("❌ Capacity column contains no valid data")
                    return None
                
                # Clean data
                original_len = len(df)
                df = df.dropna(subset=['cycle', 'capacity'])
                df = df.sort_values('cycle').reset_index(drop=True)
                
                removed = original_len - len(df)
                if removed > 0:
                    st.info(f"🧹 Removed {removed} rows with missing data")
                
                # Create metadata for CSV files by inferring design capacity
                # Use first capacity value as design capacity (assumes data starts when battery was new/good)
                # Fallback to max capacity if that makes more sense
                design_cap_from_first = df['capacity'].iloc[0]
                design_cap_from_max = df['capacity'].max()
                
                # Use max if it's significantly higher than first (>5%), otherwise use first
                if design_cap_from_max > design_cap_from_first * 1.05:
                    design_capacity_inferred = design_cap_from_max
                    inference_method = "max_capacity"
                else:
                    design_capacity_inferred = design_cap_from_first
                    inference_method = "first_capacity"
                
                # Create CSV metadata
                csv_metadata = {
                    'design_capacity_ah': design_capacity_inferred,
                    'full_charge_capacity_ah': df['capacity'].iloc[-1],
                    'cycle_count': int(df['cycle'].iloc[-1]),
                    'battery_health_pct': (df['capacity'].iloc[-1] / design_capacity_inferred) * 100,
                    'source': 'csv_upload',
                    'design_capacity_inference': inference_method,
                    'voltage_estimated': True  # CSV doesn't contain voltage info
                }
                
                # Store metadata in session state
                st.session_state['battery_metadata'] = csv_metadata
                st.info(f"ℹ️ Design capacity inferred from {inference_method}: {design_capacity_inferred:.4f} Ah")
                
                return df
            
            return None
            
        except pd.errors.EmptyDataError:
            st.error("❌ The file is empty. Please upload a valid file.")
            return None
        except pd.errors.ParserError:
            st.error("❌ Unable to parse the file.")
            st.info("💡 Please use laptop_battery_diagnostics.py to generate a proper CSV file!")
            return None
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")
            st.markdown("""
            ### 🔧 Troubleshooting:
            
            **Best Solution:** Use the battery diagnostics script!
            ```bash
            python laptop_battery_diagnostics.py
            ```
            
            This will automatically:
            - Collect your battery data
            - Generate a CSV file
            - Format it correctly for upload
            
            Then upload the generated `battery_data_for_prediction_*.csv` file!
            """)
            return None
    
    def generate_sample_data(self) -> pd.DataFrame:
        """Generate sample battery data for demonstration."""
        np.random.seed(42)
        
        # Simulation parameters
        cycles = np.arange(1, 151)
        nominal_capacity = 2.0
        
        # Realistic degradation model
        linear_deg = 0.002 * cycles
        nonlinear_deg = 0.00001 * cycles ** 1.5
        
        # Capacity with noise and periodic drops
        capacity = nominal_capacity * (1 - linear_deg - nonlinear_deg)
        capacity += np.random.normal(0, 0.015, len(cycles))  # Measurement noise
        
        # Add periodic capacity drops (knee points)
        for i in [30, 70, 120]:
            if i < len(capacity):
                capacity[i:] *= 0.98
        
        # Ensure minimum capacity
        capacity = np.maximum(capacity, 0.5)
        
        # Additional sensor data
        voltage_mean = 3.7 + np.random.normal(0, 0.05, len(cycles)) - 0.2 * (linear_deg + nonlinear_deg)
        current_mean = 1.5 + np.random.normal(0, 0.1, len(cycles))
        temperature = 25 + np.random.normal(0, 3, len(cycles)) + 0.1 * cycles  # Slight warming over time
        
        df = pd.DataFrame({
            'cycle': cycles,
            'capacity': capacity,
            'voltage_mean': voltage_mean,
            'current_mean': current_mean,
            'temperature': temperature
        })
        
        return df
    
    def get_available_models(self) -> list:
        """Get list of available trained models."""
        models_dir = Path("models_saved")
        available_models = []
        
        if models_dir.exists():
            # Look for common model files
            model_patterns = ["*.pth", "best_model.pth", "palstm_*.pth"]
            
            for pattern in model_patterns:
                model_files = list(models_dir.glob(pattern))
                for model_file in model_files:
                    if model_file.is_file():
                        available_models.append(str(model_file))
        
        # Remove duplicates and sort
        available_models = sorted(list(set(available_models)))
        
        return available_models
    
    def load_model(self, model_path: str):
        """Load selected model."""
        try:
            with st.spinner(f"Loading model from {model_path}..."):
                self.model = self.evaluator.load_model(model_path)
                st.session_state.model_loaded = True
                st.success(f"✅ Model loaded successfully from {Path(model_path).name}")
                
                # Display model info
                if hasattr(self.model, 'get_model_info'):
                    model_info = self.model.get_model_info()
                    st.info(f"Model: {model_info.get('total_parameters', 0):,} parameters, "
                           f"{model_info.get('hidden_size', 'N/A')} hidden units")
        
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            st.session_state.model_loaded = False
    
    def process_data(self, df: pd.DataFrame):
        """Process uploaded data with selected options."""
        options = st.session_state.processing_options
        
        try:
            with st.spinner("Processing data..."):
                # Initialize preprocessor
                self.preprocessor = BatteryPreprocessor(
                    scaler_type=options['scaler_type'],
                    use_ceemdan=options['use_ceemdan'],
                    ceemdan_method='auto'
                )
                
                # Process data
                processed_df = self.preprocessor.fit_transform(df, target_column='capacity')
                st.session_state.processed_data = processed_df
                
                # Show processing stats
                if options['use_ceemdan']:
                    preprocessing_stats = self.preprocessor.get_preprocessing_info()
                    if 'ceemdan' in preprocessing_stats:
                        ceemdan_stats = preprocessing_stats['ceemdan']
                        noise_reduction = ceemdan_stats.get('noise_reduction', 0) * 100
                        st.success(f"✅ CEEMDAN denoising applied: {noise_reduction:.1f}% noise reduction")
        
        except Exception as e:
            st.error(f"❌ Error processing data: {e}")
            st.session_state.processed_data = None
    
    def generate_predictions(self) -> dict:
        """Generate model predictions and analysis."""
        if self.model is None or st.session_state.processed_data is None:
            return {}
        
        try:
            processed_df = st.session_state.processed_data
            options = st.session_state.processing_options
            rul_params = st.session_state.rul_params
            
            # Create sliding windows for prediction
            window_gen = SlidingWindowGenerator(window_size=options['window_size'])
            X, y = window_gen.generate_sequences(
                processed_df, 
                target_column='capacity_denoised'
            )
            
            if len(X) == 0:
                st.warning("Not enough data for prediction. Try reducing window size.")
                return {}
            
            # Use last sequence for next-step prediction
            last_sequence = X[-1:] 
            
            self.model.eval()
            with torch.no_grad():
                # Next cycle prediction
                X_tensor = torch.tensor(last_sequence, dtype=torch.float32).to(self.device)
                next_soh = self.model(X_tensor).cpu().numpy()[0, 0]
                
                # Get attention weights
                attention_weights = None
                try:
                    _, attention = self.model(X_tensor, return_attention=True)
                    attention_weights = attention.cpu().numpy()
                except:
                    pass
                
                # RUL estimation
                rul_results = self.evaluator.estimate_rul(
                    model=self.model,
                    initial_sequence=last_sequence,
                    nominal_capacity=rul_params['nominal_capacity'],
                    failure_threshold=rul_params['failure_threshold'],
                    max_predictions=100
                )
                
                # Calculate degradation rate
                recent_capacity = processed_df['capacity_denoised'].tail(10)
                if len(recent_capacity) >= 2:
                    degradation_rate = np.polyfit(range(len(recent_capacity)), recent_capacity, 1)[0]
                else:
                    degradation_rate = 0
                
                predictions_data = {
                    'next_soh': float(next_soh),
                    'rul_cycles': rul_results['rul_cycles'],
                    'rul_trajectory': rul_results.get('predicted_trajectory', []),
                    'capacity_at_failure': rul_results.get('capacity_at_failure'),
                    'degradation_rate': float(degradation_rate),
                    'attention_weights': attention_weights,
                    'soh_predictions': rul_results.get('predicted_trajectory', [])[:20]  # Show first 20 future predictions
                }
                
                return predictions_data
        
        except Exception as e:
            st.error(f"❌ Error generating predictions: {e}")
            return {}


def main():
    """Main application entry point."""
    app = BatteryMonitorApp()
    app.run()


if __name__ == '__main__':
    main()
