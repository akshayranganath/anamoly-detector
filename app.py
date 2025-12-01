import streamlit as st
import pandas as pd
import plotly.express as px
from statsmodels.tsa.arima.model import ARIMA
import numpy as np
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(
    page_title="Anomaly Detection Dashboard",
    page_icon="📊",
    layout="wide"
)

class ARIMA_DF:
    def __init__(self, df: pd.DataFrame, date_col: str):
        # Prepare data for ARIMA
        self.df_arima = df.copy()
        self.df_arima[date_col] = pd.to_datetime(self.df_arima[date_col])
        self.df_arima = self.df_arima.sort_values(date_col)
        self.df_arima.set_index(date_col, inplace=True)

        # Save this as original dataframe for later use
        self.df_original = self.df_arima.copy()

        self.date_col = date_col
        # Define anomaly threshold (e.g., 2.5 standard deviations)
        self.threshold = 2.5

    def compute_ARIMA(self, value_col: str, start_date=None, end_date=None):
        # If start and end date is specified, slice the data
        if start_date != None and end_date != None:
            # Convert to pandas Timestamp if needed and ensure proper slicing
            start_ts = pd.Timestamp(start_date)
            end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)  # Include end date
            self.df_arima = self.df_original.loc[start_ts:end_ts].copy()
        else:
            self.df_arima = self.df_original.copy()

        # Set the value column
        self.value_col = value_col

        # Cleanup if existing calculations exist
        if 'predicted' in self.df_arima.columns:
            self.df_arima = self.df_arima.drop(['predicted', 'residual', 'is_anomaly'], axis=1, errors='ignore')

        # Fit ARIMA model (p=1, d=1, q=1 is a good starting point)
        self.model = ARIMA(self.df_arima[self.value_col], order=(1, 1, 1))
        self.model_fit = self.model.fit()

        # Get predictions (fitted values)
        self.predictions = self.model_fit.fittedvalues

        # Calculate residuals (actual - predicted)
        self.residuals = self.df_arima[self.value_col] - self.predictions

        self.std_residuals = self.residuals.std()
        self.anomaly_threshold = self.threshold * self.std_residuals

        # Identify anomalies
        self.df_arima['predicted'] = self.predictions
        self.df_arima['residual'] = self.residuals

        # Exclude first observation(s) where ARIMA can't make reliable predictions
        # For ARIMA(p,d,q), the first d observations won't have predictions
        # We'll also check for NaN or zero predictions to be safe
        valid_predictions = (self.df_arima['predicted'].notna()) & (self.df_arima['predicted'] != 0)
        self.df_arima['is_anomaly'] = valid_predictions & (np.abs(self.residuals) > self.anomaly_threshold)

    def get_summary(self):
        return {
            'total_points': len(self.df_arima),
            'num_anomalies': self.df_arima['is_anomaly'].sum(),
            'std_residuals': self.std_residuals,
            'anomaly_threshold': self.anomaly_threshold,
            'anomalies': self.df_arima[self.df_arima['is_anomaly']][[self.value_col, 'predicted', 'residual']]
        }

    def plot_ARIMA(self):
        # Visualize ARIMA anomaly detection
        fig = go.Figure()

        # Add actual values
        fig.add_trace(go.Scatter(
            x=self.df_arima.index,
            y=self.df_arima[self.value_col],
            mode='lines',
            name='Actual',
            line=dict(color='blue', width=2)
        ))

        # Add predicted values
        fig.add_trace(go.Scatter(
            x=self.df_arima.index,
            y=self.df_arima['predicted'],
            mode='lines',
            name='ARIMA Predicted',
            line=dict(color='green', width=1, dash='dash')
        ))

        # Add upper and lower bounds
        upper_bound = self.df_arima['predicted'] + self.anomaly_threshold
        lower_bound = self.df_arima['predicted'] - self.anomaly_threshold

        fig.add_trace(go.Scatter(
            x=self.df_arima.index,
            y=upper_bound,
            mode='lines',
            name='Upper Threshold',
            line=dict(color='orange', width=1, dash='dot'),
            showlegend=True
        ))

        fig.add_trace(go.Scatter(
            x=self.df_arima.index,
            y=lower_bound,
            mode='lines',
            name='Lower Threshold',
            line=dict(color='orange', width=1, dash='dot'),
            showlegend=True
        ))

        # Highlight anomalies
        anomalies = self.df_arima[self.df_arima['is_anomaly']]
        if len(anomalies) > 0:
            fig.add_trace(go.Scatter(
                x=anomalies.index,
                y=anomalies[self.value_col],
                mode='markers',
                name='Anomalies',
                marker=dict(color='red', size=10, symbol='circle', line=dict(width=2, color='darkred'))
            ))

        fig.update_layout(
            title='ARIMA-Based Anomaly Detection',
            xaxis_title='Date',
            yaxis_title=self.value_col,
            hovermode='x unified',
            height=600
        )

        return fig

    def plot_residuals(self):
        # Plot residuals to see deviations from expected values
        fig_residuals = go.Figure()

        # Plot residuals
        fig_residuals.add_trace(go.Scatter(
            x=self.df_arima.index,
            y=self.df_arima['residual'],
            mode='lines+markers',
            name='Residuals',
            line=dict(color='purple', width=1),
            marker=dict(size=4)
        ))

        # Add threshold lines
        fig_residuals.add_hline(y=self.anomaly_threshold, line_dash="dash", line_color="red",
                                annotation_text=f"+{self.threshold}σ")
        fig_residuals.add_hline(y=-self.anomaly_threshold, line_dash="dash", line_color="red",
                                annotation_text=f"-{self.threshold}σ")
        fig_residuals.add_hline(y=0, line_dash="dot", line_color="gray")

        # Highlight anomaly points
        anomalies = self.df_arima[self.df_arima['is_anomaly']]
        if len(anomalies) > 0:
            fig_residuals.add_trace(go.Scatter(
                x=anomalies.index,
                y=anomalies['residual'],
                mode='markers',
                name='Anomalies',
                marker=dict(color='red', size=10, symbol='circle', line=dict(width=2, color='darkred'))
            ))

        fig_residuals.update_layout(
            title='ARIMA Residuals (Actual - Predicted)',
            xaxis_title='Date',
            yaxis_title='Residual Value',
            hovermode='x unified',
            height=400
        )

        return fig_residuals


# Authentication function
def check_password():
    """Returns `True` if the user had the correct password."""
    
    def password_entered():
        """Checks whether a password entered by the user is correct."""
        if (
            st.session_state["username"] == "Cloudinary"
            and st.session_state["password"] == "CldRocks!2025"
        ):
            st.session_state["password_correct"] = True
            del st.session_state["password"]  # Don't store password
            del st.session_state["username"]  # Don't store username
        else:
            st.session_state["password_correct"] = False

    # Return True if password is validated
    if st.session_state.get("password_correct", False):
        return True

    # Show login form
    st.markdown("## 🔐 Login")
    st.markdown("Please enter your credentials to access the dashboard.")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.text_input("Username", key="username", placeholder="Enter username")
        st.text_input("Password", type="password", key="password", placeholder="Enter password")
        st.button("Login", on_click=password_entered, type="primary", use_container_width=True)
        
        if "password_correct" in st.session_state and not st.session_state["password_correct"]:
            st.error("😕 Username or password incorrect")
    
    return False


# Streamlit App
def main():
    # Check authentication first
    if not check_password():
        st.stop()  # Stop execution if not authenticated
    
    # Add logout button in sidebar
    with st.sidebar:
        st.markdown("---")
        if st.button("🚪 Logout"):
            st.session_state["password_correct"] = False
            st.rerun()
    
    st.title("📊 Usage Anomaly Detection Dashboard")
    st.markdown("""
    This dashboard uses ARIMA-based anomaly detection to identify unusual spikes or drops in your usage data.
    Upload your data file to get started.
    """)

    # File upload
    uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'])

    if uploaded_file is not None:
        # Load data
        df = pd.read_csv(uploaded_file)
        
        st.success(f"✅ File uploaded successfully! Found {len(df)} rows.")
        
        # Show data preview
        with st.expander("📋 Data Preview"):
            st.dataframe(df.head(10))
        
        # Detect date column and numeric columns
        date_col = 'REPORT_DATE'  # Default, but we can make this configurable
        
        # Convert date column to datetime to get min/max
        df[date_col] = pd.to_datetime(df[date_col])
        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date()
        
        st.markdown("---")
        
        # Configuration section
        st.header("⚙️ Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Date Range")
            st.info(f"Available data range: {min_date} to {max_date}")
            
            start_date = st.date_input(
                "Start Date",
                value=min_date,
                min_value=min_date,
                max_value=max_date
            )
            
            end_date = st.date_input(
                "End Date",
                value=max_date,
                min_value=min_date,
                max_value=max_date
            )
        
        with col2:
            st.subheader("Metric Selection")
            
            # Get numeric columns (excluding date)
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            
            if not numeric_cols:
                st.error("No numeric columns found in the dataset!")
                return
            
            value_col = st.selectbox(
                "Select metric to analyze",
                options=numeric_cols,
                help="Choose the column you want to analyze for anomalies"
            )
            
            # Threshold adjustment
            threshold = st.slider(
                "Anomaly Threshold (σ)",
                min_value=1.5,
                max_value=4.0,
                value=2.5,
                step=0.1,
                help="Higher values = less sensitive (fewer anomalies detected)"
            )
        
        # Validate date range
        if start_date > end_date:
            st.error("❌ Start date must be before end date!")
            return
        
        st.markdown("---")
        
        # Run analysis button
        if st.button("🔍 Detect Anomalies", type="primary"):
            with st.spinner("Analyzing data with ARIMA model..."):
                try:
                    # Initialize ARIMA detector
                    arima = ARIMA_DF(df=df, date_col=date_col)
                    arima.threshold = threshold
                    
                    # Compute ARIMA with properly formatted dates
                    arima.compute_ARIMA(
                        value_col=value_col,
                        start_date=start_date,
                        end_date=end_date
                    )
                    
                    # Get summary
                    summary = arima.get_summary()
                    
                    # Display actual date range being analyzed
                    actual_start = arima.df_arima.index.min().date()
                    actual_end = arima.df_arima.index.max().date()
                    
                    st.markdown("---")
                    st.header("📈 Analysis Results")
                    st.info(f"📅 Analyzing data from **{actual_start}** to **{actual_end}**")
                    
                    # Display summary metrics
                    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                    
                    with metric_col1:
                        st.metric("Total Data Points", summary['total_points'])
                    
                    with metric_col2:
                        st.metric("Anomalies Detected", summary['num_anomalies'])
                    
                    with metric_col3:
                        st.metric("Residual Std Dev", f"{summary['std_residuals']:.2f}")
                    
                    with metric_col4:
                        st.metric("Threshold", f"±{summary['anomaly_threshold']:.2f}")
                    
                    # Show anomalies table
                    if summary['num_anomalies'] > 0:
                        st.subheader("🚨 Detected Anomalies")
                        st.dataframe(
                            summary['anomalies'].style.format({
                                value_col: "{:.2f}",
                                'predicted': "{:.2f}",
                                'residual': "{:.2f}"
                            }),
                            use_container_width=True
                        )
                    else:
                        st.info("✅ No anomalies detected in the selected date range.")
                    
                    # Plot ARIMA chart
                    st.subheader("📊 ARIMA Anomaly Detection Chart")
                    fig = arima.plot_ARIMA()
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Plot residuals
                    st.subheader("📉 Residuals Analysis")
                    fig_residuals = arima.plot_residuals()
                    st.plotly_chart(fig_residuals, use_container_width=True)
                    
                    # Interpretation guide
                    with st.expander("ℹ️ How to interpret these charts"):
                        st.markdown("""
                        ### ARIMA Anomaly Detection Chart
                        - **Blue line**: Your actual data
                        - **Green dashed line**: ARIMA model predictions
                        - **Orange dotted lines**: Anomaly thresholds (±{:.1f} standard deviations)
                        - **Red circles**: Detected anomalies
                        
                        ### Residuals Analysis
                        - Shows the difference between actual and predicted values
                        - Points outside the red dashed lines are considered anomalies
                        - Values close to zero indicate the model is predicting well
                        
                        ### What causes anomalies?
                        Anomalies can indicate:
                        - Unusual usage spikes or drops
                        - System issues or outages
                        - Marketing campaigns or events
                        - Data quality issues
                        """.format(threshold))
                
                except Exception as e:
                    st.error(f"❌ Error during analysis: {str(e)}")
                    st.exception(e)
    
    else:
        # Show instructions when no file is uploaded
        st.info("👆 Please upload a CSV file to begin analysis")
        
        st.markdown("""
        ### Expected CSV Format
        Your CSV file should contain:
        - A date column (named `REPORT_DATE`)
        - One or more numeric columns to analyze (e.g., `HITS_IMAGE`, `BW_VIDEO`, `BW_IMAGE`)
        
        ### Example:
        ```
        REPORT_DATE,HITS_IMAGE,BW_VIDEO,BW_IMAGE
        2025-06-15,81568685,3810925299656,4452009275863
        2025-06-16,67890123,2987654321098,3456789012345
        ...
        ```
        """)


if __name__ == "__main__":
    main()

