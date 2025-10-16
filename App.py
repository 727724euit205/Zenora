import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib 
import os    
from datetime import datetime, timedelta
import time

DAILY_SCREEN_TIME_MIN_COL = 'daily_screen_time_min'
NUM_APP_SWITCHES_COL = 'num_app_switches'
SLEEP_HOURS_COL = 'sleep_hours'
NOTIFICATION_COUNT_COL = 'notification_count'
SOCIAL_MEDIA_TIME_MIN_COL = 'social_media_time_min'
FOCUS_SCORE_COL = 'focus_score'
MOOD_SCORE_COL = 'mood_score'
ANXIETY_LEVEL_COL = 'anxiety_level'
DIGITAL_WELLBEING_SCORE_COL = 'digital_wellbeing_score' # The target variable

FEATURE_COLS = [
    DAILY_SCREEN_TIME_MIN_COL,
    NUM_APP_SWITCHES_COL,
    SLEEP_HOURS_COL,
    NOTIFICATION_COUNT_COL,
    SOCIAL_MEDIA_TIME_MIN_COL,
    FOCUS_SCORE_COL,
    MOOD_SCORE_COL,
    ANXIETY_LEVEL_COL
]

MENTAL_HEALTH_SCORE_COL = DIGITAL_WELLBEING_SCORE_COL

MODEL_PATH = 'mental_health_classifier.pkl'

USER_HISTORY_FILE = 'user_wellbeing_history.csv'


st.set_page_config(
    page_title="ZENORA - Digital Well-Being Companion",
    page_icon="logo.jpg",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI/UX
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #6366f1;
        --secondary-color: #8b5cf6;
        --success-color: #10b981;
        --warning-color: #f59e0b;
        --danger-color: #ef4444;
        --bg-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: black;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .main-header p {
        font-size: 1.2rem;
        opacity: 0.95;
    }
    
    /* Card styling */
    .custom-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
        border-left: 5px solid #6366f1;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .custom-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.15);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Sidebar radio button styling */
    [data-testid="stSidebar"] .stRadio > label {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stRadio > div {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stRadio > div > label {
        color: black !important;
    }
    
    [data-testid="stSidebar"] .stRadio > div > label > div {
        color: black !important;
    }
    
    [data-testid="stSidebar"] label {
        color: black !important;
    }
    
    [data-testid="stSidebar"] p {
        color: black !important;
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: black;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Input field styling */
    .stNumberInput>div>div>input, .stSlider {
        border-radius: 10px;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: black;
        text-align: center;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    
    /* Success/Warning/Error boxes */
    .stSuccess, .stWarning, .stError, .stInfo {
        border-radius: 10px;
        padding: 1rem;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #f8f9fa;
        border-radius: 10px;
        font-weight: 600;
    }
    
    /* Quiz option styling */
    .stRadio > label {
        background-color: black;
        padding: 0.5rem;
        border-radius: 8px;
        margin: 0.25rem 0;
    }
    
    /* Progress indicator */
    .progress-bar {
        height: 8px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
        background-color: #f8f9fa;
        color: black;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: black;
    }
</style>
""", unsafe_allow_html=True)
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

# Timer session state
if 'timer_running' not in st.session_state:
    st.session_state.timer_running = False
if 'timer_paused' not in st.session_state:
    st.session_state.timer_paused = False
if 'timer_start_time' not in st.session_state:
    st.session_state.timer_start_time = None
if 'timer_duration' not in st.session_state:
    st.session_state.timer_duration = 300  # Default 5 minutes in seconds
if 'timer_elapsed' not in st.session_state:
    st.session_state.timer_elapsed = 0
if 'timer_pause_time' not in st.session_state:
    st.session_state.timer_pause_time = 0

# Focus session state
if 'focus_running' not in st.session_state:
    st.session_state.focus_running = False
if 'focus_paused' not in st.session_state:
    st.session_state.focus_paused = False
if 'focus_start_time' not in st.session_state:
    st.session_state.focus_start_time = None
if 'focus_duration' not in st.session_state:
    st.session_state.focus_duration = 1500  # Default 25 minutes (Pomodoro)
if 'focus_elapsed' not in st.session_state:
    st.session_state.focus_elapsed = 0
if 'focus_sessions_completed' not in st.session_state:
    st.session_state.focus_sessions_completed = 0
if 'focus_break_reminder' not in st.session_state:
    st.session_state.focus_break_reminder = True
if 'focus_reminders' not in st.session_state:
    st.session_state.focus_reminders = []

# Enhanced Sidebar
st.sidebar.markdown("""
<div style='text-align: center; padding: 1rem 0;'>
    <img src='data:image/jpeg;base64,{}' style='width: 120px; height: auto; border-radius: 10px; object-fit: contain; box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3); margin-bottom: 1rem;' />
    <h1 style='color: black; font-size: 2rem; margin: 0.5rem 0;'>ZENORA</h1>
    <p style='color: #666; font-size: 0.85rem; margin: 0;'>Your Digital Well-Being Companion</p>
</div>
""".format(__import__('base64').b64encode(open('logo.jpg', 'rb').read()).decode()), unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='color: black;'>📍 Navigation</h3>", unsafe_allow_html=True)
page = st.sidebar.radio("", [
    "🏠 Predict Your Well-being",
    "📊 Digital Habits Dashboard",
    "👨‍👩‍👧 Worried About Your Teen?",
    "📝 Digital Habits Quiz",
    "🎯 Focus Session",
    "🧘 Breathing Exercise"
], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='padding: 1rem; background: #f8f9fa; border-radius: 10px; margin-top: 2rem;'>
    <h4 style='color: #667eea; margin-bottom: 0.5rem;'>💡 Quick Tips</h4>
    <ul style='font-size: 0.85rem; color: black;'>
        <li>Track daily habits</li>
        <li>Monitor trends</li>
        <li>Set healthy goals</li>
        <li>Take regular breaks</li>
    </ul>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_ml_model():
    """
    Loads the pre-trained ML model from disk.
    """
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                model = joblib.load(f)
            return model, True, "Model loaded successfully!"
        except Exception as e:
            return None, False, f"Error loading model: {e}"
    else:
        return None, False, "Model file not found. Please train the model first."

if not st.session_state.model_loaded:
    with st.spinner("Attempting to load ML model..."):
        model, loaded_status, status_msg = load_ml_model()
        
        st.session_state.model = model
        st.session_state.model_loaded = loaded_status
        
        if loaded_status:
            st.sidebar.success(f"ML Model Status: {status_msg}")
        else:
            st.sidebar.error(f"ML Model Status: {status_msg}")
            st.sidebar.info("To enable ML prediction, please run your training script (e.g., `python train_model.py`) in your terminal first to train and save the model.")

def save_to_history(user_input_data, predicted_class):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    history_entry = pd.DataFrame({
        'timestamp': [timestamp],
        **user_input_data, 
        'predicted_wellbeing_class': [predicted_class]
    })

    history_cols = ['timestamp'] + FEATURE_COLS + ['predicted_wellbeing_class']
    
    if not os.path.exists(USER_HISTORY_FILE):
        history_entry.to_csv(USER_HISTORY_FILE, index=False, columns=history_cols)
    else:
        history_entry.to_csv(USER_HISTORY_FILE, mode='a', header=False, index=False, columns=history_cols)
    st.success("Your check-in has been saved to your history!")

@st.cache_data(ttl=60) 
def load_user_history():
    if os.path.exists(USER_HISTORY_FILE):
        df_history = pd.read_csv(USER_HISTORY_FILE)
        df_history['timestamp'] = pd.to_datetime(df_history['timestamp'])
        return df_history
    return pd.DataFrame(columns=['timestamp'] + FEATURE_COLS + ['predicted_wellbeing_class'])


# Predict Your Well-being Page 
if page == "🏠 Predict Your Well-being":
    # Hero Header with Logo
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2.5rem; border-radius: 20px; text-align: center; box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3); margin-bottom: 2rem;'>
        <img src='data:image/jpeg;base64,{}' style='width: 150px; height: auto; border-radius: 15px; object-fit: contain; border: 4px solid white; box-shadow: 0 4px 15px rgba(0,0,0,0.2); margin-bottom: 1rem;' />
        <h1 style='font-size: 3.5rem; font-weight: 700; color: white; margin: 1rem 0 0.5rem 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);'>ZENORA</h1>
        <p style='font-size: 1.3rem; color: white; margin: 0; opacity: 0.95;'>Discover the Impact of Your Digital Habits on Your Mental Health</p>
    </div>
    """.format(__import__('base64').b64encode(open('logo.jpg', 'rb').read()).decode()), unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem;'>
        <p style='font-size: 1.1rem; color: #333; margin: 0; text-align: center;'>
            Are you curious about how your daily screen time, app usage, and other digital behaviors might be influencing your well-being?
            <br><strong>Enter your details below, and our AI model will predict your digital well-being category.</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.model_loaded:
        st.warning("⚠️ Our AI model is not yet ready. Please ensure you have run your training script (e.g., `python train_model.py`) to train and save the model (`mental_health_classifier.pkl`).")
    else:
        st.markdown("<h3 style='color: #667eea; margin-top: 2rem;'>📝 Tell Us About Your Digital Habits & Well-being</h3>", unsafe_allow_html=True)
        
        # Create tabs for better organization
        tab1, tab2, tab3, tab4 = st.tabs(["📱 Digital Usage", "😴 Well-being Metrics", "🎯 Mental State", "😊 Current Emotions"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                user_daily_screen_time = st.number_input(
                    "📺 Daily Screen Time (Minutes)", 
                    min_value=0.0, max_value=1440.0, value=300.0, step=10.0, 
                    help="Total time spent on screens per day."
                )
                user_num_app_switches = st.number_input(
                    "🔄 App Switches Per Day", 
                    min_value=0, max_value=500, value=50, 
                    help="How many times you switch between apps daily."
                )
            with col2:
                user_notification_count = st.number_input(
                    "🔔 Daily Notifications", 
                    min_value=0, max_value=1000, value=100, 
                    help="Approximate number of notifications received daily."
                )
                user_social_media_time = st.number_input(
                    "📱 Social Media Time (Minutes)", 
                    min_value=0.0, max_value=1440.0, value=120.0, step=10.0, 
                    help="Time spent specifically on social media platforms."
                )
        
        with tab2:
            user_sleep_hours = st.slider(
                "😴 Sleep Hours Per Night", 
                min_value=0.0, max_value=12.0, value=7.0, step=0.5, 
                help="Average hours of sleep per night."
            )
            st.markdown(f"<p style='text-align: center; font-size: 1.2rem; color: #667eea;'><strong>{user_sleep_hours} hours</strong></p>", unsafe_allow_html=True)
        
        with tab3:
            user_focus_score = st.slider(
                "🎯 Focus Score (1-10)", 
                min_value=1.0, max_value=10.0, value=7.0, step=0.1, 
                help="How well you can focus on tasks (1=poor, 10=excellent)."
            )
            user_mood_score = st.slider(
                "😊 Mood Score (1-10)", 
                min_value=1.0, max_value=10.0, value=7.0, step=0.1, 
                help="Your general mood (1=very low, 10=very high)."
            )
            user_anxiety_level = st.slider(
                "😰 Anxiety Level (1-10)", 
                min_value=1.0, max_value=10.0, value=5.0, step=0.1, 
                help="Your general anxiety level (1=very low, 10=very high)."
            )
        
        with tab4:
            st.markdown("<h4 style='color: #667eea; text-align: center;'>How are you feeling right now?</h4>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center; color: #666;'>Select all emotions that describe your current state:</p>", unsafe_allow_html=True)
            
            # Emotion categories with emojis
            col_e1, col_e2, col_e3 = st.columns(3)
            
            with col_e1:
                st.markdown("**😊 Positive Emotions:**")
                emotion_happy = st.checkbox("😊 Happy", key="em_happy")
                emotion_excited = st.checkbox("🤩 Excited", key="em_excited")
                emotion_calm = st.checkbox("😌 Calm", key="em_calm")
                emotion_grateful = st.checkbox("🙏 Grateful", key="em_grateful")
                emotion_energetic = st.checkbox("⚡ Energetic", key="em_energetic")
            
            with col_e2:
                st.markdown("**😔 Negative Emotions:**")
                emotion_sad = st.checkbox("😢 Sad", key="em_sad")
                emotion_anxious = st.checkbox("😰 Anxious", key="em_anxious")
                emotion_stressed = st.checkbox("😫 Stressed", key="em_stressed")
                emotion_angry = st.checkbox("😠 Angry", key="em_angry")
                emotion_frustrated = st.checkbox("😤 Frustrated", key="em_frustrated")
            
            with col_e3:
                st.markdown("**😐 Neutral Emotions:**")
                emotion_tired = st.checkbox("😴 Tired", key="em_tired")
                emotion_bored = st.checkbox("😑 Bored", key="em_bored")
                emotion_confused = st.checkbox("😕 Confused", key="em_confused")
                emotion_neutral = st.checkbox("😐 Neutral", key="em_neutral")
                emotion_overwhelmed = st.checkbox("🤯 Overwhelmed", key="em_overwhelmed")
            
            # Calculate emotion-based adjustments
            positive_emotions = sum([emotion_happy, emotion_excited, emotion_calm, emotion_grateful, emotion_energetic])
            negative_emotions = sum([emotion_sad, emotion_anxious, emotion_stressed, emotion_angry, emotion_frustrated])
            neutral_emotions = sum([emotion_tired, emotion_bored, emotion_confused, emotion_neutral, emotion_overwhelmed])
            
            total_emotions_selected = positive_emotions + negative_emotions + neutral_emotions
            
            if total_emotions_selected > 0:
                st.markdown(f"<p style='text-align: center; margin-top: 1rem;'><strong>Selected:</strong> {positive_emotions} positive, {negative_emotions} negative, {neutral_emotions} neutral</p>", unsafe_allow_html=True)
            
        if st.button("✨ Predict My Digital Well-being"):
            user_input_data = {
                DAILY_SCREEN_TIME_MIN_COL: [user_daily_screen_time],
                NUM_APP_SWITCHES_COL: [user_num_app_switches],
                SLEEP_HOURS_COL: [user_sleep_hours],
                NOTIFICATION_COUNT_COL: [user_notification_count],
                SOCIAL_MEDIA_TIME_MIN_COL: [user_social_media_time],
                FOCUS_SCORE_COL: [user_focus_score],
                MOOD_SCORE_COL: [user_mood_score],
                ANXIETY_LEVEL_COL: [user_anxiety_level]
            }
            user_input_df = pd.DataFrame(user_input_data)
            
            # Get ML model prediction
            predicted_class = st.session_state.model.predict(user_input_df)[0]
            
            # Analyze emotions and adjust mood/anxiety scores
            emotion_adjustment = 0
            
            # Calculate emotion impact
            if total_emotions_selected > 0:
                # Positive emotions boost well-being
                if positive_emotions >= 3:
                    emotion_adjustment -= 2  # Reduces poor wellbeing score
                elif positive_emotions >= 2:
                    emotion_adjustment -= 1
                
                # Negative emotions reduce well-being
                if negative_emotions >= 3:
                    emotion_adjustment += 3  # Increases poor wellbeing score
                elif negative_emotions >= 2:
                    emotion_adjustment += 2
                elif negative_emotions >= 1:
                    emotion_adjustment += 1
                
                # Neutral/mixed emotions have moderate impact
                if neutral_emotions >= 3:
                    emotion_adjustment += 1
                
                # Adjust mood and anxiety based on emotions
                if negative_emotions > positive_emotions:
                    user_mood_score = max(1.0, user_mood_score - (negative_emotions * 0.5))
                    user_anxiety_level = min(10.0, user_anxiety_level + (negative_emotions * 0.5))
                elif positive_emotions > negative_emotions:
                    user_mood_score = min(10.0, user_mood_score + (positive_emotions * 0.3))
                    user_anxiety_level = max(1.0, user_anxiety_level - (positive_emotions * 0.3))
            
            # Apply rule-based overrides for clear poor well-being indicators
            poor_wellbeing_score = 0 + emotion_adjustment
            
            # Check for excessive screen time
            if user_daily_screen_time > 700:  # >700 minutes (11.67 hours) - Critical
                poor_wellbeing_score += 4
            elif user_daily_screen_time > 400:  # >400 minutes (6.67 hours) - Moderate concern
                poor_wellbeing_score += 2
            
            # Check for excessive app switches (>150 per day)
            if user_num_app_switches > 150:
                poor_wellbeing_score += 3
            elif user_num_app_switches > 100:
                poor_wellbeing_score += 2
            
            # Check for excessive social media time (>4 hours = 240 minutes)
            if user_social_media_time > 240:
                poor_wellbeing_score += 2
            elif user_social_media_time > 180:  # >3 hours
                poor_wellbeing_score += 1
            
            # Check for poor sleep (<6 hours)
            if user_sleep_hours < 6:
                poor_wellbeing_score += 2
            elif user_sleep_hours < 7:
                poor_wellbeing_score += 1
            
            # Check for excessive notifications (>200 per day)
            if user_notification_count > 200:
                poor_wellbeing_score += 2
            elif user_notification_count > 150:
                poor_wellbeing_score += 1
            
            # Check for low focus score
            if user_focus_score < 4:
                poor_wellbeing_score += 2
            elif user_focus_score < 6:
                poor_wellbeing_score += 1
            
            # Check for low mood score
            if user_mood_score < 4:
                poor_wellbeing_score += 2
            elif user_mood_score < 6:
                poor_wellbeing_score += 1
            
            # Check for high anxiety level
            if user_anxiety_level > 7:
                poor_wellbeing_score += 2
            elif user_anxiety_level > 5:
                poor_wellbeing_score += 1
            
            # Override prediction if clear indicators of poor well-being
            if poor_wellbeing_score >= 8:
                predicted_class = 0  # Force Low well-being
                override_applied = True
            elif poor_wellbeing_score >= 5 and predicted_class == 2:
                predicted_class = 1  # Downgrade from High to Moderate
                override_applied = True
            else:
                override_applied = False
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Display results in a beautiful card
            if predicted_class == 2:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(16, 185, 129, 0.3);'>
                    <h1 style='font-size: 3rem; margin: 0;'>🎉</h1>
                    <h2 style='margin: 1rem 0;'>High Digital Well-being!</h2>
                    <p style='font-size: 1.1rem; opacity: 0.95;'>Your digital habits seem to be in harmony with your mental health. You're likely managing your online presence effectively and maintaining a positive balance.</p>
                </div>
                """, unsafe_allow_html=True)
                
                with st.expander("💡 Suggestions to Maintain Your Balance", expanded=True):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("""
                        - ✅ **Mindful Engagement**: Continue to be intentional about your online time.
                        - ✅ **Explore Offline Hobbies**: Keep nurturing interests outside of screens.
                        """)
                    with col2:
                        st.markdown("""
                        - ✅ **Digital Detox Days**: Consider occasional full digital breaks to recharge.
                        - ✅ **Share Your Strategies**: Inspire others by sharing what works for you!
                        """)
            elif predicted_class == 1:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(245, 158, 11, 0.3);'>
                    <h1 style='font-size: 3rem; margin: 0;'>⚖️</h1>
                    <h2 style='margin: 1rem 0;'>Moderate Digital Well-being</h2>
                    <p style='font-size: 1.1rem; opacity: 0.95;'>Your digital well-being is in a moderate zone. You're doing well in many areas, but there might be opportunities to fine-tune your habits for even better mental health.</p>
                </div>
                """, unsafe_allow_html=True)
                
                with st.expander("💡 Suggestions for Improvement", expanded=True):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("""
                        - 📱 **Set Screen Time Limits**: Use phone settings or apps to monitor and limit daily usage.
                        - 🔕 **Notification Management**: Turn off non-essential notifications to reduce distractions.
                        - 🚫 **Digital-Free Zones**: Designate certain times or places as screen-free.
                        """)
                    with col2:
                        st.markdown("""
                        - 😴 **Prioritize Sleep**: Ensure consistent, adequate sleep, free from digital interruptions.
                        - 🧘 **Mindful Social Media**: Be aware of how social media makes you feel.
                        - ⏰ **Set Boundaries**: Create a healthy balance between online and offline life.
                        """)
            else: 
                st.markdown("""
                <div style='background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(239, 68, 68, 0.3);'>
                    <h1 style='font-size: 3rem; margin: 0;'>⚠️</h1>
                    <h2 style='margin: 1rem 0;'>Low Digital Well-being</h2>
                    <p style='font-size: 1.1rem; opacity: 0.95;'>Your digital well-being is currently in a low category. This suggests that your digital habits might be significantly impacting your mental health. It's a good time to consider making some changes.</p>
                </div>
                """, unsafe_allow_html=True)
                
                with st.expander("💡 Urgent Suggestions for Support", expanded=True):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("""
                        - 🆘 **Seek Professional Help**: Consider reaching out to a mental health professional.
                        - 🔌 **Implement a Digital Detox**: Try a short-term break from non-essential devices.
                        - 👥 **Focus on Real-World Connections**: Prioritize in-person interactions.
                        """)
                    with col2:
                        st.markdown("""
                        - 🏃 **Engage in Offline Activities**: Rediscover hobbies, exercise, or spend time in nature.
                        - 📅 **Create a Digital Schedule**: Plan specific times for online activities.
                        - 🔍 **Identify Triggers**: Understand what digital behaviors lead to negative feelings.
                        """)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Show emotional analysis
            if total_emotions_selected > 0:
                st.markdown("<br>", unsafe_allow_html=True)
                
                emotion_ratio = positive_emotions / max(1, total_emotions_selected)
                
                if emotion_ratio >= 0.6:
                    st.success(f"😊 **Emotional State**: You're experiencing mostly positive emotions ({positive_emotions}/{total_emotions_selected}). This is great for your well-being!")
                elif negative_emotions > positive_emotions:
                    st.warning(f"😔 **Emotional State**: You're experiencing more negative emotions ({negative_emotions}/{total_emotions_selected}). Your well-being assessment reflects this emotional state.")
                else:
                    st.info(f"😐 **Emotional State**: You're experiencing mixed emotions. Consider activities that boost your mood.")
            
            # Show warning if rule-based override was applied
            if override_applied:
                st.warning("""
                ⚠️ **Analysis Note**: Your digital habits show concerning patterns (excessive screen time, high app switches, 
                or other risk factors) that may negatively impact your well-being. The assessment has been adjusted to reflect these indicators.
                """)
            
            # Show detailed breakdown of concerning factors
            if poor_wellbeing_score >= 5:
                with st.expander("📊 Detailed Analysis of Your Digital Habits", expanded=False):
                    st.markdown("**Factors affecting your well-being:**")
                    
                    concerns = []
                    if user_daily_screen_time > 700:
                        concerns.append(f"🔴 **CRITICAL - Very High Screen Time**: {user_daily_screen_time:.0f} minutes/day ({user_daily_screen_time/60:.1f} hours)")
                    elif user_daily_screen_time > 400:
                        concerns.append(f"🟠 **MODERATE - High Screen Time**: {user_daily_screen_time:.0f} minutes/day ({user_daily_screen_time/60:.1f} hours)")
                    
                    if user_num_app_switches > 150:
                        concerns.append(f"🔴 **Excessive App Switching**: {user_num_app_switches} switches/day (>150)")
                    elif user_num_app_switches > 100:
                        concerns.append(f"🟠 **High App Switching**: {user_num_app_switches} switches/day (>100)")
                    
                    if user_social_media_time > 240:
                        concerns.append(f"🔴 **Very High Social Media Use**: {user_social_media_time:.0f} minutes/day (>4 hours)")
                    elif user_social_media_time > 180:
                        concerns.append(f"🟠 **High Social Media Use**: {user_social_media_time:.0f} minutes/day (>3 hours)")
                    
                    if user_sleep_hours < 6:
                        concerns.append(f"🔴 **Insufficient Sleep**: {user_sleep_hours:.1f} hours/night (<6 hours)")
                    elif user_sleep_hours < 7:
                        concerns.append(f"🟠 **Below Recommended Sleep**: {user_sleep_hours:.1f} hours/night (<7 hours)")
                    
                    if user_notification_count > 200:
                        concerns.append(f"🔴 **Excessive Notifications**: {user_notification_count} notifications/day (>200)")
                    elif user_notification_count > 150:
                        concerns.append(f"🟠 **High Notifications**: {user_notification_count} notifications/day (>150)")
                    
                    if user_focus_score < 4:
                        concerns.append(f"🔴 **Very Low Focus**: Score {user_focus_score:.1f}/10")
                    elif user_focus_score < 6:
                        concerns.append(f"🟠 **Low Focus**: Score {user_focus_score:.1f}/10")
                    
                    if user_mood_score < 4:
                        concerns.append(f"🔴 **Very Low Mood**: Score {user_mood_score:.1f}/10")
                    elif user_mood_score < 6:
                        concerns.append(f"🟠 **Low Mood**: Score {user_mood_score:.1f}/10")
                    
                    if user_anxiety_level > 7:
                        concerns.append(f"🔴 **High Anxiety**: Level {user_anxiety_level:.1f}/10")
                    elif user_anxiety_level > 5:
                        concerns.append(f"🟠 **Elevated Anxiety**: Level {user_anxiety_level:.1f}/10")
                    
                    if concerns:
                        for concern in concerns:
                            st.markdown(f"- {concern}")
                    else:
                        st.markdown("✅ No major concerns detected in your digital habits.")
            
            st.info("⚕️ **Disclaimer**: This prediction is based on patterns learned from the provided dataset and is not a clinical diagnosis. For personalized advice or if you are experiencing mental health concerns, please consult a qualified professional.")

            save_to_history(user_input_data, predicted_class)


# Digital Habits Dashboard Page 
if page == "📊 Digital Habits Dashboard":
    st.markdown("""
    <div class='main-header'>
        <h1>📊 Digital Habits Dashboard</h1>
        <p>Track Your Digital Well-being Trends Over Time</p>
    </div>
    """, unsafe_allow_html=True)

    df_history = load_user_history()

    if df_history.empty:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%); padding: 3rem; border-radius: 20px; text-align: center;'>
            <h2 style='color: #0369a1;'>📭 No History Yet</h2>
            <p style='font-size: 1.1rem; color: #0c4a6e;'>Start tracking your digital well-being by making your first check-in!</p>
            <p style='margin-top: 1rem;'>👉 Go to <strong>Predict Your Well-being</strong> to begin your journey.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Display summary metrics
        latest_entry = df_history.iloc[-1]
        avg_screen_time = df_history[DAILY_SCREEN_TIME_MIN_COL].mean()
        avg_sleep = df_history[SLEEP_HOURS_COL].mean()
        total_checkins = len(df_history)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Total Check-ins</div>
                <div class='metric-value'>{total_checkins}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Avg Screen Time</div>
                <div class='metric-value'>{avg_screen_time:.0f}<span style='font-size: 1rem;'>min</span></div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>Avg Sleep</div>
                <div class='metric-value'>{avg_sleep:.1f}<span style='font-size: 1rem;'>hrs</span></div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            class_labels = {0: "Low", 1: "Moderate", 2: "High"}
            latest_status = class_labels.get(latest_entry['predicted_wellbeing_class'], "Unknown")
            status_color = "#10b981" if latest_entry['predicted_wellbeing_class'] == 2 else "#f59e0b" if latest_entry['predicted_wellbeing_class'] == 1 else "#ef4444"
            st.markdown(f"""
            <div style='background: {status_color}; padding: 1.5rem; border-radius: 15px; color: white; text-align: center; box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);'>
                <div class='metric-label'>Current Status</div>
                <div class='metric-value' style='font-size: 1.5rem;'>{latest_status}</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_filter1, col_filter2 = st.columns([3, 1])
        with col_filter1:
            st.markdown("<h3 style='color: #667eea;'>📅 Filter Your History</h3>", unsafe_allow_html=True)
        with col_filter2:
            time_range = st.selectbox(
                "Time Range",
                ["All Time", "Last 7 Days", "Last 30 Days", "Today"],
                index=0 
            )

        filtered_df = df_history.copy()
        current_time = datetime.now()

        if time_range == "Today":
            filtered_df = filtered_df[filtered_df['timestamp'].dt.date == current_time.date()]
        elif time_range == "Last 7 Days":
            seven_days_ago = current_time - timedelta(days=7)
            filtered_df = filtered_df[filtered_df['timestamp'] >= seven_days_ago]
        elif time_range == "Last 30 Days":
            thirty_days_ago = current_time - timedelta(days=30)
            filtered_df = filtered_df[filtered_df['timestamp'] >= thirty_days_ago]
        
        if filtered_df.empty:
            st.warning(f"⚠️ No data available for the '{time_range}' period.")
        else:
            st.markdown(f"<h3 style='color: #667eea; margin-top: 2rem;'>📈 Digital Well-being Trends ({time_range})</h3>", unsafe_allow_html=True)
            class_labels = {0: "Low", 1: "Moderate", 2: "High"}
            filtered_df['predicted_wellbeing_label'] = filtered_df['predicted_wellbeing_class'].map(class_labels)

            # Enhanced trend chart
            fig_trend = px.line(filtered_df.sort_values('timestamp'), 
                                x='timestamp', 
                                y='predicted_wellbeing_class',
                                color='predicted_wellbeing_label',
                                title='Predicted Digital Well-being Over Time',
                                labels={'timestamp': 'Date & Time', 'predicted_wellbeing_class': 'Well-being Class'},
                                markers=True,
                                color_discrete_map={"Low": "#ef4444", "Moderate": "#f59e0b", "High": "#10b981"})
            fig_trend.update_layout(
                yaxis_tickvals=[0, 1, 2], 
                yaxis_ticktext=["Low", "Moderate", "High"],
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12),
                hovermode='x unified'
            )
            st.plotly_chart(fig_trend, use_container_width=True)

            st.markdown(f"<h3 style='color: #667eea; margin-top: 2rem;'>📊 Habits Overview ({time_range})</h3>", unsafe_allow_html=True)
            
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                fig_screen_time = px.area(filtered_df.sort_values('timestamp'), 
                                          x='timestamp', 
                                          y=DAILY_SCREEN_TIME_MIN_COL, 
                                          title='Daily Screen Time Over Time',
                                          labels={'timestamp': 'Date & Time', DAILY_SCREEN_TIME_MIN_COL: 'Minutes'},
                                          color_discrete_sequence=['#667eea'])
                fig_screen_time.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_screen_time, use_container_width=True)

            with col_chart2:
                fig_sleep_hours = px.area(filtered_df.sort_values('timestamp'), 
                                          x='timestamp', 
                                          y=SLEEP_HOURS_COL, 
                                          title='Sleep Hours Over Time',
                                          labels={'timestamp': 'Date & Time', SLEEP_HOURS_COL: 'Hours'},
                                          color_discrete_sequence=['#8b5cf6'])
                fig_sleep_hours.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_sleep_hours, use_container_width=True)


# Worried About Your Teen? (Risk Analyzer) Tab (Rule-Based) 
if page == "👨‍👩‍👧 Worried About Your Teen?":
    st.markdown("""
    <div class='main-header'>
        <h1>👨‍👩‍👧 Teen Digital Well-being Risk Analyzer</h1>
        <p>Anonymous Risk Assessment Tool for Parents</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem; border-left: 5px solid #f59e0b;'>
        <p style='font-size: 1rem; color: #92400e; margin: 0;'>
            <strong>⚠️ Disclaimer:</strong> This tool provides a <strong>rule-based risk indication</strong> for awareness purposes only. 
            It is <strong>NOT a clinical diagnosis</strong> and should not replace professional medical or psychological advice.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<h3 style='color: #667eea;'>📝 Enter Family Member's Digital Habits</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        risk_age_group = st.selectbox("👤 Age Group", ["Under 13", "13-17", "18-24", "25+"])
        risk_device_time = st.slider("⏰ Daily Device Time (Hours)", min_value=0, max_value=16, value=6)
        st.markdown(f"<p style='text-align: center; color: #667eea;'><strong>{risk_device_time} hours/day</strong></p>", unsafe_allow_html=True)
    
    with col2:
        risk_social_media_usage = st.slider("📱 Daily Social Media Usage (Hours)", min_value=0, max_value=10, value=4)
        st.markdown(f"<p style='text-align: center; color: #667eea;'><strong>{risk_social_media_usage} hours/day</strong></p>", unsafe_allow_html=True)
        risk_sleep_quality = st.selectbox("😴 Sleep Quality", ["Excellent", "Good", "Fair", "Poor"])
        
    risk_app_usage = st.multiselect("📲 Primary App Usage", 
                                    ["Social Media", "Gaming", "Educational", "Streaming/Entertainment", "Productivity"],
                                    help="Select all that apply")

    if st.button("🔍 Analyze Risk Level"):
        risk_score = 0

        if risk_age_group == "Under 13" and risk_device_time > 4:
            risk_score += 3
        elif risk_age_group == "13-17" and risk_device_time > 7:
            risk_score += 4
        elif risk_age_group == "18-24" and risk_device_time > 9:
            risk_score += 2

        if "Social Media" in risk_app_usage and risk_social_media_usage > 5:
            risk_score += 5
        elif risk_social_media_usage > 3:
            risk_score += 2

        if risk_sleep_quality == "Poor":
            risk_score += 5
        elif risk_sleep_quality == "Fair":
            risk_score += 2

        if risk_device_time > 8 and risk_social_media_usage > 4:
            risk_score += 3

        st.markdown("<br>", unsafe_allow_html=True)
        
        if risk_score >= 10:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(239, 68, 68, 0.3);'>
                <h1 style='font-size: 3rem; margin: 0;'>🔴</h1>
                <h2 style='margin: 1rem 0;'>High Risk</h2>
                <p style='font-size: 1.1rem; opacity: 0.95;'>This combination of habits suggests a <strong>high potential risk</strong> for digital well-being concerns. It's highly recommended to observe and consider professional guidance.</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("📋 Recommended Actions", expanded=True):
                st.markdown("""
                - 🆘 **Seek Professional Guidance**: Consider consulting a mental health professional or counselor
                - 💬 **Open Communication**: Have honest conversations about digital habits and concerns
                - 📵 **Set Clear Boundaries**: Establish device-free times and zones
                - 👥 **Encourage Social Activities**: Promote in-person interactions and outdoor activities
                - 📊 **Monitor Progress**: Track changes and improvements over time
                """)
        elif risk_score >= 5:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(245, 158, 11, 0.3);'>
                <h1 style='font-size: 3rem; margin: 0;'>🟠</h1>
                <h2 style='margin: 1rem 0;'>Moderate Risk</h2>
                <p style='font-size: 1.1rem; opacity: 0.95;'>This combination of habits suggests a <strong>moderate potential risk</strong>. It might be beneficial to encourage healthier digital habits and monitor for changes.</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("📋 Recommended Actions", expanded=True):
                st.markdown("""
                - ⏰ **Set Screen Time Limits**: Use parental controls and time management apps
                - 🎯 **Encourage Balance**: Promote a mix of online and offline activities
                - 😴 **Prioritize Sleep**: Ensure adequate sleep with device-free bedtime routines
                - 📱 **Monitor App Usage**: Be aware of which apps are being used most
                - 🗣️ **Regular Check-ins**: Have weekly conversations about digital well-being
                """)
        else:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(16, 185, 129, 0.3);'>
                <h1 style='font-size: 3rem; margin: 0;'>🟢</h1>
                <h2 style='margin: 1rem 0;'>Low Risk</h2>
                <p style='font-size: 1.1rem; opacity: 0.95;'>This combination of habits suggests a <strong>low potential risk</strong>. Continue to foster healthy digital practices.</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("📋 Recommended Actions", expanded=True):
                st.markdown("""
                - ✅ **Maintain Current Habits**: Keep up the good work with balanced digital usage
                - 🎓 **Educational Content**: Continue encouraging educational and productive app usage
                - 🌟 **Positive Reinforcement**: Acknowledge and praise healthy digital habits
                - 👀 **Stay Vigilant**: Continue monitoring for any changes in behavior
                - 🤝 **Open Dialogue**: Maintain open communication about technology use
                """)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("💡 **Remember**: This is a simplified model. Every individual is unique. Open communication and professional advice are key.")

#Digital Habits Checkup (Quiz) Page 
if page == "📝 Digital Habits Quiz":
    st.markdown("""
    <div class='main-header'>
        <h1>📝 Digital Habits Checkup Quiz</h1>
        <p>Discover Your Digital Personality</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%); padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem; text-align: center;'>
        <p style='font-size: 1.1rem; color: #3730a3; margin: 0;'>
            Answer a few quick questions to get a fun personality label for your digital habits!
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    quiz_score = 0

    st.markdown("<h3 style='color: #667eea;'>📋 Your Daily Habits</h3>", unsafe_allow_html=True)

    # Progress indicator
    st.markdown(f"""
    <div style='background: #f3f4f6; border-radius: 10px; padding: 0.5rem; margin-bottom: 2rem;'>
        <div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); height: 8px; border-radius: 10px; width: 100%;'></div>
    </div>
    """, unsafe_allow_html=True)
    
    q1 = st.radio("**1. 😴 Do you sleep with your phone nearby (e.g., on your bed, nightstand)?**", 
                  ["Yes, always", "Sometimes", "Rarely", "No, it's in another room"],
                  key="q1")
    if q1 == "Yes, always": quiz_score += 3
    elif q1 == "Sometimes": quiz_score += 1
    
    st.markdown("<br>", unsafe_allow_html=True)

    q2 = st.radio("**2. 📱 How often do you check social media during work/study/family time?**",
                  ["Constantly (every few minutes)", "Frequently (every hour or so)", "Occasionally", "Rarely/Never"],
                  key="q2")
    if q2 == "Constantly (every few minutes)": quiz_score += 4
    elif q2 == "Frequently (every hour or so)": quiz_score += 2
    elif q2 == "Occasionally": quiz_score += 1
    
    st.markdown("<br>", unsafe_allow_html=True)

    q3 = st.radio("**3. 🎯 When you have free time, what's your go-to activity?**",
                  ["Scrolling on my phone/device", "Watching TV/Streaming", "Reading a book/Doing a hobby", "Spending time with people/Outdoors"],
                  key="q3")
    if q3 == "Scrolling on my phone/device": quiz_score += 3
    elif q3 == "Watching TV/Streaming": quiz_score += 1
    
    st.markdown("<br>", unsafe_allow_html=True)

    q4 = st.radio("**4. 😰 How do you feel if you can't access your phone/device for a few hours?**",
                  ["Anxious/Irritable", "A little uneasy", "Neutral", "Relaxed/Relieved"],
                  key="q4")
    if q4 == "Anxious/Irritable": quiz_score += 4
    elif q4 == "A little uneasy": quiz_score += 2
    
    st.markdown("<br>", unsafe_allow_html=True)

    q5 = st.radio("**5. ⏰ Do you often find yourself spending more time online than you intended?**",
                  ["Yes, almost always", "Often", "Sometimes", "Rarely/Never"],
                  key="q5")
    if q5 == "Yes, almost always": quiz_score += 3
    elif q5 == "Often": quiz_score += 2
    elif q5 == "Sometimes": quiz_score += 1
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    q6 = st.radio("**6. 📊 Do you use apps to track or limit your screen time?**",
                  ["No, never", "I've tried, but it didn't stick", "Yes, sometimes", "Yes, regularly"],
                  key="q6")
    if q6 == "No, never": quiz_score += 2
    elif q6 == "I've tried, but it didn't stick": quiz_score += 1
    elif q6 == "Yes, regularly": quiz_score -= 1
    
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🎯 Get My Digital Habits Label"):
        st.markdown("<br>", unsafe_allow_html=True)
        
        if quiz_score >= 15:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #7c3aed 0%, #5b21b6 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(124, 58, 237, 0.3);'>
                <h1 style='font-size: 3rem; margin: 0;'>🧟</h1>
                <h2 style='margin: 1rem 0;'>Tech-Zombie</h2>
                <p style='font-size: 1.1rem; opacity: 0.95;'>You might be spending a significant amount of time online. Consider a digital detox or setting boundaries to improve your well-being.</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("💡 Tips to Break Free", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("""
                    - 🔌 **Digital Detox**: Try a weekend without non-essential devices
                    - ⏰ **Set Strict Limits**: Use app blockers and timers
                    - 🚶 **Replace Habits**: Swap scrolling with walking or reading
                    """)
                with col2:
                    st.markdown("""
                    - 📵 **Phone-Free Zones**: Bedroom, dining table, bathroom
                    - 🧘 **Mindfulness Practice**: Meditation and breathing exercises
                    - 👥 **Seek Support**: Talk to friends or a professional
                    """)
        elif quiz_score >= 8:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(59, 130, 246, 0.3);'>
                <h1 style='font-size: 3rem; margin: 0;'>⚖️</h1>
                <h2 style='margin: 1rem 0;'>Balanced User (Needs Check-up)</h2>
                <p style='font-size: 1.1rem; opacity: 0.95;'>You have a moderate digital presence. You're doing well, but a periodic check-up on your habits could help maintain balance.</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("💡 Tips to Improve Balance", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("""
                    - 📊 **Track Your Time**: Use screen time monitoring apps
                    - 🎯 **Set Intentions**: Be purposeful with device usage
                    - 🌅 **Morning Routine**: Start your day device-free
                    """)
                with col2:
                    st.markdown("""
                    - 🔕 **Manage Notifications**: Turn off non-essential alerts
                    - 📚 **Offline Hobbies**: Develop interests beyond screens
                    - 😴 **Better Sleep**: No devices 1 hour before bed
                    """)
        elif quiz_score >= 3:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(16, 185, 129, 0.3);'>
                <h1 style='font-size: 3rem; margin: 0;'>🧘</h1>
                <h2 style='margin: 1rem 0;'>Digital Minimalist (Almost!)</h2>
                <p style='font-size: 1.1rem; opacity: 0.95;'>You're doing great at managing your digital life! You use technology purposefully. Keep up the good work!</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("💡 Tips to Stay on Track", expanded=True):
                st.markdown("""
                - ✅ **Maintain Boundaries**: Keep your current healthy habits
                - 🌟 **Be a Role Model**: Share your strategies with others
                - 🔄 **Regular Reviews**: Periodically assess your digital habits
                - 🎓 **Stay Informed**: Keep learning about digital well-being
                - 🤝 **Help Others**: Support friends and family in their digital journey
                """)
        else:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #059669 0%, #047857 100%); padding: 2rem; border-radius: 20px; color: white; text-align: center; box-shadow: 0 10px 30px rgba(5, 150, 105, 0.3);'>
                <h1 style='font-size: 3rem; margin: 0;'>🌱</h1>
                <h2 style='margin: 1rem 0;'>Digital Master</h2>
                <p style='font-size: 1.1rem; opacity: 0.95;'>Wow! You have excellent control over your digital habits. You're a true digital minimalist, using technology as a tool, not a master.</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("💡 Keep Being Awesome", expanded=True):
                st.markdown("""
                - 🏆 **You're Crushing It**: Your digital habits are exemplary!
                - 📢 **Share Your Wisdom**: Help others achieve digital balance
                - 🌍 **Lead by Example**: Inspire your community
                - 📖 **Document Your Journey**: Write about your strategies
                - 🎯 **Stay Vigilant**: Continue monitoring and adjusting as needed
                """)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("🎮 **Note**: This quiz is for fun and awareness. For personalized advice, consult a professional.")

# Focus Session Page
if page == "🎯 Focus Session":
    st.markdown("""
    <div class='main-header'>
        <h1>🎯 Focus Session</h1>
        <p>Boost Your Productivity with Focused Work Sessions</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem; text-align: center;'>
        <p style='font-size: 1.1rem; color: #92400e; margin: 0;'>
            <strong>🎓 For Students & 💼 Professionals:</strong> Use the Pomodoro Technique or custom focus sessions to maximize productivity and maintain mental clarity.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # User type selection
    col_type1, col_type2 = st.columns(2)
    with col_type1:
        user_type = st.selectbox(
            "👤 I am a:",
            ["🎓 Student", "💼 Professional", "🏠 Other"],
            help="Select your role to get personalized focus session recommendations"
        )
    
    with col_type2:
        session_type = st.selectbox(
            "📚 Session Type:",
            ["Pomodoro (25 min)", "Deep Work (50 min)", "Short Focus (15 min)", "Custom Duration"],
            help="Choose a focus session duration"
        )
    
    # Set duration based on session type
    if session_type == "Pomodoro (25 min)":
        default_duration = 25
        break_duration = 5
    elif session_type == "Deep Work (50 min)":
        default_duration = 50
        break_duration = 10
    elif session_type == "Short Focus (15 min)":
        default_duration = 15
        break_duration = 3
    else:  # Custom
        default_duration = 30
        break_duration = 5
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Main focus session area
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.markdown("""
        <div style='background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); border-left: 5px solid #667eea;'>
            <h3 style='color: #667eea; margin-top: 0;'>⏱️ Focus Timer</h3>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Duration slider (only enabled when focus session is not running)
        if session_type == "Custom Duration":
            focus_minutes = st.slider("Focus Duration (minutes)", 5, 120, default_duration, 
                                     disabled=st.session_state.focus_running)
        else:
            focus_minutes = default_duration
            st.markdown(f"<p style='text-align: center; font-size: 1.2rem; color: #667eea;'><strong>Duration: {focus_minutes} minutes</strong></p>", unsafe_allow_html=True)
        
        # Calculate remaining time
        if st.session_state.focus_running and not st.session_state.focus_paused:
            current_time = time.time()
            elapsed = (current_time - st.session_state.focus_start_time) + st.session_state.focus_elapsed
            remaining = max(0, st.session_state.focus_duration - elapsed)
        elif st.session_state.focus_paused:
            remaining = max(0, st.session_state.focus_duration - st.session_state.focus_elapsed)
        else:
            remaining = focus_minutes * 60
        
        # Display timer
        minutes_remaining = int(remaining // 60)
        seconds_remaining = int(remaining % 60)
        
        # Timer display with dynamic color
        if st.session_state.focus_running:
            timer_color = "#10b981" if not st.session_state.focus_paused else "#f59e0b"
            timer_status = "🟢 FOCUS MODE" if not st.session_state.focus_paused else "⏸️ PAUSED"
        else:
            timer_color = "#667eea"
            timer_status = "⏱️ READY"
        
        st.markdown(f"""
        <div style='background: {timer_color}; padding: 3rem 2rem; border-radius: 20px; color: white; text-align: center; margin: 1rem 0; box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);'>
            <p style='font-size: 1.2rem; margin: 0 0 1rem 0; font-weight: 600;'>{timer_status}</p>
            <h1 style='font-size: 5rem; margin: 0; font-family: monospace; font-weight: 700;'>{minutes_remaining:02d}:{seconds_remaining:02d}</h1>
        </div>
        """, unsafe_allow_html=True)
        
        # Control buttons
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        
        with col_btn1:
            if not st.session_state.focus_running:
                if st.button("▶️ Start Focus", use_container_width=True, type="primary"):
                    st.session_state.focus_running = True
                    st.session_state.focus_paused = False
                    st.session_state.focus_start_time = time.time()
                    st.session_state.focus_duration = focus_minutes * 60
                    st.session_state.focus_elapsed = 0
                    st.success(f"✅ Focus session started for {focus_minutes} minutes!")
                    st.balloons()
                    st.rerun()
            else:
                if st.button("▶️ Start Focus", use_container_width=True, disabled=True):
                    pass
        
        with col_btn2:
            if st.session_state.focus_running:
                if not st.session_state.focus_paused:
                    if st.button("⏸️ Pause", use_container_width=True):
                        st.session_state.focus_paused = True
                        current_time = time.time()
                        st.session_state.focus_elapsed += (current_time - st.session_state.focus_start_time)
                        st.warning("⏸️ Focus session paused")
                        st.rerun()
                else:
                    if st.button("▶️ Resume", use_container_width=True):
                        st.session_state.focus_paused = False
                        st.session_state.focus_start_time = time.time()
                        st.info("▶️ Focus session resumed")
                        st.rerun()
            else:
                if st.button("⏸️ Pause", use_container_width=True, disabled=True):
                    pass
        
        with col_btn3:
            if st.session_state.focus_running or st.session_state.focus_paused:
                if st.button("⏹️ Stop", use_container_width=True):
                    st.session_state.focus_running = False
                    st.session_state.focus_paused = False
                    st.session_state.focus_elapsed = 0
                    st.session_state.focus_start_time = None
                    st.error("⏹️ Focus session stopped")
                    st.rerun()
            else:
                if st.button("⏹️ Stop", use_container_width=True, disabled=True):
                    pass
        
        # Check if focus session completed
        if st.session_state.focus_running and not st.session_state.focus_paused and remaining <= 0:
            st.session_state.focus_running = False
            st.session_state.focus_paused = False
            st.session_state.focus_elapsed = 0
            st.session_state.focus_sessions_completed += 1
            st.success(f"🎉 Focus session completed! Great work! Total sessions today: {st.session_state.focus_sessions_completed}")
            st.balloons()
            
            # Show break reminder
            if st.session_state.focus_break_reminder:
                st.info(f"💡 **Break Time!** Take a {break_duration}-minute break to recharge. Stretch, hydrate, or take a short walk!")
            st.rerun()
        
        # Auto-refresh when focus session is running
        if st.session_state.focus_running and not st.session_state.focus_paused:
            time.sleep(1)
            st.rerun()
        
        # Focus guidance message
        if st.session_state.focus_running:
            st.markdown(f"""
            <div style='background: #d1fae5; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #10b981; margin-top: 1rem;'>
                <p style='color: #065f46; margin: 0; font-weight: 600;'>🎯 Stay focused! Minimize distractions and give your full attention to the task at hand.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col_right:
        # Session stats
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 15px; color: white; text-align: center; box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);'>
            <h4 style='margin-top: 0; color: white;'>📊 Today's Stats</h4>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div style='background: white; padding: 1.5rem; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); margin-top: 1rem; text-align: center;'>
            <h2 style='color: #667eea; font-size: 3rem; margin: 0;'>{st.session_state.focus_sessions_completed}</h2>
            <p style='color: #666; margin: 0.5rem 0 0 0;'>Sessions Completed</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Break reminder toggle
        st.markdown("### ⚙️ Settings")
        st.session_state.focus_break_reminder = st.checkbox(
            "🔔 Break Reminders",
            value=st.session_state.focus_break_reminder,
            help="Get reminded to take breaks after each session"
        )
        
        # Add custom reminders
        st.markdown("### 📝 Quick Reminders")
        reminder_text = st.text_input("Add a reminder:", placeholder="e.g., Drink water")
        if st.button("➕ Add Reminder", use_container_width=True):
            if reminder_text:
                st.session_state.focus_reminders.append(reminder_text)
                st.success("✅ Reminder added!")
                st.rerun()
        
        # Display reminders
        if st.session_state.focus_reminders:
            st.markdown("**Your Reminders:**")
            for idx, reminder in enumerate(st.session_state.focus_reminders):
                col_rem1, col_rem2 = st.columns([4, 1])
                with col_rem1:
                    st.markdown(f"• {reminder}")
                with col_rem2:
                    if st.button("🗑️", key=f"del_{idx}"):
                        st.session_state.focus_reminders.pop(idx)
                        st.rerun()
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Tips section
    st.markdown("<h3 style='color: #667eea;'>💡 Productivity Tips</h3>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["🎓 For Students", "💼 For Professionals", "🌟 General Tips"])
    
    with tab1:
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("""
            - 📚 **Study in Blocks**: Use 25-50 minute focused sessions
            - 🎯 **One Subject at a Time**: Avoid multitasking
            - 📝 **Active Learning**: Take notes, summarize concepts
            - 🔕 **Phone Away**: Keep devices out of reach
            """)
        with col_s2:
            st.markdown("""
            - ⏰ **Peak Hours**: Study during your most alert times
            - 🎵 **Background Music**: Try lo-fi or classical music
            - 💧 **Stay Hydrated**: Keep water nearby
            - 🏃 **Move Between Sessions**: Stretch or walk during breaks
            """)
    
    with tab2:
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("""
            - 🎯 **Deep Work Blocks**: Schedule 50-90 minute focus sessions
            - 📧 **Batch Communications**: Check emails at set times
            - 🚫 **Meeting-Free Blocks**: Protect your focus time
            - 📊 **Track Progress**: Monitor your productivity patterns
            """)
        with col_p2:
            st.markdown("""
            - ☕ **Strategic Breaks**: Use breaks for coffee, not social media
            - 🎧 **Noise Cancellation**: Use headphones to signal focus mode
            - 📱 **App Blockers**: Use tools to block distracting websites
            - 🗓️ **Time Blocking**: Plan your day in advance
            """)
    
    with tab3:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.markdown("""
            - 🌅 **Morning Routine**: Start with your most important task
            - 🎯 **Clear Goals**: Define what you want to accomplish
            - 🧘 **Mindfulness**: Begin sessions with deep breathing
            - 📵 **Digital Detox**: Take regular breaks from screens
            """)
        with col_g2:
            st.markdown("""
            - 😴 **Quality Sleep**: Prioritize 7-9 hours of sleep
            - 🥗 **Healthy Snacks**: Fuel your brain properly
            - 🏋️ **Regular Exercise**: Boost cognitive function
            - 🎉 **Celebrate Wins**: Acknowledge your progress
            """)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("🌟 **Pro Tip**: The Pomodoro Technique (25 min focus + 5 min break) is scientifically proven to enhance concentration and prevent burnout!")

# Breathing Exercise Page
if page == "🧘 Breathing Exercise":
    st.markdown("""
    <div class='main-header'>
        <h1>🧘 Breathing Exercise</h1>
        <p>Relax, Breathe, and Reduce Your Stress</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%); padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem; text-align: center;'>
        <p style='font-size: 1.1rem; color: #0c4a6e; margin: 0;'>
            Take a moment to pause, breathe deeply, and let go of stress. These guided breathing exercises will help you relax and refocus.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Exercise Selection
    st.markdown("<h3 style='color: #667eea;'>🎯 Choose Your Breathing Exercise</h3>", unsafe_allow_html=True)
    
    exercise_type = st.selectbox(
        "Select an exercise:",
        ["Box Breathing (4-4-4-4)", "4-7-8 Breathing", "Deep Belly Breathing", "Alternate Nostril Breathing"],
        help="Different breathing techniques for different needs"
    )
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if exercise_type == "Box Breathing (4-4-4-4)":
            st.markdown("""
            <div style='background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); border-left: 5px solid #667eea;'>
                <h4 style='color: #667eea; margin-top: 0;'>📦 Box Breathing (4-4-4-4)</h4>
                <p style='color: #666;'><strong>Best for:</strong> Stress relief, focus, and calming anxiety</p>
                <p style='color: #666;'><strong>How to do it:</strong></p>
                <ol style='color: #666;'>
                    <li><strong>Inhale</strong> through your nose for 4 seconds</li>
                    <li><strong>Hold</strong> your breath for 4 seconds</li>
                    <li><strong>Exhale</strong> through your mouth for 4 seconds</li>
                    <li><strong>Hold</strong> your breath for 4 seconds</li>
                    <li>Repeat for 5-10 cycles</li>
                </ol>
                <p style='color: #059669; font-weight: 600; margin-bottom: 0;'>💡 Tip: Used by Navy SEALs to stay calm under pressure!</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif exercise_type == "4-7-8 Breathing":
            st.markdown("""
            <div style='background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); border-left: 5px solid #8b5cf6;'>
                <h4 style='color: #8b5cf6; margin-top: 0;'>😴 4-7-8 Breathing</h4>
                <p style='color: #666;'><strong>Best for:</strong> Falling asleep, reducing anxiety, managing cravings</p>
                <p style='color: #666;'><strong>How to do it:</strong></p>
                <ol style='color: #666;'>
                    <li><strong>Inhale</strong> quietly through your nose for 4 seconds</li>
                    <li><strong>Hold</strong> your breath for 7 seconds</li>
                    <li><strong>Exhale</strong> completely through your mouth for 8 seconds (making a whoosh sound)</li>
                    <li>Repeat for 4 cycles</li>
                </ol>
                <p style='color: #059669; font-weight: 600; margin-bottom: 0;'>💡 Tip: Dr. Andrew Weil calls this a "natural tranquilizer for the nervous system"</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif exercise_type == "Deep Belly Breathing":
            st.markdown("""
            <div style='background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); border-left: 5px solid #10b981;'>
                <h4 style='color: #10b981; margin-top: 0;'>🫁 Deep Belly Breathing</h4>
                <p style='color: #666;'><strong>Best for:</strong> Relaxation, lowering blood pressure, reducing stress</p>
                <p style='color: #666;'><strong>How to do it:</strong></p>
                <ol style='color: #666;'>
                    <li>Sit or lie down comfortably</li>
                    <li>Place one hand on your chest and one on your belly</li>
                    <li><strong>Inhale</strong> deeply through your nose, letting your belly rise (not your chest)</li>
                    <li><strong>Exhale</strong> slowly through your mouth, feeling your belly fall</li>
                    <li>Continue for 5-10 minutes</li>
                </ol>
                <p style='color: #059669; font-weight: 600; margin-bottom: 0;'>💡 Tip: This activates your parasympathetic nervous system for deep relaxation</p>
            </div>
            """, unsafe_allow_html=True)
            
        else:  # Alternate Nostril Breathing
            st.markdown("""
            <div style='background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); border-left: 5px solid #f59e0b;'>
                <h4 style='color: #f59e0b; margin-top: 0;'>🌬️ Alternate Nostril Breathing</h4>
                <p style='color: #666;'><strong>Best for:</strong> Balance, mental clarity, calming the mind</p>
                <p style='color: #666;'><strong>How to do it:</strong></p>
                <ol style='color: #666;'>
                    <li>Sit comfortably with your spine straight</li>
                    <li>Use your right thumb to close your right nostril</li>
                    <li><strong>Inhale</strong> slowly through your left nostril</li>
                    <li>Close your left nostril with your ring finger, release your right nostril</li>
                    <li><strong>Exhale</strong> through your right nostril</li>
                    <li><strong>Inhale</strong> through your right nostril</li>
                    <li>Close right nostril, release left nostril, <strong>exhale</strong> through left</li>
                    <li>Repeat for 5-10 cycles</li>
                </ol>
                <p style='color: #059669; font-weight: 600; margin-bottom: 0;'>💡 Tip: Ancient yogic practice called "Nadi Shodhana" for balancing energy</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 15px; color: white; text-align: center; box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);'>
            <h4 style='margin-top: 0; color: white;'>⏱️ Timer</h4>
            <p style='font-size: 0.9rem; margin-bottom: 1rem;'>Set a timer for your practice</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Duration slider (only enabled when timer is not running)
        duration = st.slider("Duration (minutes)", 1, 15, 5, disabled=st.session_state.timer_running)
        
        # Calculate remaining time
        if st.session_state.timer_running and not st.session_state.timer_paused:
            current_time = time.time()
            elapsed = (current_time - st.session_state.timer_start_time) + st.session_state.timer_elapsed
            remaining = max(0, st.session_state.timer_duration - elapsed)
        elif st.session_state.timer_paused:
            remaining = max(0, st.session_state.timer_duration - st.session_state.timer_elapsed)
        else:
            remaining = duration * 60
        
        # Display timer
        minutes_remaining = int(remaining // 60)
        seconds_remaining = int(remaining % 60)
        
        # Timer display with dynamic color
        if st.session_state.timer_running:
            timer_color = "#10b981" if not st.session_state.timer_paused else "#f59e0b"
        else:
            timer_color = "#667eea"
        
        st.markdown(f"""
        <div style='background: {timer_color}; padding: 2rem; border-radius: 15px; color: white; text-align: center; margin: 1rem 0;'>
            <h1 style='font-size: 3rem; margin: 0; font-family: monospace;'>{minutes_remaining:02d}:{seconds_remaining:02d}</h1>
        </div>
        """, unsafe_allow_html=True)
        
        # Control buttons
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        
        with col_btn1:
            if not st.session_state.timer_running:
                if st.button("▶️ Start", use_container_width=True, type="primary"):
                    st.session_state.timer_running = True
                    st.session_state.timer_paused = False
                    st.session_state.timer_start_time = time.time()
                    st.session_state.timer_duration = duration * 60
                    st.session_state.timer_elapsed = 0
                    st.success(f"✅ Timer started for {duration} minutes!")
                    st.balloons()
                    st.rerun()
            else:
                if st.button("▶️ Start", use_container_width=True, disabled=True):
                    pass
        
        with col_btn2:
            if st.session_state.timer_running:
                if not st.session_state.timer_paused:
                    if st.button("⏸️ Pause", use_container_width=True):
                        st.session_state.timer_paused = True
                        current_time = time.time()
                        st.session_state.timer_elapsed += (current_time - st.session_state.timer_start_time)
                        st.warning("⏸️ Timer paused")
                        st.rerun()
                else:
                    if st.button("▶️ Resume", use_container_width=True):
                        st.session_state.timer_paused = False
                        st.session_state.timer_start_time = time.time()
                        st.info("▶️ Timer resumed")
                        st.rerun()
            else:
                if st.button("⏸️ Pause", use_container_width=True, disabled=True):
                    pass
        
        with col_btn3:
            if st.session_state.timer_running or st.session_state.timer_paused:
                if st.button("⏹️ Stop", use_container_width=True):
                    st.session_state.timer_running = False
                    st.session_state.timer_paused = False
                    st.session_state.timer_elapsed = 0
                    st.session_state.timer_start_time = None
                    st.error("⏹️ Timer stopped")
                    st.rerun()
            else:
                if st.button("⏹️ Stop", use_container_width=True, disabled=True):
                    pass
        
        # Check if timer completed
        if st.session_state.timer_running and not st.session_state.timer_paused and remaining <= 0:
            st.session_state.timer_running = False
            st.session_state.timer_paused = False
            st.session_state.timer_elapsed = 0
            st.success("🎉 Timer completed! Great job!")
            st.balloons()
            st.rerun()
        
        # Auto-refresh when timer is running
        if st.session_state.timer_running and not st.session_state.timer_paused:
            time.sleep(1)
            st.rerun()
        
        # Breathing guidance message
        if st.session_state.timer_running:
            st.markdown(f"""
            <div style='background: #d1fae5; padding: 1rem; border-radius: 10px; border-left: 4px solid #10b981; margin-top: 1rem;'>
                <p style='color: #065f46; margin: 0; font-weight: 600;'>🎯 Focus on your breath and let go of distractions</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Benefits Section
    st.markdown("<h3 style='color: #667eea;'>✨ Benefits of Breathing Exercises</h3>", unsafe_allow_html=True)
    
    col_b1, col_b2, col_b3 = st.columns(3)
    
    with col_b1:
        st.markdown("""
        <div style='background: #fef3c7; padding: 1.5rem; border-radius: 15px; text-align: center; height: 200px;'>
            <h2 style='font-size: 2.5rem; margin: 0;'>🧠</h2>
            <h4 style='color: #92400e; margin: 0.5rem 0;'>Mental Clarity</h4>
            <p style='color: #78350f; font-size: 0.9rem;'>Improved focus, reduced brain fog, better decision making</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_b2:
        st.markdown("""
        <div style='background: #dbeafe; padding: 1.5rem; border-radius: 15px; text-align: center; height: 200px;'>
            <h2 style='font-size: 2.5rem; margin: 0;'>❤️</h2>
            <h4 style='color: #1e40af; margin: 0.5rem 0;'>Physical Health</h4>
            <p style='color: #1e3a8a; font-size: 0.9rem;'>Lower blood pressure, better sleep, reduced muscle tension</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_b3:
        st.markdown("""
        <div style='background: #e0e7ff; padding: 1.5rem; border-radius: 15px; text-align: center; height: 200px;'>
            <h2 style='font-size: 2.5rem; margin: 0;'>😌</h2>
            <h4 style='color: #4338ca; margin: 0.5rem 0;'>Emotional Balance</h4>
            <p style='color: #3730a3; font-size: 0.9rem;'>Less anxiety, better mood, increased resilience</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Quick Tips
    with st.expander("💡 Tips for Effective Breathing Practice", expanded=False):
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("""
            - 🕐 **Best Time**: Morning or before bed
            - 🪑 **Posture**: Sit comfortably with spine straight
            - 🌍 **Environment**: Quiet, comfortable space
            - 👃 **Breathing**: Through nose when possible
            """)
        with col_t2:
            st.markdown("""
            - 🎯 **Consistency**: Practice daily for best results
            - ⏰ **Duration**: Start with 5 minutes, build up
            - 🧘 **Mindset**: Be patient and non-judgmental
            - 📱 **Distractions**: Put away devices during practice
            """)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("🌟 **Remember**: Regular breathing practice can significantly reduce stress and improve your overall well-being. Make it a daily habit!")
