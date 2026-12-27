import os
import time
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from services.auth.login_wall import render_login_page
from services.state.session_defaults import initial_session_defaults
from services.config.workout_config import EXERCISE_OPTIONS
from services.ui.style_loader import load_css, inject_local_font, inject_webrtc_styles
from services.persistence.exercise_repository import init_db
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from services.vision.exercise_video_processor import VideoProcessorClass
from services.tracking.metrics import sync_metrics_update
from services.persistence.exercise_repository import get_users_exercises
from groq import Groq
from services.coaching.llm import LLMCoach
from services.coaching.tts import TextToSpeech
from services.coaching.voice_pipeline import VoicePipeline, autoplay_audio


def get_rtc_configuration():
    # STUN alone is not enough on Streamlit Cloud, so a TURN relay is added
    # when its credentials are present in the app's secrets.
    ice_servers = [{"urls": ["stun:stun.l.google.com:19302"]}]

    try:
        username = st.secrets["TURN_USERNAME"]
        credential = st.secrets["TURN_CREDENTIAL"]
        host = st.secrets.get("TURN_HOST", "standard.relay.metered.ca")
    except Exception:
        return {"iceServers": ice_servers}

    for url in [
        f"turn:{host}:80",
        f"turn:{host}:80?transport=tcp",
        f"turn:{host}:443",
        f"turns:{host}:443?transport=tcp",
    ]:
        ice_servers.append({"urls": [url], "username": username, "credential": credential})

    return {"iceServers": ice_servers}


def render_sidebar_metrics():
    exercise = st.session_state.get("active_exercise")
    total_reps = st.session_state.get("reps")
    current_set_reps = st.session_state.get("current_set_reps")
    reps_per_set = st.session_state.get("reps_per_set")
    sets_completed = st.session_state.get("sets_completed")
    target_sets = st.session_state.get("target_sets")

    st.divider()
    st.subheader("Progress")

    st.metric("Total Reps", f"{total_reps}")
    st.metric("Current Set Reps", f"{current_set_reps} / {reps_per_set}")
    st.metric("Sets Completed", f"{sets_completed} / {target_sets}")

    st.divider()

    if exercise == "Squats":
        st.subheader("Squat Metrics")
        st.metric("Knee Angle", f"{st.session_state.knee_angle}")
        st.metric("Back Angle", f"{st.session_state.back_angle}")
        st.metric("Depth Status", st.session_state.depth_status)

    elif exercise == "Push-ups":
        st.subheader("Push-ups  Metrics")
        st.metric("Elbow Angle", f"{st.session_state.elbow_angle}")
        st.metric("Body Alignment", st.session_state.body_alignment)
        st.metric("Hip Position", st.session_state.hip_status)

    elif exercise == "Shoulder Press":
        st.subheader("Shoulder Press Metrics")
        st.metric("Elbow Angle", f"{st.session_state.elbow_angle}")
        st.metric("Arm Extension", st.session_state.extension_status)
        st.metric("Back Arch", st.session_state.back_arch_status)

    elif exercise == "Biceps Curls (Dumbbell)":
        st.subheader("Curls Metrics")
        st.metric("Elbow Angle", f"{st.session_state.elbow_angle}")
        st.metric("Sholder Stability", st.session_state.shoulder_status)
        st.metric("Swing Detection", st.session_state.swing_status)

    elif exercise == "Lunges":
        st.subheader("Lunges Metrics")
        st.metric("Front Knee Angle", f"{st.session_state.front_knee_angle}")
        st.metric("Torso Angle", st.session_state.torso_angle)
        st.metric("Balance Status", st.session_state.balance_status)


def main():
    st.set_page_config(
        page_icon="🏋️",
        page_title="AI Real-Time GYM Coach",
        initial_sidebar_state="expanded",
        layout="centered"
    )

    BASE_DIR = Path(__file__).resolve().parent
    load_dotenv(BASE_DIR / ".env")
    load_css(str(BASE_DIR / "static" / "style.css"))
    inject_local_font(str(BASE_DIR / "static" / "AdobeClean.otf"), "AdobeClean")

    init_db()

    if not render_login_page():
        return

    initial_session_defaults()

    if "voice_pipeline" not in st.session_state:
        try:
            api_key = os.environ.get("GROQ_API_KEY", "")

            if not api_key:
                try:
                    api_key = st.secrets.get("GROQ_API_KEY", "")
                except Exception:
                    api_key = ""

            if api_key:
                groq_client = Groq(api_key=api_key)
                llm_coach = LLMCoach(groq_client)
                tts = TextToSpeech()
                st.session_state.voice_pipeline = VoicePipeline(llm_coach, tts)
            else:
                st.session_state.voice_pipeline = None
        except Exception as e:
            st.session_state.voice_pipeline = None

    workout_started = st.session_state.get("workout_started", False)

    with st.sidebar:
        st.title("🏋️AI GYM COACH")

        if st.session_state.username:
            st.caption(f"🤖 Login as {st.session_state.username}")

        st.divider()

        st.subheader("Workout Plan")

        if not workout_started:
            st.selectbox("Exercise", options=EXERCISE_OPTIONS, key="plan_exercise")

            st.number_input("Sets", min_value=0, max_value=50, key="plan_sets", step=1)
            st.number_input("Reps per set", min_value=0, max_value=50, key="plan_reps", step=1)

            st.markdown("")

            start_session_button = st.button("Start Workout", width="stretch", key="start_session_button")

            if start_session_button:
                st.session_state["active_exercise"] = st.session_state.get("plan_exercise")
                st.session_state["active_sets"] = st.session_state.get("plan_sets")
                st.session_state["active_reps"] = st.session_state.get("plan_reps")
                st.session_state["target_sets"] = st.session_state.get("plan_sets")
                st.session_state["reps_per_set"] = st.session_state.get("plan_reps")
                st.session_state["set_cycle_started_at"] = time.time()
                st.session_state["last_saved_sets_completed"] = 0
                st.session_state["last_notified_workout_complete"] = False
                st.session_state["reps"] = 0
                st.session_state["sets_completed"] = 0
                st.session_state["current_set_reps"] = 0
                st.session_state["workout_started"] = True

                if st.session_state.voice_pipeline:
                    result = st.session_state.voice_pipeline.process_event(
                        event="workout_started",
                        exercise=st.session_state.get("active_exercise"),
                        metrics={}
                    )
                    
                    if result:
                        st.session_state.audio_to_play, st.session_state.coach_feedback = result
                st.rerun()

        else:
            exercise = st.session_state.get("active_exercise")
            sets = st.session_state.get("active_sets")
            reps = st.session_state.get("active_reps")

            st.info(f"**{exercise}** -- {sets} Sets / {reps} Reps")

            end_session_button = st.button("End Workout", key="end_session_button", width="stretch")

            if end_session_button:
                st.session_state.workout_started = False
                
                if st.session_state.voice_pipeline:
                    result = st.session_state.voice_pipeline.process_event(
                        event="workout_completed",
                        exercise=exercise,
                        metrics={}
                    )
                    if result:
                        st.session_state.audio_to_play, st.session_state.coach_feedback = result

                st.rerun()

        # Empty slot: filled later, after the metrics have been synced
        metrics_box = st.empty()

    st.title("AI Real-Time GYM Coach")
    st.markdown("#### Real time poste detection with proactive AI voice coaching")



    if st.session_state.get("audio_to_play"):
        autoplay_audio(st.session_state.audio_to_play)

    if st.session_state.get("coach_feedback"):
        st.markdown("")
        st.success(f"🤖 **Coach:** {st.session_state.coach_feedback}")


    playing = False

    if not workout_started:
        st.markdown(
            """
            <div style="
                border: 10px dashed #444;
                border-radius: 0px;
                padding: 48px 32px;
                text-align: center;
                color: #888;
                margin-top: 32px;
                margin-bottom: 32px;
            ">
                <h2 style="color:#ccc; margin-bottom:8px;">👈 Set your workout plan</h2>
                <p style="font-size:1.05rem;">
                    Choose your exercise, sets and reps in the sidebar,<br>
                    then click <strong>Start Workout</strong> to activate the camera and AI coach.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        context = webrtc_streamer(
            key="exercise-analysis",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=VideoProcessorClass,
            rtc_configuration=get_rtc_configuration(),
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True
        )

        
        sync_metrics_update(context)

        # Fill the sidebar slot with the freshly synced values
        with metrics_box.container():
            render_sidebar_metrics()

        playing = context.state.playing
        inject_webrtc_styles()

    # The rerun must be the LAST thing, because st.rerun() stops the script.
    if playing:
        time.sleep(0.25)
        st.rerun()

    st.divider()


    st.markdown("#### Workout History")

    user_id = st.session_state.get("user_id" , 0)


    if isinstance(user_id, int):
        history_rows = get_users_exercises(user_id)

        arr = [
            {
                "Exercise": row['exercise_name'],
                "Reps": row['reps'],
                "Sets": row['sets'],
                "Time (sec)": row['time'],
                "Date": row['created_at']
            }
            for row in history_rows
        ]

        df = pd.DataFrame(arr)

        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce").dt.date
            agg_df = df.groupby(["Exercise", "Date"]).agg({
                "Reps": 'sum',
                "Sets": "sum",
                "Time (sec)": "sum"
            }).reset_index()
            agg_df.index += 1
            st.table(agg_df, border="horizontal")
        else:
            st.info("No workout history found.")

if __name__ == "__main__":
    main()
