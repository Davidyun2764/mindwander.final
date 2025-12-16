import streamlit as st
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime, date

APP_TITLE = "MindSwitch - 멍때림 유도 프로그램"
LOG_PATH = "mindwand_log.csv"

STIMULI = {
    "S1_VisualPulse": "🟦 시각 유도(느린 파동)",
    "S2_AudioNoise": "🌊 청각 유도(화이트노이즈)",
    "S3_BreathGuide": "🫁 호흡 유도(4-4-6)",
    "S4_ThoughtPrompt": "📝 문장 유도(10초마다 변경)"
}

PROMPTS = [
    "지금 떠오르는 생각을 판단하지 말고 그냥 흘려보내세요.",
    "떠오르는 장면 하나를 떠올렸다가, 스쳐가게 두세요.",
    "‘해야 한다’는 생각이 오면 ‘아, 생각이 왔네’ 하고 지나가세요.",
    "지금 눈앞의 색/빛만 가만히 관찰해보세요.",
    "소리 하나를 골라 그 소리만 따라가다 놓아주세요.",
    "지금은 ‘아무 것도 해결하지 않아도 되는 시간’이라고 스스로 허락하세요."
]

DEFAULT_REST_MIN = 3
REST_CHOICES = [1, 2, 3, 4, 5]
EPSILON = 0.20

W_RT = 0.4
W_ERR = 0.4
W_IDEA = 0.2


# ---------------------------
# Persistence / Metrics
# ---------------------------
def safe_div(a, b):
    if b is None or b == 0:
        return 0.0
    return a / b

def compute_mwi(pre_rt, post_rt, pre_err, post_err, pre_idea, post_idea, rest_min):
    d_rt = 0.0
    if pre_rt is not None and post_rt is not None and pre_rt > 0:
        d_rt = (pre_rt - post_rt) / pre_rt

    d_err = 0.0
    if pre_err is not None and post_err is not None:
        d_err = (pre_err - post_err) / max(1, pre_err)

    d_idea = 0.0
    if pre_idea is not None and post_idea is not None:
        d_idea = (post_idea - pre_idea) / max(1, pre_idea)

    core = (W_RT * d_rt) + (W_ERR * d_err) + (W_IDEA * d_idea)
    mwi = safe_div(core, max(1, rest_min))
    return float(mwi), float(d_rt), float(d_err), float(d_idea)

def load_log():
    if os.path.exists(LOG_PATH):
        try:
            return pd.read_csv(LOG_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def append_log(row: dict):
    df = load_log()
    df2 = pd.DataFrame([row])
    out = pd.concat([df, df2], ignore_index=True)
    out.to_csv(LOG_PATH, index=False)

def today_df(df: pd.DataFrame):
    if df.empty or "ts" not in df.columns:
        return pd.DataFrame()
    tmp = df.copy()
    tmp["ts_dt"] = pd.to_datetime(tmp["ts"], errors="coerce")
    tmp = tmp[tmp["ts_dt"].dt.date == date.today()]
    return tmp


# ---------------------------
# Timers
# ---------------------------
def start_timer_seconds(seconds: int):
    st.session_state.timer_start = time.time()
    st.session_state.timer_total = int(seconds)
    st.session_state.running = True

def start_timer_minutes(minutes: int):
    start_timer_seconds(int(minutes * 60))

def remaining_seconds():
    if not st.session_state.running or st.session_state.timer_start is None:
        return 0
    elapsed = int(time.time() - st.session_state.timer_start)
    return max(0, st.session_state.timer_total - elapsed)

def stop_timer():
    st.session_state.running = False


# ---------------------------
# Bandit recommend (display + optional learning)
# ---------------------------
def bandit_recommend():
    q = st.session_state.bandit_q
    keys = list(STIMULI.keys())
    if np.random.rand() < EPSILON:
        return str(np.random.choice(keys)), "explore(랜덤 추천)"
    best = max(keys, key=lambda x: q.get(x, 0.0))
    return best, "exploit(학습된 최선 추천)"

def bandit_update(stim_key: str, reward: float):
    n = st.session_state.bandit_n
    q = st.session_state.bandit_q
    n[stim_key] = n.get(stim_key, 0) + 1
    cnt = n[stim_key]
    old = q.get(stim_key, 0.0)
    q[stim_key] = old + (reward - old) / cnt


# ---------------------------
# Stimuli
# ---------------------------
@st.cache_data(show_spinner=False)
def make_white_noise_wav(seconds: int, sr: int = 16000, amp: float = 0.12):
    import struct
    n = int(sr * seconds)
    noise = (np.random.randn(n) * amp).clip(-1, 1)
    pcm = (noise * 32767).astype(np.int16).tobytes()

    num_channels = 1
    bits_per_sample = 16
    byte_rate = sr * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    subchunk2_size = len(pcm)
    chunk_size = 36 + subchunk2_size

    header = b"RIFF" + struct.pack("<I", chunk_size) + b"WAVE"
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, num_channels, sr, byte_rate, block_align, bits_per_sample)
    data = b"data" + struct.pack("<I", subchunk2_size)
    return header + fmt + data + pcm

def stimulus_visual_pulse():
    st.markdown("### 🟦 시각 유도: 느린 파동")
    st.caption("단순한 움직임만 바라보며 생각을 붙잡지 말고 흘려보내세요.")
    html = """
    <div style="display:flex; justify-content:center; align-items:center; height:240px;">
      <div style="
        width:60px; height:60px;
        border-radius:999px;
        background:#4b86ff;
        animation:pulse 4s ease-in-out infinite;
      "></div>
    </div>
    <style>
      @keyframes pulse {
        0%   { transform: scale(1.0); opacity: 0.55; }
        50%  { transform: scale(3.2); opacity: 0.20; }
        100% { transform: scale(1.0); opacity: 0.55; }
      }
    </style>
    """
    st.components.v1.html(html, height=280)

def stimulus_audio_noise(rest_min: int):
    st.markdown("### 🌊 청각 유도: 화이트노이즈")
    st.caption("멍때림 시간 동안 계속 재생됩니다. (볼륨은 낮게 추천)")
    wav = make_white_noise_wav(seconds=rest_min * 60)
    st.audio(wav, format="audio/wav")

def stimulus_breath_guided_446():
    if st.session_state.breath_anchor is None:
        st.session_state.breath_anchor = time.time()

    t = int(time.time() - st.session_state.breath_anchor)
    phases = [("들이쉬세요", 4), ("멈추세요", 4), ("내쉬세요", 6)]
    cycle = sum(d for _, d in phases)  # 14

    x = t % cycle
    acc = 0
    cur_name, cur_rem = phases[0][0], phases[0][1]
    for name, dur in phases:
        if x < acc + dur:
            cur_name = name
            cur_rem = (acc + dur) - x
            break
        acc += dur

    st.markdown("### 🫁 호흡 유도: 4-4-6 (자동 가이드)")
    st.success(f"## {cur_name}")
    st.markdown(f"### ⏳ {cur_rem}초")
    st.caption("패턴: 4초 들이쉬기 → 4초 멈춤 → 6초 내쉬기 (반복)")

def stimulus_prompt_auto_10s():
    st.markdown("### 📝 문장 유도: 10초마다 자동 변경")

    if st.session_state.prompt_anchor is None:
        st.session_state.prompt_anchor = time.time()
        st.session_state.fixed_prompt = str(np.random.choice(PROMPTS))

    elapsed = int(time.time() - st.session_state.prompt_anchor)

    if elapsed >= 10:
        st.session_state.prompt_anchor = time.time()
        st.session_state.fixed_prompt = str(np.random.choice(PROMPTS))
        elapsed = 0

    remain = 10 - elapsed
    st.markdown(f"## “{st.session_state.fixed_prompt}”")
    st.caption(f"⏳ 다음 문장까지 {remain}초")
    st.info("천천히 한 번 읽고, 떠오르는 생각은 잡지 말고 흘려보내세요.")

def render_stimulus(stim_key: str, rest_min: int):
    if stim_key == "S1_VisualPulse":
        stimulus_visual_pulse()
    elif stim_key == "S2_AudioNoise":
        stimulus_audio_noise(rest_min)
    elif stim_key == "S3_BreathGuide":
        stimulus_breath_guided_446()
    elif stim_key == "S4_ThoughtPrompt":
        stimulus_prompt_auto_10s()


# ---------------------------
# "Pages" (Router)
# ---------------------------
def init_state():
    if "page" not in st.session_state:
        st.session_state.page = "setup"  # setup, work, choose, mind, post, results

    if "running" not in st.session_state:
        st.session_state.running = False
    if "timer_start" not in st.session_state:
        st.session_state.timer_start = None
    if "timer_total" not in st.session_state:
        st.session_state.timer_total = 0

    if "work_min" not in st.session_state:
        st.session_state.work_min = 25
    if "rest_min" not in st.session_state:
        st.session_state.rest_min = DEFAULT_REST_MIN

    if "work_remaining_sec" not in st.session_state:
        st.session_state.work_remaining_sec = None

    if "chosen_stim" not in st.session_state:
        st.session_state.chosen_stim = "S1_VisualPulse"
    if "recommended_stim" not in st.session_state:
        st.session_state.recommended_stim = None
    if "recommend_reason" not in st.session_state:
        st.session_state.recommend_reason = None

    if "pre_metrics" not in st.session_state:
        st.session_state.pre_metrics = {"rt": None, "err": None, "idea": None}
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    if "bandit_q" not in st.session_state:
        st.session_state.bandit_q = {k: 0.0 for k in STIMULI.keys()}
    if "bandit_n" not in st.session_state:
        st.session_state.bandit_n = {k: 0 for k in STIMULI.keys()}

    # anchors
    if "prompt_anchor" not in st.session_state:
        st.session_state.prompt_anchor = None
    if "fixed_prompt" not in st.session_state:
        st.session_state.fixed_prompt = None
    if "breath_anchor" not in st.session_state:
        st.session_state.breath_anchor = None

def go(page: str):
    st.session_state.page = page
    st.rerun()

def reset_mind_anchors():
    st.session_state.prompt_anchor = None
    st.session_state.fixed_prompt = None
    st.session_state.breath_anchor = None


# ---------------------------
# Page Renderers
# ---------------------------
def render_setup_page():
    st.subheader("⚙️ 시작 설정 (Setup)")

    # ✅ MWI 설명 + 작업시간 설정을 한 페이지로
    st.markdown("### 📌 MWI(멍때림 지수)가 뭐야?")
    st.markdown(
        """
**MWI(Mind-Wandering Index)**는 “멍때림(휴식) 후에 내 인지 성능이 얼마나 회복/개선되었는지”를  
간단한 숫자로 표현한 **사용자 정의 지표**예요.

- 반응시간(초): **줄면(빨라지면)** 좋음  
- 오류 개수: **줄면** 좋음  
- 아이디어 개수: **늘면** 좋음  

이 개선율들을 합쳐 점수로 만들고, **휴식 시간(분)**으로 나눠서 “분당 효율”처럼 계산합니다.
"""
    )

    st.session_state.work_min = st.slider("작업 시간(분) 설정", 5, 90, int(st.session_state.work_min), step=5)

    st.markdown("### (선택) 휴식 전 측정값 입력")
    st.caption("MWI 계산을 위해 ‘휴식 전/후’ 값이 필요해요. 귀찮으면 0으로 두고 진행해도 됩니다.")

    c1, c2, c3 = st.columns(3)
    with c1:
        pre_rt = st.number_input("반응시간(초, 평균)", min_value=0.0, value=0.0, step=0.01)
    with c2:
        pre_err = st.number_input("오류 개수", min_value=0, value=0, step=1)
    with c3:
        pre_idea = st.number_input("아이디어 개수", min_value=0, value=0, step=1)

    if st.button("🚀 Work 모드 시작"):
        st.session_state.pre_metrics = {
            "rt": None if pre_rt <= 0 else float(pre_rt),
            "err": int(pre_err),
            "idea": int(pre_idea)
        }
        st.session_state.work_remaining_sec = None
        reset_mind_anchors()
        start_timer_minutes(st.session_state.work_min)
        go("work")


def render_work_page():
    st.subheader("🧩 Work 모드 (Work Page)")

    rem = remaining_seconds()
    st.info(f"⏱️ 남은 작업 시간: **{rem//60:02d}:{rem%60:02d}**")

    colA, colB, colC = st.columns(3)
    with colA:
        if st.button("😶‍🌫️ 지금 멍때리기(바로 전환)"):
            st.session_state.work_remaining_sec = rem
            stop_timer()
            reset_mind_anchors()
            go("choose")
    with colB:
        if st.button("⏹️ 작업 종료(결과로)"):
            stop_timer()
            go("results")
    with colC:
        if st.button("🔄 새로고침"):
            st.rerun()

    if rem == 0:
        st.session_state.work_remaining_sec = 0
        stop_timer()
        reset_mind_anchors()
        go("choose")

    time.sleep(1)
    st.rerun()


def render_choose_page():
    st.subheader("🧠 Mind-wander 준비 (Choose Page)")
    st.caption("어떤 방식으로 멍때림을 유도할지 선택하세요. (추천값도 표시됩니다)")

    rec, reason = bandit_recommend()
    st.session_state.recommended_stim = rec
    st.session_state.recommend_reason = reason
    st.success(f"✅ 오늘의 추천 자극: **{STIMULI[rec]}** / {reason}")

    chosen = st.selectbox(
        "유도 방식 선택",
        list(STIMULI.keys()),
        format_func=lambda k: STIMULI[k],
        index=list(STIMULI.keys()).index(rec)
    )
    st.session_state.chosen_stim = chosen

    st.session_state.rest_min = st.selectbox(
        "멍때림 시간(분)",
        REST_CHOICES,
        index=REST_CHOICES.index(DEFAULT_REST_MIN)
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("😶‍🌫️ 멍때림 시작"):
            reset_mind_anchors()
            start_timer_minutes(st.session_state.rest_min)
            go("mind")
    with col2:
        if st.button("↩️ 다시 Work 모드로 가기"):
            rem_work = st.session_state.work_remaining_sec
            if rem_work is None:
                start_timer_minutes(st.session_state.work_min)
            else:
                start_timer_seconds(max(0, int(rem_work)))
            go("work")
    with col3:
        if st.button("⛔ 종료(결과로)"):
            go("results")


def render_mind_page():
    st.subheader("😶‍🌫️ Mind-wander 모드 (Mind Page)")
    rem = remaining_seconds()
    st.info(f"⏱️ 남은 멍때림 시간: **{rem//60:02d}:{rem%60:02d}**")

    # ✅ 버튼을 자극 렌더링보다 먼저 처리 -> 페이지 전환 확실
    colA, colB, colC = st.columns(3)
    with colA:
        end_to_post = st.button("✅ 멍때림 종료(측정으로)")
    with colB:
        back_to_work = st.button("↩️ 다시 Work 모드로 가기")
    with colC:
        exit_to_results = st.button("⛔ 종료(결과로)")

    if end_to_post:
        stop_timer()
        go("post")

    if back_to_work:
        stop_timer()
        rem_work = st.session_state.work_remaining_sec
        if rem_work is None:
            start_timer_minutes(st.session_state.work_min)
        else:
            start_timer_seconds(max(0, int(rem_work)))
        go("work")

    if exit_to_results:
        stop_timer()
        go("results")

    if rem == 0:
        stop_timer()
        go("post")

    # 버튼 처리 후 자극 렌더링
    render_stimulus(st.session_state.chosen_stim, int(st.session_state.rest_min))

    time.sleep(1)
    st.rerun()


def render_post_page():
    st.subheader("📏 멍때림 후 측정 & 저장 (Post Page)")
    st.caption("MWI 계산을 위해 휴식 후 값을 입력하세요. (입력 안 해도 로그/추천은 저장 가능)")

    c1, c2, c3 = st.columns(3)
    with c1:
        post_rt = st.number_input("반응시간(초, 평균)", min_value=0.0, value=0.0, step=0.01)
    with c2:
        post_err = st.number_input("오류 개수", min_value=0, value=0, step=1)
    with c3:
        post_idea = st.number_input("아이디어 개수", min_value=0, value=0, step=1)

    if st.button("💾 저장하고 결과 보기"):
        pre = st.session_state.pre_metrics
        pre_rt, pre_err, pre_idea = pre.get("rt"), pre.get("err"), pre.get("idea")
        post_rt_val = None if post_rt <= 0 else float(post_rt)

        stim = st.session_state.chosen_stim
        rec = st.session_state.recommended_stim
        reason = st.session_state.recommend_reason
        work_min = int(st.session_state.work_min)
        rest_min = int(st.session_state.rest_min)

        mwi = None
        d_rt = d_err = d_idea = None

        if (pre_rt is not None and post_rt_val is not None) or (pre_err is not None) or (pre_idea is not None):
            mwi_val, d_rt, d_err, d_idea = compute_mwi(
                pre_rt, post_rt_val,
                pre_err, int(post_err),
                pre_idea, int(post_idea),
                rest_min
            )
            mwi = mwi_val
            if mwi is not None and not np.isnan(mwi):
                bandit_update(stim, mwi_val)

        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "work_min": work_min,
            "rest_min": rest_min,
            "recommended_stim": rec,
            "recommend_reason": reason,
            "chosen_stim": stim,
            "pre_rt": pre_rt,
            "post_rt": post_rt_val,
            "pre_err": pre_err,
            "post_err": int(post_err),
            "pre_idea": pre_idea,
            "post_idea": int(post_idea),
            "d_rt": d_rt,
            "d_err": d_err,
            "d_idea": d_idea,
            "mwi": mwi,
        }
        append_log(row)
        st.session_state.last_result = row
        go("results")


def render_results_page():
    st.subheader("📊 오늘 결과 (Results Page)")

    df_all = load_log()
    df_today = today_df(df_all)

    last = st.session_state.last_result
    if last is not None:
        st.markdown("### ✅ 이번 세션 요약")
        st.write(f"- Work: **{last.get('work_min')}분** / Rest: **{last.get('rest_min')}분**")
        st.write(f"- 추천 자극: **{STIMULI.get(last.get('recommended_stim'), last.get('recommended_stim'))}** ({last.get('recommend_reason')})")
        st.write(f"- 선택 자극: **{STIMULI.get(last.get('chosen_stim'), last.get('chosen_stim'))}**")

        mwi = last.get("mwi", None)
        if mwi is None or (isinstance(mwi, float) and np.isnan(mwi)):
            st.warning("MWI가 계산되지 않았어요(휴식 전/후 측정값이 부족). 그래도 로그/추천 결과는 저장되었습니다.")
        else:
            st.success(f"🧠 MWI: **{float(mwi):.4f}**")
            st.caption("MWI는 ‘휴식 전/후 개선율’을 휴식시간(분)으로 나눈 값(분당 효율)입니다.")

    st.markdown("---")
    st.markdown("### 🗂️ 오늘 로그")
    if df_today.empty:
        st.info("오늘 저장된 로그가 없습니다.")
    else:
        show_cols = [
            "ts", "work_min", "rest_min",
            "recommend_reason", "recommended_stim", "chosen_stim",
            "pre_rt", "post_rt", "pre_err", "post_err", "pre_idea", "post_idea", "mwi"
        ]
        show_cols = [c for c in show_cols if c in df_today.columns]
        df_view = df_today[show_cols].copy()

        if "recommended_stim" in df_view.columns:
            df_view["recommended_stim"] = df_view["recommended_stim"].map(lambda x: STIMULI.get(x, x))
        if "chosen_stim" in df_view.columns:
            df_view["chosen_stim"] = df_view["chosen_stim"].map(lambda x: STIMULI.get(x, x))

        st.dataframe(df_view.sort_values("ts", ascending=False), use_container_width=True)

        if "mwi" in df_today.columns and df_today["mwi"].notna().any():
            st.markdown("### 📈 자극별 평균 MWI(오늘)")
            tmp = df_today.copy()
            tmp = tmp[tmp["mwi"].notna()]
            tmp["chosen_name"] = tmp["chosen_stim"].map(lambda x: STIMULI.get(x, x))
            by_stim = tmp.groupby("chosen_name")["mwi"].mean().sort_values(ascending=False)
            st.bar_chart(by_stim)

    st.markdown("---")
    colA, colB = st.columns(2)
    with colA:
        if st.button("🔁 새로 시작(Setup으로)"):
            # 기존 기능 유지: 필요한 상태만 초기화하고 Setup으로
            for k in [
                "page", "running", "timer_start", "timer_total",
                "pre_metrics", "last_result",
                "recommended_stim", "recommend_reason", "chosen_stim", "rest_min",
                "work_remaining_sec",
                "prompt_anchor", "fixed_prompt", "breath_anchor"
            ]:
                if k in st.session_state:
                    del st.session_state[k]
            init_state()
            go("setup")
    with colB:
        if not df_all.empty:
            st.download_button(
                "⬇️ 전체 로그 CSV 다운로드",
                data=df_all.to_csv(index=False).encode("utf-8"),
                file_name="mindwand_log.csv",
                mime="text/csv"
            )


# ---------------------------
# Main
# ---------------------------
st.set_page_config(page_title=APP_TITLE, layout="centered")
init_state()

st.title(APP_TITLE)
st.caption("Setup → Work → Choose → Mind → Post → Results (페이지 분리형)")

# 사이드바: 언제든 종료(기존 기능 유지)
with st.sidebar:
    st.markdown("## ⛔ 종료")
    if st.button("프로그램 종료(오늘 결과 보기)"):
        stop_timer()
        go("results")

    st.markdown("---")
    st.markdown("## (참고) 추천 학습 상태")
    st.write("Q(평균보상):", st.session_state.bandit_q)
    st.write("N(선택횟수):", st.session_state.bandit_n)

# 라우팅(페이지 분리)
page = st.session_state.page

if page == "setup":
    render_setup_page()
elif page == "work":
    render_work_page()
elif page == "choose":
    render_choose_page()
elif page == "mind":
    render_mind_page()
elif page == "post":
    render_post_page()
elif page == "results":
    render_results_page()
else:
    st.session_state.page = "setup"
    st.rerun()