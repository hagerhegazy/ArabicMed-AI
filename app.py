"""
المساعد الطبي — Streamlit chat UI for the grounded Arabic medical RAG assistant.

Run:  streamlit run app.py
"""

import hashlib
import html
import time
import inspect
import streamlit as st

st.set_page_config(
    page_title="المساعد الطبي",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

from src.conversation.history import ConversationHistory  # noqa: E402
from src.rag import pipeline as rag  # noqa: E402
from src.speech.stt import stt_ready, transcribe_bytes  # noqa: E402
from src.speech.tts import synthesize  # noqa: E402

NATIVE_MIC = "accept_audio" in inspect.signature(st.chat_input).parameters

EXAMPLES = [
    "ما أعراض داء السكري؟",
    "كيف أقي نفسي من ارتفاع ضغط الدم؟",
    "ما أسباب السمنة وزيادة الوزن؟",
    "ما هي أعراض الاكتئاب؟",
]

# --------------------------------------------------------------------------- styling
from pathlib import Path
st.markdown(f"<style>{(Path(__file__).parent/'theme.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- state
def _init_state() -> None:
    st.session_state.setdefault("history", ConversationHistory())
    st.session_state.setdefault("messages", [])          # what is shown in the chat
    st.session_state.setdefault("last_audio_hash", "")
    st.session_state.setdefault("pending_transcript", "")
    st.session_state.setdefault("queued", None)


_init_state()


@st.cache_resource(show_spinner="جارٍ تحميل نموذج البحث (أول مرة فقط)…")
def _warmup() -> bool:
    rag._get_model()
    rag._get_collection()
    return True


_warmup()


def new_conversation() -> None:
    st.session_state.history.clear()
    st.session_state.messages.clear()
    st.session_state.pending_transcript = ""
    st.session_state.last_audio_hash = ""


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🩺 المساعد الطبي")
    st.caption("معلومات صحية موثّقة من منظمة الصحة العالمية (WHO) — وليست تشخيصاً أو وصفة علاجية.")
    st.button("➕ محادثة جديدة", on_click=new_conversation, use_container_width=True)
    # st.divider()

    # st.markdown("### 🎙️ سؤال صوتي")
    # if NATIVE_MIC and stt_ready():
    #     st.caption("اضغط على أيقونة الميكروفون داخل مربع الكتابة لتسجيل سؤالك 🎙️")
    # elif not stt_ready():
    #     audio = st.audio_input("سجّل سؤالك", label_visibility="collapsed")
    #     if audio is not None:
    #         raw = audio.getvalue()
    #         digest = hashlib.md5(raw).hexdigest()
    #         if digest != st.session_state.last_audio_hash:
    #             st.session_state.last_audio_hash = digest
    #             mime = getattr(audio, "type", "") or ""
    #             suffix = ".webm" if "webm" in mime else ".ogg" if "ogg" in mime else ".wav"
    #             with st.spinner("جارٍ تحويل الصوت إلى نص…"):
    #                 try:
    #                     st.session_state.pending_transcript = transcribe_bytes(raw, suffix=suffix, language="ar")
    #                 except Exception as exc:  # noqa: BLE001
    #                     st.session_state.pending_transcript = ""
    #                     st.error(f"تعذّر التعرف على الصوت: {exc}")
    #             if not st.session_state.pending_transcript:
    #                 st.warning("لم أتمكّن من فهم الكلام. حاول مرة أخرى بوضوح.")
    #     if st.session_state.pending_transcript:
    #         edited = st.text_area(
    #             "راجع النص وعدّله قبل الإرسال",
    #             value=st.session_state.pending_transcript,
    #             key=f"edit_{st.session_state.last_audio_hash}",
    #             height=90,
    #         )
    #         if st.button("إرسال السؤال ➤", use_container_width=True, type="primary") and edited.strip():
    #             st.session_state.queued = edited.strip()
    #             st.session_state.pending_transcript = ""

    st.divider()
    auto_speak = st.toggle("🔊 قراءة الإجابة صوتياً تلقائياً", value=False)
    debug = st.toggle("🔬 تفاصيل الاسترجاع (للمطورين)", value=False)
    st.caption("المصدر: صحائف وقائع منظمة الصحة العالمية (CC BY-NC-SA 3.0 IGO). للاستخدام غير التجاري.")


# --------------------------------------------------------------------------- rendering
def render_sources(citations) -> None:
    with st.expander(f"📚 المصادر المستخدمة ({len(citations)})", expanded=False):
        for c in citations:
            st.markdown(f"**[{c.index}] {c.title}** — {c.section}")
            snippet = html.escape(c.chunk_text[:600]) + ("…" if len(c.chunk_text) > 600 else "")
            st.markdown(f'<div class="src-snippet">{snippet}</div>', unsafe_allow_html=True)
            st.markdown(f"[🔗 فتح المصدر الأصلي]({c.source_url})")


def render_audio(idx: int, msg: dict) -> None:
    if msg.get("audio"):
        autoplay = msg.pop("autoplay", False)
        try:
            st.audio(msg["audio"], format="audio/mp3", autoplay=autoplay)
        except TypeError:                                   # older Streamlit without autoplay
            st.audio(msg["audio"], format="audio/mp3")
    elif st.button("🔊 استمع", key=f"tts_{idx}"):
        try:
            with st.spinner("جارٍ تحويل الإجابة إلى صوت…"):
                msg["audio"] = synthesize(msg["content"])
                msg["autoplay"] = True
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"تعذّر توليد الصوت: {exc}")


def render_message(idx: int, msg: dict) -> None:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            st.markdown(msg["content"])
        return
    with st.chat_message("assistant", avatar="🩺"):
        if msg.get("error"):
            st.error(msg["content"])
            return
        if msg.get("refused"):
            if msg.get("refusal_type") in("personal_advice","crisis"):
                st.info(msg["content"], icon="👩‍⚕️")
            else:
                st.warning(msg["content"], icon="⚠️")
        else:
            st.markdown(msg["content"])
            if msg.get("citations"):
                render_sources(msg["citations"])
            render_audio(idx, msg)
        if debug and msg.get("meta"):
            st.caption(msg["meta"])


def hero() -> None:
    st.markdown(
        '<div class="hero"><h1>🩺 المساعد الطبي</h1>'
        "<p>اسألني عن الأمراض والأعراض والوقاية — وأجيبك من مصادر منظمة الصحة العالمية مع ذكر المصدر.</p></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex_{i}", use_container_width=True):
            st.session_state.queued = q
            st.rerun()


# --------------------------------------------------------------------------- main flow
if not st.session_state.messages and not st.session_state.queued:
    hero()

for i, m in enumerate(st.session_state.messages):
    render_message(i, m)

if NATIVE_MIC and stt_ready():
    chat_value = st.chat_input("اكتب سؤالك الطبي هنا…", accept_audio=True)
else:
    chat_value = st.chat_input("اكتب سؤالك الطبي هنا…")
typed, voice = "", None
if isinstance(chat_value, str):
    typed = chat_value
elif chat_value is not None:
    typed = getattr(chat_value, "text", "") or ""
    voice = getattr(chat_value, "audio", None)
if voice is not None and not typed:
    with st.spinner("جارٍ تحويل الصوت إلى نص…"):
        try:
            typed = transcribe_bytes(voice.getvalue(), suffix=".wav", language="ar")
        except Exception as exc:  # noqa: BLE001
            st.error(f"تعذّر التعرف على الصوت: {exc}")
    if not typed:
        st.warning("لم أتمكّن من فهم الكلام. حاول مرة أخرى بوضوح.")

question = st.session_state.queued or typed
st.session_state.queued = None

if question:
    prior = st.session_state.history.to_llm_format()          # history BEFORE this question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    reply: dict
    with st.chat_message("assistant", avatar="🩺"):
        with st.status("جارٍ البحث في مصادر منظمة الصحة العالمية…", expanded=False) as status:
            try:
                t0 = time.time()
                result = rag.answer(question=question, history=prior)
                status.update(label="تم", state="complete")
                reply = {
                    "role": "assistant",
                    "content": result.text,
                    "refused": result.refused,
                    "refusal_type": getattr(result, "refusal_type", ""),
                    "citations": result.citations,
                    "meta": (
                        f"استعلام البحث: {getattr(result, 'search_query', '') or question} | الزمن: {time.time() - t0:.1f} s"
                        f"أقرب مسافة: {result.distances[0]:.3f}" if result.distances else ""
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                status.update(label="حدث خطأ", state="error")
                busy = any(k in str(exc).lower() for k in ("429", "quota", "rate", "timeout"))
                reply = {
                    "role": "assistant",
                    "error": True,
                    "content": ("الخدمة مشغولة حالياً أو تجاوزت الحد المسموح، حاول بعد قليل."
                                if busy else f"تعذّر توليد الإجابة: {exc}"),
                }

    if not reply.get("error"):
        st.session_state.history.add_user(question)
        st.session_state.history.add_assistant(reply["content"], refused=reply["refused"])
        if auto_speak and not reply["refused"]:
            try:
                reply["audio"] = synthesize(reply["content"])
                reply["autoplay"] = True
            except Exception as exc:  # noqa: BLE001
                reply["content_audio_error"] = str(exc)
    st.session_state.messages.append(reply)
    st.rerun()
