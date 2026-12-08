import streamlit as st
from app.llm import DEFAULT_INSTRUCTIONS, generate, safe_error_message

st.title("AI Advisors Lab — V0.1")
st.caption("Internal experiment only. Synthetic data only; not professional advice.")
question = st.text_area("Question", max_chars=8000)
instructions = st.text_area("Instructions", value=DEFAULT_INSTRUCTIONS, max_chars=4000)

if st.button("Generate response"):
    if not question.strip():
        st.warning("Enter a question.")
    else:
        try:
            with st.spinner("Requesting model response..."):
                result = generate(question, instructions)
            if result["status"] != "completed" or not result["text"].strip():
                st.warning("Response incomplete or empty. Do not treat as a pass.")
            if result["text"]:
                st.markdown(result["text"])
            st.json({k: v for k, v in result.items() if k != "text"})
        except Exception as exc:  # noqa: BLE001 - shown only as a safe message
            st.error(safe_error_message(exc))
