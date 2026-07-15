import streamlit as st

class StateManager:
    @staticmethod
    def get(key: str, default=None):
        return st.session_state.get(key, default)

    @staticmethod
    def set(key: str, value):
        st.session_state[key] = value

    @staticmethod
    def navigate_to(page: str):
        StateManager.set("m1_page", page)
        st.rerun()

    @staticmethod
    def init():
        if "m1_page" not in st.session_state:
            st.session_state["m1_page"] = "home"