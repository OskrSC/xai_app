"""Componentes de carga para Streamlit."""
import streamlit as st
from contextlib import contextmanager
import time

@contextmanager
def spinner(message: str = "Cargando..."):
    """Context manager para mostrar un spinner durante una operación."""
    with st.spinner(message):
        yield

def progress_bar(iterable, desc: str = "Progreso", total: int = None):
    """Iterador con barra de progreso."""
    if total is None:
        total = len(iterable)
    progress = st.progress(0)
    status = st.empty()
    for i, item in enumerate(iterable):
        progress.progress((i + 1) / total)
        status.text(f"{desc}: {i+1}/{total}")
        yield item
    progress.empty()
    status.empty()

def show_success(message: str, duration: int = 3):
    """Muestra un mensaje de éxito temporal."""
    placeholder = st.empty()
    placeholder.success(message)
    time.sleep(duration)
    placeholder.empty()

def show_error(message: str, duration: int = 5):
    """Muestra un mensaje de error temporal."""
    placeholder = st.empty()
    placeholder.error(message)
    time.sleep(duration)
    placeholder.empty()