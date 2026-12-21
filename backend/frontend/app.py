from pathlib import Path
import streamlit as st

ai_score = result.get("ai_tamper_score")
heatmap_path = result.get("ai_heatmap_path")
boxes = result.get("ai_boxes") or []

if ai_score is not None:
    st.metric("AI Tamper Score", f"{ai_score:.4f}")
    st.caption(f"Detected regions: {len(boxes)}")

if heatmap_path and Path(heatmap_path).exists():
    st.image(heatmap_path, caption="YOLOv8n Forensic Overlay", use_container_width=True)