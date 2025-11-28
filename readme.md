# Liver Segmentation with U-Net

This repository contains my implementation of an intelligent system for automatic liver segmentation from CT images.  
The project was developed as part of the AI Course Home Assignment (University of Eastern Finland, 2025).

## Features
- U-Net architecture trained on liver CT dataset
- Test-time augmentation (TTA)
- Post-processing (closing + largest component)
- Uncertainty visualization
- Streamlit web application (demo)

## Running locally
pip install -r requirements.txt
streamlit run app/demo_streamlit.py

## Public Demo (Render.com)
https://<your-app-url>.onrender.com

## Model Checkpoint
The Streamlit demo uses the file: