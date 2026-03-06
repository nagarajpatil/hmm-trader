#!/bin/bash
# Azure App Service startup command for Streamlit
python -m streamlit run dashboard/app.py \
  --server.port 8000 \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false
