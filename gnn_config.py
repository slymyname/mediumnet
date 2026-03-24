# -*- coding: utf-8 -*-
"""
Shared GNN configuration. Ensures training and inference use consistent temporal resolution.
"""
# Temporal resolution: data at dt20s, GNN predicts at dt300s
DATA_DT_SEC = 20
GNN_DT_SEC = 300
GNN_STEP_INTERVAL = GNN_DT_SEC // DATA_DT_SEC  # 15
