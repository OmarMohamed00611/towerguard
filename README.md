# TowerGuard - predictive maintenance for cell towers
pip install pandas numpy scikit-learn matplotlib joblib flask requests pillow
cd server
python simulate_data.py; python eda.py; python features.py; python check_leakage.py
python baseline.py; python train_models.py; python evaluate_events.py; python make_figures.py
python api_server.py            # terminal 1
python stream_demo.py 55        # terminal 2
