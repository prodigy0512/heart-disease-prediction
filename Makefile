install:
	pip install -r requirements.txt

test:
	pytest -q

train:
	python scripts/run_training.py --config configs/config.yaml

app:
	streamlit run app/streamlit_app.py
