# AURA — Real-Time Fatigue Detection Service
# One-stop reproduction.  `make all` = dataset -> train -> evaluate -> test.
PY ?= .venv/bin/python
ifeq ($(wildcard .venv/bin/python),)
PY = python3
endif

.PHONY: help venv install demo-data dataset render-clips train evaluate test notebook smoke api ui demo up down logs clean

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## create .venv (PEP 668 systems refuse global pip installs)
	python3 -m venv .venv && .venv/bin/pip install --upgrade pip

install:  ## install the pinned stack
	$(PY) -m pip install -r requirements.txt
	# mediapipe declares opencv-contrib-python; the *headless* build is the one that
	# imports without libGL.so.1, so swap it explicitly (see README "Install notes").
	-$(PY) -m pip uninstall -y opencv-contrib-python
	$(PY) -m pip install --no-deps --force-reinstall opencv-contrib-python-headless==4.10.0.84

render-clips:  ## render the labelled portrait clips (no webcam required)
	$(PY) src/video_synth.py --out data/videos/sample_drowsy.mp4    --subject subject1 --duration 60 --seed 7
	$(PY) src/video_synth.py --out data/videos/clip_s1b.mp4         --subject subject1 --duration 55 --seed 101 --alert-fraction 0.5
	$(PY) src/video_synth.py --out data/videos/clip_s1c.mp4         --subject subject1 --duration 55 --seed 404 --alert-fraction 0.5
	$(PY) src/video_synth.py --out data/videos/sample_drowsy_s2.mp4 --subject subject2 --duration 60 --seed 21
	$(PY) src/video_synth.py --out data/videos/clip_s2b.mp4         --subject subject2 --duration 55 --seed 202 --alert-fraction 0.5
	$(PY) src/video_synth.py --out data/videos/sample_drowsy_s3.mp4 --subject subject3 --duration 48 --seed 33 --alert-fraction 0.52
	$(PY) src/video_synth.py --out data/videos/clip_s3b.mp4         --subject subject3 --duration 55 --seed 303 --alert-fraction 0.5
	$(PY) src/video_synth.py --out data/videos/demo_clip.mp4        --subject subject1 --duration 18 --size 480 --fps 20 --seed 11 --alert-fraction 0.5

dataset:  ## extract windowed features from every clip + simulated sessions -> data/labels/features.csv
	bash scripts/build_dataset.sh

demo-data: render-clips dataset  ## full reproduction of the shipped dataset

train:  ## train + cross-validate LightGBM -> models/
	$(PY) src/train.py --search-iter 14

evaluate:  ## metrics, plots, latency benchmark, report -> evaluation/
	$(PY) src/evaluate.py --video data/videos/demo_clip.mp4 --frames 360

test:  ## pytest smoke + unit suite
	$(PY) -m pytest -q

notebook:  ## regenerate + execute notebooks/fatigue_walkthrough.ipynb
	$(PY) -m pip install -q -r requirements-dev.txt
	$(PY) -m ipykernel install --user --name aura --display-name "AURA (project venv)" >/dev/null
	$(PY) tools/build_notebook.py

smoke:  ## drive the dashboard headlessly and fail on any exception
	$(PY) tools/smoke_ui.py

demo: train evaluate test notebook  ## rebuild model, report, tests and notebook

api:  ## run the FastAPI service on :8000
	$(PY) -m uvicorn api.main:app --host 0.0.0.0 --port $${API_PORT:-8000}

ui:  ## run the Streamlit demo on :8501
	$(PY) -m streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0

up:  ## docker compose up (api + streamlit + mongo)
	docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

clean:  ## remove caches + generated artifacts
	rm -rf .pytest_cache **/__pycache__ data/labels/features.csv models/fatigue_lgbm.pkl models/scaler.pkl models/linucb_state.json data/events.db
