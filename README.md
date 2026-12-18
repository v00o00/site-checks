# Site check

A small web app that rates a business location as Good, Mid or Low using your trained model.

## Run it

1. Keep `business_viability_model.joblib` in this folder. Replace it with your own if you retrain.
2. Install what the model needs (you already have these from the training notebook):
   `pip install pandas numpy scikit-learn joblib`
3. Start the server:
   `python server.py`
4. Open http://127.0.0.1:8000

Stop the server with Ctrl+C. The server only listens on your own computer.

## Files

- `server.py`: serves the page and answers `POST /api/predict`. It validates every input, applies the same `add_features()` as the training notebook, and returns the rating, probabilities, an estimated 0-100 score and the profit numbers.
- `static/index.html`, `static/style.css`, `static/script.js`: the page.

## Important

- If you change `add_features()` in the training notebook, make the same change in `server.py`, then retrain and replace the `.joblib` file. A mismatch causes wrong ratings or a missing-features error.
- Use scikit-learn of the same version that trained the model, or `joblib.load` may warn or fail.
- The model was trained on synthetic data. Treat the results as a demo, not investment advice.
