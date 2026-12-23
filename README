# Where to see a species in Sri Lanka

Streamlit app: pick a species, see the map, the 10 recommended places with a confidence label,
and the SHAP explanation of why each place is suitable.

## Files
- `app.py`, `requirements.txt` : the app (this folder)
- `data/` : created by Cell 14 of the Colab notebook (folder `Models/Comparison/streamlit_app_data`)

## Put it online
1. Download the Drive folder `streamlit_app_data` and rename it to `data`.
2. Create a GitHub repository with this structure:
   ```
   app.py
   requirements.txt
   data/            (recommendations.csv, place_shap.csv, maps.npz, grid.json,
                     reliability.csv, drivers.json, shap_summary_*.png)
   ```
3. Go to https://share.streamlit.io, sign in with GitHub, choose the repository, main file `app.py`, and deploy.
4. Send the link to your supervisor.

## Run on your own computer
```
pip install -r requirements.txt
streamlit run app.py
```
