# NeuroSage research redesign

This folder contains replacement files for the Streamlit app in `NeuroSage_MindWave_updated/NeuroSage-main`:

- `app.py`: redesigned research application; removes legacy manual/16-channel prediction controls.
- `mindwave_analysis.py`: MindWave signal, Welch and permutation entropy calculations.
- `brain_view.html`: interactive conceptual 3D-style visualization; no external 3D asset required.
- `pilot_summary.json`: aggregate summaries derived from the supplied ds004504 `features.csv` and `metrics.csv`; contains no participant IDs.

Upload all four files together to the existing app directory on a review branch. The existing requirements include streamlit, numpy, pandas and scipy; no new Python dependencies are needed. The app still uses a CSV file picker for the MindWave recording because the deployed web application does not yet connect directly to the headset. Avoid deleting that input until a working acquisition path replaces it.

The pilot is exploratory and not a diagnostic model. The historical 30 repeated splits reuse the same participants, are post-hoc, and are not independent validation. See in-app method notes. No Meta checkpoints or individual predictions are used. The brain is schematic, not a reconstruction or real anatomy.

Run from this directory: `streamlit run app.py`. Select `EEG Analysis` is no longer required; open the Signal Explorer tab and choose a recording. Original model files in the repository remain untouched, but the redesigned UI does not load them. No claim is made that existing unsafe legacy model endpoints outside this app have been removed from Git history.
