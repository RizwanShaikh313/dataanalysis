# Interactive CSV EDA Studio

A Streamlit and Plotly application for automated Exploratory Data Analysis (EDA) on uploaded CSV datasets.

## Setup & Run in VS Code

1. Open the `eda-studio` folder in VS Code.
2. Open the integrated terminal (`Ctrl + `` ` `` or `Cmd + `` ` ``).
3. Create and activate a virtual environment:
   - Windows:
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
4. Install dependencies and start the app:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
