# Corn Fertilizer Use Dashboard Setup

This guide runs the Streamlit dashboard locally on Windows. All commands are for **Command Prompt** (`cmd.exe`). The examples assume the project is in `D:\corn_fertilizer_dashboard`.

## 1. Install Python 3.13

1. Download and install the [Python Install Manager for Windows](https://www.python.org/downloads/windows/).
2. Open a new Command Prompt and run:

   ```cmd
   py install 3.13
   py -3.13 --version
   ```

   The version check should print `Python 3.13.x`. If your plain `python` command points to an old Miniconda installation, continue using the explicit commands in this guide.

## 2. Open the project and create a virtual environment

```cmd
cd /d D:\corn_fertilizer_dashboard
dir dashboard.py requirements.txt
py -3.13 -m venv .venv
```

The `dir` command should list both files. If you already created a working `.venv` for this project, reuse it and skip the last command. Using the environment's Python executable directly lets you run the project without activating it.

## 3. Install Streamlit and the project dependencies

```cmd
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit --version
```

The requirements file installs Streamlit, NumPy, pandas, Matplotlib, Seaborn, and scikit-learn. The second command confirms that Streamlit is installed in the project environment.

## 4. Run the dashboard

```cmd
.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Streamlit normally opens the dashboard in your browser. If no tab opens, copy the **Local URL** from Command Prompt. The default is [http://localhost:8501](http://localhost:8501).

The dashboard should show eight figures and two model comparison tables across historical fertilizer use, classification, and forecasts. Keep Command Prompt open while using it. Press **Ctrl+C** there to stop the server.

## 5. Run it again later

```cmd
cd /d D:\corn_fertilizer_dashboard
.venv\Scripts\python.exe -m streamlit run dashboard.py
```

## Troubleshooting

- **`py` is unavailable.** Open a new Command Prompt after installing the Python Install Manager and run `py -3.13 --version` again.
- **`No module named streamlit`.** Run the dependency installation in Step 3 using `.venv\Scripts\python.exe`.
- **`Could not load the fertilizer CSV`.** The dashboard downloads its dataset from GitHub at startup. Check that your internet connection can reach `raw.githubusercontent.com`, then restart the app.
