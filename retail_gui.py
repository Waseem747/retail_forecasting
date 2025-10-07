import sys, os, pandas as pd, numpy as np
from datetime import datetime, timedelta

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTableWidget, QTableWidgetItem, QLabel, QProgressBar,
    QFileDialog, QMessageBox, QTabWidget, QTextEdit, QGroupBox,
    QFormLayout, QLineEdit, QSizePolicy, QComboBox, QListWidget,
    QAbstractItemView, QSpinBox, QSplitter
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont

# ensure we find the engine
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retail_forecaster import RetailForecaster


# ------------------------------------------------------------------
# Worker
# ------------------------------------------------------------------
class Worker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, operation, forecaster, df=None, periods=1, context_df=None):
        super().__init__()
        self.operation = operation
        self.forecaster = forecaster
        self.df = df
        self.periods = periods
        self.context_df = context_df

    def run(self):
        try:
            if self.operation == "train":
                self.progress.emit(30)
                metrics = self.forecaster.train(self.df)
                self.progress.emit(100)
                self.finished.emit({"status": "trained", "metrics": metrics})

            elif self.operation == "forecast":
                self.progress.emit(50)
                forecasts = self.forecaster.forecast(self.context_df, self.periods)
                self.progress.emit(100)
                self.finished.emit({"status": "forecasted", "forecasts": forecasts})

        except Exception as e:
            self.error.emit(str(e))


# ------------------------------------------------------------------
# Main GUI
# ------------------------------------------------------------------
class RetailAIGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.forecaster = RetailForecaster()
        self.df = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("RetailAI – Comprehensive Forecaster")
        self.setGeometry(100, 100, 1400, 900)
        self.setStyleSheet(self._stylesheet())

        central = QWidget()
        self.setCentralWidget(central)
        main = QVBoxLayout(central)

        main.addWidget(self._header())
        self.tabs = QTabWidget()
        self.tabs.addTab(self._data_tab(), "Data & Configuration")
        self.tabs.addTab(self._forecast_tab(), "Forecasting")
        main.addWidget(self.tabs)
        self.statusBar().showMessage("Ready – load a CSV file")

    # ---------------------------  UI helpers  --------------------------
    def _header(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(20, 10, 20, 10)
        title = QLabel("RetailAI")
        title.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        self.progress.setFixedWidth(200)
        lay.addWidget(title)
        lay.addStretch()
        lay.addWidget(self.progress)
        return w

    def _stylesheet(self):
        return """
        QMainWindow{background:#f8fafc;}
        QTabWidget::pane{border:1px solid #e2e8f0;border-radius:8px;background:white;margin:5px;}
        QTabBar::tab{background:#e2e8f0;color:#4a5568;padding:10px 18px;margin-right:3px;border-top-left-radius:6px;border-top-right-radius:6px;}
        QTabBar::tab:selected{background:#4a6cf7;color:white;}
        QPushButton{border:none;padding:8px 16px;border-radius:6px;font-weight:600;}
        QGroupBox{font-weight:bold;border:1px solid #e2e8f0;border-radius:8px;margin-top:10px;padding:10px;}
        QLineEdit,QTextEdit,QTableWidget,QListWidget,QComboBox,QSpinBox{
            border:1px solid #cbd5e0;padding:6px;border-radius:6px;background:white;
        }
        QTableWidget::item{padding:4px;}
        QHeaderView::section{background:#f7fafc;padding:5px;border:1px solid #e2e8f0;}
        """

    # --------------------------  data tab  -----------------------------
    def _data_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        # file
        g = QGroupBox("Data File")
        h = QHBoxLayout()
        self.file_path = QLineEdit()
        self.file_path.setPlaceholderText("CSV file …")
        btn_browse = QPushButton("Browse")
        btn_browse.clicked.connect(self.browse_file)
        btn_load = QPushButton("Load")
        btn_load.clicked.connect(self.load_data)
        btn_load.setStyleSheet("background:#4299e1;color:white;")
        h.addWidget(self.file_path)
        h.addWidget(btn_browse)
        h.addWidget(btn_load)
        g.setLayout(h)
        lay.addWidget(g)

        # column selection
        g = QGroupBox("Column Roles (move with ▲▼ or drag)")
        f = QFormLayout(g)
        self.combo_date = QComboBox()
        self.combo_target = QComboBox()
        self.list_all = QListWidget()
        self.list_all.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_all.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list_all.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)

        self.list_cat = QListWidget()
        self.list_cat.setAcceptDrops(True)
        self.list_cat.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list_cat.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)

        self.list_num = QListWidget()
        self.list_num.setAcceptDrops(True)
        self.list_num.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list_num.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)

        btn_cfg = QPushButton("Configure Model")
        btn_cfg.setStyleSheet("background:#38a169;color:white;")
        btn_cfg.clicked.connect(self.configure_model)

        f.addRow("Date:", self.combo_date)
        f.addRow("Target:", self.combo_target)
        f.addRow("Available:", self.list_all)
        f.addRow("Categorical:", self.list_cat)
        f.addRow("Numeric:", self.list_num)
        f.addRow("", btn_cfg)
        lay.addWidget(g)

        # preview
        g = QGroupBox("Data Preview (first 50 rows)")
        v = QVBoxLayout(g)
        self.data_table = QTableWidget()
        self.data_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        v.addWidget(self.data_table)
        lay.addWidget(g)

        # train
        btn_train = QPushButton("Train Model")
        btn_train.setStyleSheet("background:#4a5568;color:white;")
        btn_train.clicked.connect(self.train_model)
        lay.addWidget(btn_train)
        return w

    # ------------------------  forecast tab  ---------------------------
    def _forecast_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        h = QHBoxLayout()
        h.addWidget(QLabel("Forecast periods:"))
        self.spin_periods = QSpinBox()
        self.spin_periods.setRange(1, 90)
        self.spin_periods.setValue(14)
        btn_forecast = QPushButton("Generate Forecast")
        btn_forecast.setStyleSheet("background:#4a6cf7;color:white;")
        btn_forecast.clicked.connect(self.generate_forecast)
        btn_export = QPushButton("Export CSV")
        btn_export.clicked.connect(self.export_forecast)
        h.addWidget(self.spin_periods)
        h.addWidget(btn_forecast)
        h.addWidget(btn_export)
        h.addStretch()
        lay.addLayout(h)

        self.forecast_text = QTextEdit()
        self.forecast_text.setReadOnly(True)
        lay.addWidget(self.forecast_text)
        return w

    # ------------------------------------------------------------------
    # slots
    # ------------------------------------------------------------------
    def browse_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV (*.csv)")
        if path:
            self.file_path.setText(path)

    def load_data(self):
        path = self.file_path.text()
        if not os.path.isfile(path):
            QMessageBox.warning(self, "File", "Select a valid CSV file")
            return
        try:
            self.df = pd.read_csv(path)
            self.populate_column_selectors()
            self.refresh_table()
            self.statusBar().showMessage(f"Loaded {len(self.df)} rows")
        except Exception as e:
            QMessageBox.critical(self, "Load", str(e))

    def populate_column_selectors(self):
        cols = self.df.columns.tolist()
        self.combo_date.clear()
        self.combo_target.clear()
        self.list_all.clear()
        self.list_cat.clear()
        self.list_num.clear()
        self.combo_date.addItems(cols)
        self.combo_target.addItems(cols)
        self.list_all.addItems(cols)

    def refresh_table(self):
        if self.df is None:
            return
        preview = self.df.head(50)
        self.data_table.setRowCount(preview.shape[0])
        self.data_table.setColumnCount(preview.shape[1])
        self.data_table.setHorizontalHeaderLabels(preview.columns)
        for i in range(preview.shape[0]):
            for j in range(preview.shape[1]):
                self.data_table.setItem(i, j, QTableWidgetItem(str(preview.iloc[i, j])))
        self.data_table.resizeColumnsToContents()

    def configure_model(self):
        if self.df is None:
            QMessageBox.warning(self, "Configure", "Load data first")
            return
        date = self.combo_date.currentText()
        target = self.combo_target.currentText()
        cats = [self.list_cat.item(i).text() for i in range(self.list_cat.count())]
        nums = [self.list_num.item(i).text() for i in range(self.list_num.count())]
        self.forecaster.configure(
            date_col=date,
            target_col=target,
            cat_cols=cats,
            num_cols=nums,
            lag_features=True,
        )
        self.statusBar().showMessage("Model configured – ready to train")

    def train_model(self):
        if self.df is None:
            QMessageBox.warning(self, "Train", "Load data first")
            return
        if not self.forecaster.date_col:
            QMessageBox.warning(self, "Train", "Configure columns first")
            return
        self.start_worker("train")

    def generate_forecast(self):
        if not self.forecaster.is_trained:
            QMessageBox.warning(self, "Forecast", "Train model first")
            return
        if self.df is None:
            QMessageBox.warning(self, "Forecast", "Load data first")
            return
        periods = self.spin_periods.value()
        context = self.df.tail(90).copy()  # last 3 months as context
        self.start_worker("forecast", periods=periods, context_df=context)

    # ------------------------------------------------------------------
    # worker glue
    # ------------------------------------------------------------------
    def start_worker(self, operation, periods=1, context_df=None):
        self.worker = Worker(operation, self.forecaster, self.df, periods, context_df)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.statusBar().showMessage(f"{operation.title()} running …")
        self.worker.start()

    def on_finished(self, res):
        self.progress.setVisible(False)
        if res["status"] == "trained":
            m = res["metrics"]
            QMessageBox.information(
                self,
                "Training done",
                f'MAE:  {m["mae"]:.2f}\nRMSE: {m["rmse"]:.2f}\nSamples: {m["train_samples"]}',
            )
            self.statusBar().showMessage("Model trained")
        elif res["status"] == "forecasted":
            self.display_forecast(res["forecasts"])

    def on_error(self, txt):
        self.progress.setVisible(False)
        QMessageBox.critical(self, "Error", txt)
        self.statusBar().showMessage("Error – see dialog")

    # ------------------------------------------------------------------
    # forecast display + export
    # ------------------------------------------------------------------
    def display_forecast(self, forecasts):
        last_date = pd.to_datetime(self.df[self.forecaster.date_col].max())
        rows = []
        for i, val in enumerate(forecasts, 1):
            rows.append([last_date + timedelta(days=i), val])
        self.forecast_df = pd.DataFrame(rows, columns=["date", "forecast"])
        html = """
        <style>
        body{font-family:Segoe UI,system-ui;font-size:14px;}
        table{border-collapse:collapse;width:100%;}
        th,td{padding:6px 10px;text-align:left;border-bottom:1px solid #ddd;}
        th{background:#f7fafc;}
        </style>
        <table>
        <tr><th>Date</th><th>Forecast</th></tr>
        """
        for _, r in self.forecast_df.iterrows():
            html += f'<tr><td>{r["date"].strftime("%Y-%m-%d")}</td><td>${r["forecast"]:,.2f}</td></tr>'
        html += "</table>"
        self.forecast_text.setHtml(html)

    def export_forecast(self):
        if not hasattr(self, "forecast_df"):
            QMessageBox.information(self, "Export", "No forecast to export")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Forecast", "forecast.csv", "CSV (*.csv)")
        if path:
            self.forecast_df.to_csv(path, index=False)
            QMessageBox.information(self, "Export", "Saved – open in Excel / Sheets")


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    win = RetailAIGUI()
    win.show()
    sys.exit(app.exec())