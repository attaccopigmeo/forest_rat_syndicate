import os
import csv
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import pandas as pd
from PIL import Image, ImageTk
from ultralytics import YOLO

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ForestAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Анализ породного состава леса")
        self.root.geometry("1400x900")
        self.root.minsize(1100, 700)

        self.model_path = "best.pt"
        self.model = None
        self.image_path = None
        self.current_tk_image = None
        self.last_result_df = None
        self.last_annotated_bgr = None

        self._build_ui()
        self._load_model()

    def _build_ui(self):
        top_frame = tk.Frame(self.root)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        self.btn_load = tk.Button(
            top_frame, text="Загрузить снимок", width=18, command=self.load_image
        )
        self.btn_load.pack(side=tk.LEFT, padx=5)

        self.btn_run = tk.Button(
            top_frame,
            text="Запустить анализ",
            width=18,
            command=self.run_analysis,
            state=tk.DISABLED,
        )
        self.btn_run.pack(side=tk.LEFT, padx=5)

        self.btn_save_csv = tk.Button(
            top_frame,
            text="Сохранить CSV",
            width=18,
            command=self.save_csv,
            state=tk.DISABLED,
        )
        self.btn_save_csv.pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="Готово")
        self.status_label = tk.Label(
            top_frame, textvariable=self.status_var, anchor="w"
        )
        self.status_label.pack(side=tk.LEFT, padx=20)

        main_paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashrelief=tk.RAISED)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        left_frame = tk.LabelFrame(main_paned, text="Снимок и разметка")
        main_paned.add(left_frame, stretch="always", minsize=600)

        self.image_label = tk.Label(left_frame, text="Загрузите изображение", anchor="center")
        self.image_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        right_paned = tk.PanedWindow(main_paned, orient=tk.VERTICAL, sashrelief=tk.RAISED)
        main_paned.add(right_paned, minsize=350)

        table_frame = tk.LabelFrame(right_paned, text="Породный состав")
        right_paned.add(table_frame, minsize=250)

        columns = ("species", "count", "percent")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=12)
        self.tree.heading("species", text="Порода")
        self.tree.heading("count", text="Кол-во")
        self.tree.heading("percent", text="%")
        self.tree.column("species", width=180, anchor="w")
        self.tree.column("count", width=80, anchor="center")
        self.tree.column("percent", width=80, anchor="center")

        tree_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=10)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 10), pady=10)

        bottom_info = tk.Frame(table_frame)
        bottom_info.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.total_var = tk.StringVar(value="Всего обнаружено деревьев: 0")
        self.summary_label = tk.Label(bottom_info, textvariable=self.total_var, anchor="w")
        self.summary_label.pack(fill=tk.X)

        chart_frame = tk.LabelFrame(right_paned, text="Диаграмма")
        right_paned.add(chart_frame, minsize=250)

        self.figure = Figure(figsize=(5, 4), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("Распределение пород")
        self.chart_canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def _load_model(self):
        if not os.path.exists(self.model_path):
            messagebox.showerror(
                "Ошибка",
                f"Файл модели '{self.model_path}' не найден.\nПоместите best.pt рядом с app.py."
            )
            self.status_var.set("Модель не найдена")
            return

        try:
            self.status_var.set("Загрузка модели...")
            self.root.update_idletasks()
            self.model = YOLO(self.model_path)
            self.status_var.set("Модель загружена")
        except Exception as e:
            messagebox.showerror("Ошибка загрузки модели", str(e))
            self.status_var.set("Ошибка загрузки модели")

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Выберите аэрофотоснимок",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path:
            return

        self.image_path = path
        self._show_image(path)
        self._clear_results()
        self.status_var.set(f"Загружено: {os.path.basename(path)}")

        if self.model is not None:
            self.btn_run.config(state=tk.NORMAL)

    def _show_image(self, image_source):
        try:
            if isinstance(image_source, str):
                pil_image = Image.open(image_source).convert("RGB")
            else:
                rgb = cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb)

            label_w = max(self.image_label.winfo_width(), 600)
            label_h = max(self.image_label.winfo_height(), 500)

            pil_image.thumbnail((label_w - 20, label_h - 20))
            self.current_tk_image = ImageTk.PhotoImage(pil_image)
            self.image_label.config(image=self.current_tk_image, text="")
        except Exception as e:
            messagebox.showerror("Ошибка отображения изображения", str(e))

    def _clear_results(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        self.last_result_df = None
        self.last_annotated_bgr = None
        self.total_var.set("Всего обнаружено деревьев: 0")
        self.btn_save_csv.config(state=tk.DISABLED)

        self.ax.clear()
        self.ax.set_title("Распределение пород")
        self.chart_canvas.draw()

    def run_analysis(self):
        if self.model is None:
            messagebox.showerror("Ошибка", "Модель не загружена.")
            return

        if not self.image_path:
            messagebox.showwarning("Предупреждение", "Сначала загрузите изображение.")
            return

        try:
            self.status_var.set("Выполняется анализ...")
            self.root.update_idletasks()

            results = self.model.predict(
                source=self.image_path,
                conf=0.25,
                save=False,
                verbose=False
            )

            if not results:
                messagebox.showinfo("Результат", "Модель не вернула результатов.")
                self.status_var.set("Результатов нет")
                return

            result = results[0]
            annotated = result.plot()
            self.last_annotated_bgr = annotated
            self._show_image(annotated)

            df = self._build_statistics(result)
            self.last_result_df = df

            self._fill_table(df)
            self._draw_chart(df)

            total = int(df["count"].sum()) if not df.empty else 0
            self.total_var.set(f"Всего обнаружено деревьев: {total}")

            if not df.empty:
                self.btn_save_csv.config(state=tk.NORMAL)

            self.status_var.set("Анализ завершён")

        except Exception as e:
            messagebox.showerror("Ошибка анализа", str(e))
            self.status_var.set("Ошибка анализа")

    def _build_statistics(self, result):
        boxes = result.boxes
        names = result.names
        
        rus_names = {"dead": "Мёртвое дерево", "el": "Ель", "lipa": "Липа", "pihta": "Пихта", "bereza": "Берёза", "osina": "Осина"}

        if boxes is None or boxes.cls is None or len(boxes.cls) == 0:
            return pd.DataFrame(columns=["species", "count", "percent"])

        class_ids = [int(x) for x in boxes.cls.tolist()]
        counts = {}

        for cls_id in class_ids:
            class_name = names.get(cls_id, f"class_{cls_id}")
            counts[class_name] = counts.get(class_name, 0) + 1

        total = sum(counts.values())

        rows = []
        for species, count in counts.items():
            percent = round(count / total * 100, 2) if total > 0 else 0.0
            rows.append(
                {
                    "species": rus_names[species],
                    "count": count,
                    "percent": percent,
                }
            )

        df = pd.DataFrame(rows).sort_values(by="count", ascending=False).reset_index(drop=True)
        return df

    def _fill_table(self, df):
        for item in self.tree.get_children():
            self.tree.delete(item)

        if df.empty:
            self.tree.insert("", tk.END, values=("Деревья не обнаружены", "-", "-"))
            return

        for _, row in df.iterrows():
            self.tree.insert(
                "",
                tk.END,
                values=(row["species"], int(row["count"]), f'{row["percent"]:.2f}')
            )

    def _draw_chart(self, df):
        self.ax.clear()

        if df.empty:
            self.ax.set_title("Распределение пород")
            self.ax.text(0.5, 0.5, "Нет данных", ha="center", va="center")
            self.chart_canvas.draw()
            return

        labels = df["species"].tolist()
        sizes = df["count"].tolist()

        self.ax.pie(
            sizes,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90
        )
        self.ax.set_title("Распределение пород")
        self.chart_canvas.draw()

    def save_csv(self):
        if self.last_result_df is None or self.last_result_df.empty:
            messagebox.showwarning("Предупреждение", "Нет данных для сохранения.")
            return

        path = filedialog.asksaveasfilename(
            title="Сохранить отчёт",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not path:
            return

        try:
            self.last_result_df.to_csv(path, index=False, encoding="utf-8-sig")
            self.status_var.set(f"CSV сохранён: {os.path.basename(path)}")
            messagebox.showinfo("Готово", "Отчёт успешно сохранён.")
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = ForestAnalyzerApp(root)
    root.mainloop()