from conn.conn import Conn
import pandas as pd
import numpy as np
from matplotlib.ticker import FuncFormatter

from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import textwrap

from io import BytesIO
import base64
from typing import Callable

from dotenv import load_dotenv

import re

import os

load_dotenv()

OBJ_DOH = int(os.getenv("INV_INACT_LIMIT"))
OBJ_GEN = int(os.getenv("OBJ_GEN"))
OBJ_GEN_2 = int(os.getenv("OBJ_GEN_2"))

TRX_STEP = int(os.getenv("TRX_STEP"))


class Query:
    def __init__(self):
        self.conn = Conn()

    def get_data(self, params=(), **kwargs) -> pd.DataFrame:
        data = pd.read_sql_query(
            (
                self.query
                if not kwargs.setdefault("query", None)
                else kwargs.setdefault("query", None)
            ),
            self.conn.conn,
            dtype=(
                self.query_args["dtype"]
                if not kwargs.setdefault("dtype", None)
                else kwargs["dtype"]
            ),
            parse_dates=self.query_args.setdefault("parse_dates", None),
            params=params if len(params) > 0 else None,
        )
        if kwargs.setdefault("keep_open", False):
            return data

        self.conn.close()
        return data

    def gen_graph(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        title: str,
        rotate_xticks: bool = False,
        horizontal: bool = True,
        top_n: int | None = None,
        sort_desc: bool = True,
        label_wrap: int = 28,  # 👈 ancho para envolver texto
        y_label_fontsize: int = 9,  # 👈 tamaño etiquetas
        show_values: bool = True,
        value_fmt: str = "auto",
        value_prefix: str = "",
    ) -> str:
        """
        Genera gráfico de barras para incrustar en HTML/PDF (base64).

        Recomendado para categorías largas: horizontal=True.
        - x_col: categórica
        - y_col: numérica
        """

        df_plot = df[[x_col, y_col]].copy()
        df_plot = df_plot.dropna(subset=[x_col, y_col])
        df_plot[y_col] = pd.to_numeric(df_plot[y_col], errors="coerce")
        df_plot = df_plot.dropna(subset=[y_col])

        if sort_desc:
            df_plot = df_plot.sort_values(y_col, ascending=False)

        if top_n is not None:
            df_plot = df_plot.head(top_n)

        # Wrap etiquetas (esto evita que el plot se quede sin espacio)
        labels = (
            df_plot[x_col].astype(str).map(lambda s: textwrap.fill(s, width=label_wrap))
        )

        n = len(df_plot)
        fig_h = max(6, 0.35 * n)  # 0.35 pulgadas por barra (ajústalo a gusto)
        fig, ax = plt.subplots(figsize=(8, fig_h))

        def _format_value(v: float) -> str:
            if value_fmt == "plain":
                return f"{value_prefix}{v:,.0f}"
            if value_fmt == "millions":
                return f"{value_prefix}{v/1_000_000:,.1f}m"
            if value_fmt == "thousands":
                return f"{value_prefix}{v/1_000:,.0f}k"

            # auto
            av = abs(v)
            if av >= 1_000_000:
                return f"{value_prefix}{v/1_000_000:,.1f}m"
            if av >= 1_000:
                return f"{value_prefix}{v/1_000:,.0f}k"
            return f"{value_prefix}{v:,.0f}"

        if horizontal:
            bars = ax.barh(labels, df_plot[y_col].values)
            ax.invert_yaxis()
            ax.set_xlabel(y_col)
            ax.set_ylabel(x_col)
            ax.tick_params(axis="y", labelsize=y_label_fontsize)

            # Ajuste clave: deja más espacio al área de barras
            fig.subplots_adjust(left=0.38, right=0.98, top=0.90, bottom=0.12)

            # Estética limpia
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x" if horizontal else "y", linestyle="--", alpha=0.3)

            if show_values:
                vals = df_plot[y_col].values
                lbls = [_format_value(float(v)) for v in vals]

                # Leave room on the right so labels don't get cut off
                ax.margins(x=0.12)

                # Matplotlib >= 3.4
                try:
                    ax.bar_label(bars, labels=lbls, padding=3, fontsize=9)
                except Exception:
                    # Fallback for older matplotlib
                    for i, v in enumerate(vals):
                        ax.text(
                            float(v), i, lbls[i], va="center", ha="left", fontsize=9
                        )

        else:
            bars = ax.bar(df_plot[x_col].astype(str), df_plot[y_col].values)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            if rotate_xticks:
                ax.tick_params(axis="x", labelrotation=90)

            if show_values:
                vals = df_plot[y_col].values
                lbls = [_format_value(float(v)) for v in vals]
                ax.margins(y=0.12)
                try:
                    ax.bar_label(bars, labels=lbls, padding=3, fontsize=9)
                except Exception:
                    for i, v in enumerate(vals):
                        ax.text(
                            i, float(v), lbls[i], va="bottom", ha="center", fontsize=9
                        )

            # Estética limpia
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x" if horizontal else "y", linestyle="--", alpha=0.3)

        buffer = BytesIO()
        plt.savefig(
            buffer,
            format="png",
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.2,
        )
        plt.close(fig)

        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    def gen_diverging_graph(
        self,
        df: pd.DataFrame,
        cat_col: str,
        val_col: str,
        title: str,
        sort_col: str | None = None,
        label_col: str | None = None,
        ascending: bool = False,
        wrap: int = 22,
        top_n: int | None = None,
    ) -> str:
        """
        Diverging bar chart:
        - val_col -> longitud de barra
        - sort_col -> columna para ordenar (si None usa val_col)
        - label_col -> columna para texto (si None usa val_col)
        """

        dfp = df.copy()

        dfp[val_col] = pd.to_numeric(dfp[val_col], errors="coerce")
        dfp = dfp.dropna(subset=[val_col])

        if sort_col is None:
            sort_col = val_col

        dfp = dfp.sort_values(sort_col, ascending=ascending)

        if top_n:
            dfp = dfp.head(top_n)

        labels = dfp[cat_col].astype(str).map(lambda s: textwrap.fill(s, width=wrap))
        values = dfp[val_col].values

        n = len(dfp)
        fig_h = max(5, 0.35 * n)
        fig, ax = plt.subplots(figsize=(10, fig_h))

        colors = ["#C46A4E" if v < 0 else "#4E9A85" for v in values]

        bars = ax.barh(labels, values, color=colors)
        ax.axvline(0, linewidth=1)

        ax.set_title(title)
        ax.set_xlabel(val_col)
        ax.set_ylabel(cat_col)
        ax.invert_yaxis()

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.25)

        # -------- TEXT LABELS --------
        if label_col is None:
            label_values = dfp[val_col].values
        else:
            label_values = dfp[label_col].values

        ax.margins(x=0.12)

        for rect, v, lbl in zip(bars, values, label_values):
            y = rect.get_y() + rect.get_height() / 2

            text_value = (
                f"{lbl:.1%}"
                if isinstance(lbl, float) and abs(lbl) < 1
                else f"{lbl:,.0f}" if isinstance(lbl, (int, float)) else str(lbl)
            )

            if v >= 0:
                ax.text(v, y, f"  {text_value}", va="center", ha="left", fontsize=9)
            else:
                ax.text(v, y, f"{text_value}  ", va="center", ha="right", fontsize=9)

        plt.tight_layout()

        buffer = BytesIO()
        plt.savefig(buffer, format="png", dpi=200, bbox_inches="tight", pad_inches=0.2)
        plt.close(fig)

        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    def gen_area_yoy_daily(
        self,
        df: pd.DataFrame,
        day_col: str,
        ea_col: str,
        aa_col: str,
        title: str = "Venta diaria (EA vs AA)",
        subtitle: str | None = None,
        currency_prefix: str = "$",
        week_size: int = 7,
        as_of_day: int | None = None,
        show_week_growth: bool = True,
        show_ytd_growth: bool = True,
    ) -> str:
        """
        Area chart YoY (día a día, NO acumulado) para un mes:

        - Serie EA (este año) en verde.
          Para días futuros (aún no ocurridos) puedes pasar NaN. NaN se interpreta como "sin dato" y NO se dibuja.
        - Serie AA (año anterior) en rojo. Puede venir completa (todo el mes).
        - Líneas verticales cada `week_size` días: 7, 14, 21, ...
        - Etiqueta de crecimiento semanal (%) por semana, calculada SOLO con los días corridos (<= as_of_day) dentro de esa semana.
        - Crecimiento MTD (debajo del título) calculado SOLO con los días corridos (<= as_of_day),
          pero comparado contra AA en esos mismos días.

        Devuelve PNG base64 para incrustar en HTML/PDF.
        """

        dfp = df[[day_col, ea_col, aa_col]].copy()
        dfp = dfp.dropna(subset=[day_col])

        dfp[day_col] = pd.to_numeric(dfp[day_col], errors="coerce")
        dfp = dfp.dropna(subset=[day_col])
        dfp[day_col] = dfp[day_col].astype(int)
        dfp = dfp.sort_values(day_col)

        ea_raw = pd.to_numeric(
            dfp[ea_col], errors="coerce"
        )  # EA puede tener NaN en días futuros
        aa_raw = pd.to_numeric(dfp[aa_col], errors="coerce").fillna(
            0
        )  # AA idealmente completa

        x = dfp[day_col].to_numpy()
        ea = ea_raw.to_numpy(dtype=float)
        aa = aa_raw.to_numpy(dtype=float)

        ea_has = np.isfinite(ea)

        # --- MTD cutoff (días corridos) ---
        # If your dataframe includes future days with EA=0 (common when COALESCE is used),
        # we must NOT include them in MTD growth or weekly growth labels.
        if as_of_day is None:
            # Use "día vencido" convention by default (yesterday). Clamp to at least 1.
            as_of_day = max(datetime.now().day - 1, 1)

        mtd_mask = x <= int(as_of_day)

        # For plotting EA, hide future days so the green area does not draw a flat line at 0.
        ea_plot = ea.copy()
        ea_plot[~mtd_mask] = np.nan

        # Availability for calculations: only days <= as_of_day
        ea_has = np.isfinite(ea_plot)

        # --- MTD growth (solo días corridos <= as_of_day) ---
        ytd_growth = np.nan
        if show_ytd_growth and np.any(mtd_mask):
            sum_ea = float(np.nansum(ea_plot[mtd_mask]))
            sum_aa = float(np.nansum(aa[mtd_mask]))
            ytd_growth = (sum_ea / sum_aa - 1.0) if sum_aa > 0 else np.nan

        # --- Figure (compact for reserved space) ---
        fig, ax = plt.subplots(figsize=(10.5, 3.2))

        # AA full month (rojo)
        ax.fill_between(x, aa, alpha=0.30, color="#e15759")
        ax.plot(x, aa, color="#e15759", linewidth=1.2)

        # EA only where available (verde)
        ax.fill_between(
            x, ea_plot, where=ea_has, alpha=0.30, color="#59a14f", interpolate=True
        )
        ax.plot(x, np.where(ea_has, ea_plot, np.nan), color="#59a14f", linewidth=1.2)

        # ---- Figure-level header (keeps axes tall and avoids text collisions) ----
        if show_ytd_growth and np.isfinite(ytd_growth):
            fig.text(
                0.985,
                0.975,
                f"Crecimiento MTD: {ytd_growth*100:.1f}%",
                ha="right",
                va="top",
                fontsize=10,
                fontweight="bold",
                color=("#16a34a" if ytd_growth >= 0 else "#dc2626"),
            )

        fig.text(
            0.08,
            0.960,
            title,
            ha="left",
            va="top",
            fontsize=12,
            fontweight="bold",
            color="#111827",
        )

        if subtitle:
            fig.text(
                0.08,
                0.895,
                subtitle,
                ha="left",
                va="top",
                fontsize=9,
                color="#6b7280",
            )

        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{currency_prefix}{v:,.0f}")
        )
        ax.set_xlabel("")
        ax.set_ylabel("")

        x_min = int(np.min(x)) if len(x) else 1
        x_max = int(np.max(x)) if len(x) else 1
        ax.set_xlim(x_min, x_max)

        # Week separators
        for vline in range(week_size, x_max + 1, week_size):
            ax.axvline(vline, linestyle="--", linewidth=0.8, alpha=0.25)

        # Weekly growth labels (only EA-available days)
        if show_week_growth:
            y_top = float(
                np.nanmax(
                    [np.nanmax(ea_plot) if np.any(ea_has) else 0.0, np.max(aa), 1.0]
                )
            )

            start = 1
            while start <= x_max:
                end = min(start + week_size - 1, x_max)
                mask_week = (x >= start) & (x <= end)
                mask_week_ea = mask_week & mtd_mask

                if np.any(mask_week_ea):
                    w_ea = float(np.nansum(ea_plot[mask_week_ea]))
                    w_aa = float(np.sum(aa[mask_week_ea]))
                    if w_aa > 0:
                        w_g = w_ea / w_aa - 1.0
                        txt = f"{w_g*100:.1f}%"
                        col = "#16a34a" if w_g >= 0 else "#dc2626"
                    else:
                        txt, col = "—", "#6b7280"
                else:
                    txt, col = "—", "#6b7280"

                mid = (start + end) / 2.0
                ax.text(
                    mid,
                    y_top * 0.97,
                    txt,
                    ha="center",
                    va="top",
                    fontsize=9,
                    fontweight="bold",
                    color=col,
                )
                start += week_size

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.15)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        # X ticks: show all days compactly (you can later reduce ticks if you want)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(d)) for d in x], rotation=60)

        # Layout tuned for small "area-box" in PDF (keeps axes tall and readable)
        fig.subplots_adjust(left=0.08, right=0.985, top=0.80, bottom=0.28)

        buffer = BytesIO()
        plt.savefig(buffer, format="png", dpi=200, pad_inches=0.08)
        plt.close(fig)

        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    def gen_heatmap_table(
        self,
        df: pd.DataFrame,
        row_col: str,
        col_col: str,
        color_col: str,
        title: str | None = None,
        text_col: str | None = None,
        text_specs: list[dict] | None = None,
        aggfunc: str | Callable = "sum",
        fill_value: float | int | None = 0,
        add_totals: bool = False,
        totals_label: str = "Total",
        cmap: str = "RdYlGn_r",
        center: float | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        use_percentile_scale: bool = True,
        pct_low: float = 5.0,
        pct_high: float = 95.0,
        show_colorbar: bool = False,
        currency_prefix: str = "$",
        text_fmt: str = "auto",
        text_prefix: str = "",
        text_fontsize: int = 9,
        tick_fontsize: int = 9,
        x_rotation: int = 0,
        y_rotation: int = 0,
        grid_color: str = "#ffffff",
        grid_lw: float = 1.0,
        cell_aspect: float = 0.55,
        header_pad_top: float = 0.92,
    ) -> str:
        """
        Heatmap (tabla de calor) para incrustar en HTML/PDF (base64).

        Permite:
        1) Representar valores según filas y columnas (pivot)
        2) Escribir valores (text_col o color_col) dentro de cada celda
        3) Usar valores (color_col) para la escala de color

        Parámetros clave:
        - row_col / col_col: dimensiones
        - color_col: valor numérico que define el color
        - text_col: valor a mostrar como texto (si None, muestra color_col)
        - center: si no es None, usa escala divergente centrada en `center`
        """

        from matplotlib import colors

        if df is None or df.empty:
            # Devuelve una imagen "vacía" con mensaje
            fig, ax = plt.subplots(figsize=(8, 2.2))
            ax.axis("off")
            ax.text(0.5, 0.5, "Sin datos", ha="center", va="center", fontsize=12)
            buffer = BytesIO()
            plt.savefig(
                buffer, format="png", dpi=200, bbox_inches="tight", pad_inches=0.2
            )
            plt.close(fig)
            buffer.seek(0)
            return base64.b64encode(buffer.read()).decode("utf-8")

        dfx = df.copy()

        # Asegura numérico para el color
        dfx[color_col] = pd.to_numeric(dfx[color_col], errors="coerce")

        # print(df)  # Debug print removed

        # Pivot para color
        pv_color = pd.pivot_table(
            dfx,
            index=row_col,
            columns=col_col,
            values=color_col,
            aggfunc=aggfunc,
        )

        # Pivot para texto (opcional)
        # - Backwards compatible: if text_specs is None, uses text_col (or color_col).
        # - If text_specs is provided: renders multiple values per cell.
        pv_texts: list[dict] = []

        if text_specs is not None and len(text_specs) > 0:
            for spec in text_specs:
                col = spec.get("col")
                if not col:
                    continue

                spec_agg = spec.get("aggfunc", aggfunc)
                spec_label = spec.get("label")
                spec_fmt = spec.get("fmt", text_fmt)
                spec_prefix = spec.get("prefix", text_prefix)

                # Keep as numeric where possible
                dfx[col] = pd.to_numeric(dfx[col], errors="ignore")

                pv = pd.pivot_table(
                    dfx,
                    index=row_col,
                    columns=col_col,
                    values=col,
                    aggfunc=spec_agg,
                )

                pv_texts.append(
                    {
                        "label": spec_label,
                        "fmt": spec_fmt,
                        "prefix": spec_prefix,
                        "pivot": pv,
                    }
                )

            pv_text = pv_texts[0]["pivot"].copy() if len(pv_texts) > 0 else pv_color.copy()

        else:
            if text_col is None:
                pv_text = pv_color.copy()
            else:
                dfx[text_col] = pd.to_numeric(dfx[text_col], errors="ignore")
                pv_text = pd.pivot_table(
                    dfx,
                    index=row_col,
                    columns=col_col,
                    values=text_col,
                    aggfunc=aggfunc,
                )

            pv_texts = [
                {
                    "label": None,
                    "fmt": text_fmt,
                    "prefix": text_prefix,
                    "pivot": pv_text,
                }
            ]

        # Rellena NAs
        if fill_value is not None:
            pv_color = pv_color.fillna(fill_value)
        # El texto NO siempre debe ser 0: si el usuario quiere celdas en blanco,
        # dejamos NaN y renderizamos como "".

        # Orden estable (por valores naturales si existen)
        try:
            pv_color = pv_color.sort_index()
            pv_text = pv_text.reindex(index=pv_color.index, columns=pv_color.columns)
            for t in pv_texts:
                t["pivot"] = t["pivot"].reindex(index=pv_color.index, columns=pv_color.columns)
        except Exception:
            pass

        # --- Weekday ordering (Monday -> Sunday) ---
        # Note: Postgres TO_CHAR(date,'Day') pads with trailing spaces, so we normalize.
        weekday_order = [
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"
        ]

        def _norm_day(x: object) -> str:
            s = str(x).strip()
            # Title-case for safety (e.g. 'monday' -> 'Monday')
            s = s.title()
            return s

        # Normalize current columns
        norm_cols = [_norm_day(c) for c in pv_color.columns]

        # If all normalized columns are weekdays, rename + reorder
        if set(norm_cols).issubset(set(weekday_order)):
            col_rename = {old: new for old, new in zip(list(pv_color.columns), norm_cols)}
            pv_color = pv_color.rename(columns=col_rename)
            pv_text = pv_text.rename(columns=col_rename)
            # Apply the same weekday renaming to every text pivot (text_specs)
            for t in pv_texts:
                t["pivot"] = t["pivot"].rename(columns=col_rename)

            # IMPORTANT: normalize the original df values too (Postgres TO_CHAR('Day') pads with spaces).
            # Otherwise totals computed from dfx will have indexes like 'Friday   ' that won't match
            # the normalized pivot columns ('Friday'), producing NaNs in totals.
            try:
                dfx[col_col] = dfx[col_col].map(_norm_day)
            except Exception:
                dfx[col_col] = dfx[col_col].astype(str).map(_norm_day)

            ordered_cols = [d for d in weekday_order if d in pv_color.columns]
            pv_color = pv_color.reindex(columns=ordered_cols)
            pv_text = pv_text.reindex(columns=ordered_cols)
            # Reindex all text pivots too
            for t in pv_texts:
                t["pivot"] = t["pivot"].reindex(columns=ordered_cols)

        # --- Optional totals (row/column) ---
        # We add totals for display, but we DO NOT use them for color scaling.
        # Totals cells are masked (NaN) so they render in a neutral gray and don't affect normalization.
        pv_color_plot = pv_color
        if add_totals:
            # Ensure pivot cells are numeric
            pv_color_num = pv_color.apply(pd.to_numeric, errors="coerce")

            # Compute totals ALWAYS as SUM of pivoted values
            # (independent of aggfunc used for the heatmap cells)
            row_tot = pv_color_num.sum(axis=1)
            col_tot = pv_color_num.sum(axis=0)
            grand_tot = float(pv_color_num.to_numpy(dtype=float).sum())

            # Append totals to color + ALL text pivots
            pv_color = pv_color_num.copy()

            for t in pv_texts:
                pv_t = t["pivot"].reindex(index=pv_color.index, columns=pv_color.columns)
                pv_t_num = pv_t.apply(pd.to_numeric, errors="coerce")

                t_row = pv_t_num.sum(axis=1)
                t_col = pv_t_num.sum(axis=0)
                t_grand = float(pv_t_num.to_numpy(dtype=float).sum())

                pv_t_num[totals_label] = t_row.values
                pv_t_num.loc[totals_label] = list(t_col.values) + [t_grand]
                t["pivot"] = pv_t_num

            # Keep pv_text for backwards compatibility as the first text pivot
            pv_text = pv_texts[0]["pivot"].copy() if len(pv_texts) > 0 else pv_color.copy()

            pv_color[totals_label] = row_tot.values
            pv_color.loc[totals_label] = list(col_tot.values) + [float(grand_tot)]

            # Create plotting matrix with totals masked
            pv_color_plot = pv_color.copy()
            pv_color_plot[totals_label] = np.nan
            pv_color_plot.loc[totals_label] = np.nan

        data = pv_color_plot.to_numpy(dtype=float)

        # If totals were added and weekday ordering applied, keep totals column at the far right.
        if add_totals and totals_label in pv_color.columns:
            cols = [c for c in pv_color.columns if c != totals_label] + [totals_label]
            idx = [i for i in pv_color.index if i != totals_label] + [totals_label]
            pv_color = pv_color.reindex(index=idx, columns=cols)
            pv_text = pv_text.reindex(index=idx, columns=cols)
            for t in pv_texts:
                t["pivot"] = t["pivot"].reindex(index=idx, columns=cols)
            pv_color_plot = pv_color_plot.reindex(index=idx, columns=cols)
            data = pv_color_plot.to_numpy(dtype=float)

        n_rows, n_cols = pv_color.shape
        # Tamaño dinámico: aún más ancho horizontal para mejor legibilidad
        fig_w = max(11.0, 1.45 * n_cols)
        fig_h = max(3.5, cell_aspect * n_rows)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        # Normalización (por percentiles para evitar que outliers aplasten la escala)
        finite = data[np.isfinite(data)]

        def _minmax_from_percentiles() -> tuple[float, float]:
            if finite.size == 0:
                return 0.0, 1.0
            lo = float(np.nanpercentile(finite, pct_low))
            hi = float(np.nanpercentile(finite, pct_high))
            # Fallback si colapsan percentiles
            if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
                lo = float(np.nanmin(finite))
                hi = float(np.nanmax(finite))
                if lo == hi:
                    hi = lo + 1.0
            return lo, hi

        if center is not None:
            # Divergente
            if vmin is None and vmax is None and use_percentile_scale:
                vmin_, vmax_ = _minmax_from_percentiles()
            else:
                vmin_ = float(np.nanmin(finite)) if vmin is None else float(vmin)
                vmax_ = float(np.nanmax(finite)) if vmax is None else float(vmax)
                if not np.isfinite(vmin_) or not np.isfinite(vmax_) or vmin_ == vmax_:
                    vmin_, vmax_ = (0.0, 1.0) if finite.size == 0 else (float(np.nanmin(finite)), float(np.nanmax(finite)) + 1.0)

            c = float(center)
            # Garantiza vmin_ < center < vmax_ para TwoSlopeNorm
            if not (vmin_ < c < vmax_):
                span = max(abs(vmax_ - c), abs(c - vmin_), 1e-9)
                vmin_ = min(vmin_, c - span)
                vmax_ = max(vmax_, c + span)

            norm = colors.TwoSlopeNorm(vmin=vmin_, vcenter=c, vmax=vmax_)
        else:
            # Secuencial
            if vmin is None and vmax is None and use_percentile_scale:
                vmin_, vmax_ = _minmax_from_percentiles()
            else:
                vmin_ = float(np.nanmin(finite)) if vmin is None else float(vmin)
                vmax_ = float(np.nanmax(finite)) if vmax is None else float(vmax)
                if not np.isfinite(vmin_) or not np.isfinite(vmax_) or vmin_ == vmax_:
                    vmin_, vmax_ = (0.0, 1.0) if finite.size == 0 else (float(np.nanmin(finite)), float(np.nanmax(finite)) + 1.0)

            norm = colors.Normalize(vmin=vmin_, vmax=vmax_)

        # Mask NaNs (used for totals when add_totals=True) and paint them in a neutral gray
        cmap_obj = plt.get_cmap(cmap).copy()
        try:
            cmap_obj.set_bad("#f3f4f6")
        except Exception:
            pass
        data_m = np.ma.masked_invalid(data)
        im = ax.imshow(data_m, cmap=cmap_obj, norm=norm, aspect="auto")

        # Ticks / labels
        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))

        ax.set_xticklabels([str(c) for c in pv_color.columns], fontsize=tick_fontsize)
        ax.set_yticklabels([str(r) for r in pv_color.index], fontsize=tick_fontsize)

        ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
        plt.setp(ax.get_xticklabels(), rotation=x_rotation, ha="center")
        plt.setp(ax.get_yticklabels(), rotation=y_rotation)

        # Grid estilo tabla
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color=grid_color, linestyle="-", linewidth=grid_lw)
        ax.tick_params(which="minor", bottom=False, left=False)

        # Formateo de texto
        def _fmt(v) -> str:
            return _fmt_with(v, fmt=text_fmt, prefix=text_prefix)

        def _fmt_with(v, fmt: str, prefix: str) -> str:
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                return ""

            # Permite strings (ej: ya viene "0.02M")
            if isinstance(v, str):
                return v

            # Numéricos
            try:
                vv = float(v)
            except Exception:
                return str(v)

            if fmt == "percent":
                return f"{prefix}{vv*100:.1f}%"

            if fmt == "plain":
                return f"{prefix}{vv:,.0f}"

            if fmt == "currency":
                return f"{currency_prefix}{vv:,.0f}"

            if fmt == "millions":
                return f"{currency_prefix}{vv/1_000_000:,.2f}M"

            if fmt == "thousands":
                return f"{currency_prefix}{vv/1_000:,.0f}K"

            # auto
            av = abs(vv)
            if av >= 1_000_000:
                return f"{currency_prefix}{vv/1_000_000:,.2f}M"
            if av >= 1_000:
                return f"{currency_prefix}{vv/1_000:,.0f}K"
            return f"{currency_prefix}{vv:,.0f}"

        # Anotar celdas
        # Elegimos color de texto por luminancia del color de fondo
        cm = plt.get_cmap(cmap)
        for i in range(n_rows):
            for j in range(n_cols):
                val_color = data[i, j]
                # Build multi-line text from all text pivots
                lines: list[str] = []
                for t in pv_texts:
                    pv_t = t["pivot"]
                    v = pv_t.iloc[i, j] if (i < pv_t.shape[0] and j < pv_t.shape[1]) else np.nan

                    s = _fmt_with(v, fmt=t.get("fmt", text_fmt), prefix=t.get("prefix", text_prefix))
                    if s == "":
                        continue

                    lbl = t.get("label")
                    if lbl:
                        lines.append(f"{lbl}: {s}")
                    else:
                        lines.append(s)

                label = "\n".join(lines)

                # Si el texto viene vacío, no imprimimos
                if label == "":
                    continue

                is_total_cell = add_totals and (
                    (totals_label in pv_color.index and i == (n_rows - 1))
                    or (totals_label in pv_color.columns and j == (n_cols - 1))
                )

                if is_total_cell:
                    txt_color = "#111827"
                    fw = "bold"
                else:
                    rgba = cm(norm(val_color))
                    # luminancia aproximada
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    txt_color = "#111827" if lum > 0.62 else "#ffffff"
                    fw = "bold" if text_fontsize >= 9 else "normal"

                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=text_fontsize,
                    fontweight=fw,
                    color=txt_color,
                    linespacing=1.15,
                )

        # Título
        if title:
            fig.text(
                0.02,
                header_pad_top,
                title,
                ha="left",
                va="top",
                fontsize=12,
                fontweight="bold",
                color="#111827",
            )

        # Colorbar (opcional)
        if show_colorbar:
            cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
            cbar.ax.tick_params(labelsize=8)

        # Limpieza estética
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Ajuste layout: deja espacio arriba para header y evita cortes
        fig.subplots_adjust(left=0.10, right=0.99, top=0.86, bottom=0.06)

        buffer = BytesIO()
        plt.savefig(buffer, format="png", dpi=200, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)

        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")


class AdminInsightGen(Query):
    def __init__(self, **kwargs):
        super().__init__()
        self.query_args = {
            "dtype": {"agno": str, "mes": str},
        }
        self.info = {}
        self.query = """WITH base AS (
            SELECT
                EXTRACT(YEAR FROM v.fecha) agno,
                EXTRACT(MONTH FROM v.fecha) mes,
                v.id_co co_id,
                v.dscrp_co co_dscrp,
                v.dscrp_linea1 linea1,
                v.dscrp_linea3 linea3,
                SUM(v.venta) venta,
                SUM(v.cant) cantidad,
                SUM(v.rentabilidad) rentabilidad
            FROM venta_item_nao v
            WHERE v.lapso_doc IN (
                CONCAT(EXTRACT(YEAR FROM CURRENT_DATE), RIGHT(CONCAT('0', EXTRACT(MONTH FROM CURRENT_DATE)), 2)),
                CONCAT(EXTRACT(YEAR FROM CURRENT_DATE) - 1, RIGHT(CONCAT('0', EXTRACT(MONTH FROM CURRENT_DATE)), 2))
                ) AND (EXTRACT(DAY FROM fecha) < EXTRACT(DAY FROM CURRENT_DATE))
            GROUP BY 1,2,3,4,5,6
        ), joined AS (
            SELECT
                b1.agno::text agno,
                b1.mes::text mes,
                b1.co_id,
                b1.co_dscrp,

                cnao.categoria,

                b1.linea1,
                b1.linea3,

                b1.venta venta_ea, b1.cantidad und_ea, b1.rentabilidad rentab_ea,

                b2.venta venta_aa, b2.cantidad und_aa, b2.rentabilidad rentab_aa,

                (b1.venta - b2.venta) crecimiento_valor,
                (b1.venta - b2.venta) / NULLIF(b2.venta, 0) crecimiento_pp_valor,

                (b1.cantidad - b2.cantidad) crecimiento_unidades,
                (b1.cantidad - b2.cantidad) / NULLIF(b2.cantidad, 0) crecimiento_pp_und


            FROM base b1
            LEFT JOIN base b2 ON b1.agno = (b2.agno + 1) AND b1.mes = b2.mes AND b1.co_id = b2.co_id AND b1.linea3 = b2.linea3
            LEFT JOIN categorias_nao cnao ON cnao.linea = TRIM(b1.linea1)
            WHERE b1.agno = EXTRACT(YEAR FROM CURRENT_DATE)
        )
        SELECT * FROM joined"""
        self.query_2 = """
            WITH base AS (
                SELECT
                    EXTRACT(YEAR FROM v.fecha) agno,
                    EXTRACT(MONTH FROM v.fecha) mes,
                    v.id_co co_id,
                    v.dscrp_co co_dscrp,
                    v.dscrp_linea1 linea1,
                    v.dscrp_linea3 linea3,
                    SUM(v.venta) venta,
                    SUM(v.cant) cantidad,
                    SUM(v.rentabilidad) rentabilidad
                FROM venta_item_nao v
                WHERE v.lapso_doc IN (
                    CONCAT(EXTRACT(YEAR FROM CURRENT_DATE), RIGHT(CONCAT('0', EXTRACT(MONTH FROM CURRENT_DATE)), 2)),
                    CONCAT(EXTRACT(YEAR FROM CURRENT_DATE) - 1, RIGHT(CONCAT('0', EXTRACT(MONTH FROM CURRENT_DATE)), 2))
                    ) AND (EXTRACT(DAY FROM fecha) > EXTRACT(DAY FROM CURRENT_DATE))
                GROUP BY 1,2,3,4,5,6
            ), joined AS (
                SELECT
                    b1.agno::text agno,
                    b1.mes::text mes,
                    b1.co_id,
                    b1.co_dscrp,

                    cnao.categoria,

                    b1.linea1,
                    b1.linea3,

                    b1.venta venta_ea, b1.cantidad und_ea, b1.rentabilidad rentab_ea,

                    b2.venta venta_aa, b2.cantidad und_aa, b2.rentabilidad rentab_aa,

                    (b1.venta - b2.venta) crecimiento_valor,
                    (b1.venta - b2.venta) / NULLIF(b2.venta, 0) crecimiento_pp_valor,

                    (b1.cantidad - b2.cantidad) crecimiento_unidades,
                    (b1.cantidad - b2.cantidad) / NULLIF(b2.cantidad, 0) crecimiento_pp_und


                FROM base b1
                LEFT JOIN base b2 ON b1.agno = (b2.agno + 1) AND b1.mes = b2.mes AND b1.co_id = b2.co_id AND b1.linea3 = b2.linea3
                LEFT JOIN categorias_nao cnao ON cnao.linea = TRIM(b1.linea1)
                WHERE b1.agno = EXTRACT(YEAR FROM CURRENT_DATE) -1
            )
            SELECT * FROM joined;
        """

        self.data = self.get_data(keep_open=True)
        self.data_2 = self.get_data(query=self.query_2)

        self.kpis = self.gen_kpis()
        self.kpis_2 = self.gen_kpis(df=self.data_2)

    def gen_kpis(self, df: pd.DataFrame = None):
        """
        Genera KPIS a reportar
        """
        my_df = self.data if type(df) == type(None) else df

        # Crecimiento general
        general_df = (
            my_df.loc[my_df["categoria"].notna() & (my_df["categoria"] != "OTROS")]
            .assign(
                venta_ea=lambda d: pd.to_numeric(d["venta_ea"], errors="coerce").fillna(
                    0
                ),
                venta_aa=lambda d: pd.to_numeric(d["venta_aa"], errors="coerce").fillna(
                    0
                ),
            )
            .groupby("co_id", as_index=False)
            .agg(
                venta_actual=("venta_ea", "sum"),
                venta_base=("venta_aa", "sum"),
            )
            .assign(
                crecimiento=lambda x: x["venta_actual"] - x["venta_base"],
                crec_pp=lambda x: pd.to_numeric(
                    x["crecimiento"] / x["venta_base"].replace(0, pd.NA),
                    errors="coerce",
                ),
                rank_crec=lambda x: x["crec_pp"]
                .rank(method="dense", ascending=False, na_option="bottom")
                .astype("Int64"),
                rank_venta=lambda x: x["venta_actual"]
                .rank(method="dense", ascending=False)
                .astype("Int64"),
                aporte_crec=lambda x: x["crecimiento"]
                / (x["crecimiento"].sum() if x["crecimiento"].sum() != 0 else pd.NA),
            )
        ).reset_index()

        # Crecimiento categorias
        categorias_df = (
            my_df[~(my_df["categoria"] == "OTROS")]
            .groupby(["categoria", "co_id"])
            .agg(
                venta_actual=("venta_ea", "sum"),
                venta_base=("venta_aa", "sum"),
            )
            .assign(
                crecimiento=lambda x: x["venta_actual"] - x["venta_base"],
                crec_pp=lambda x: pd.to_numeric(
                    x["crecimiento"] / x["venta_base"].replace(0, pd.NA),
                    errors="coerce",
                ),
                rank_crec=lambda x: x.groupby("categoria")["crec_pp"]
                .rank(method="dense", ascending=False, na_option="bottom")
                .astype("Int64"),
                # rank_venta = lambda x: x["venta_actual"].rank(method="dense", ascending=False).astype(int)
            )
            .reset_index()
        )

        return {"general": general_df, "cats": categorias_df}

    def gen_insights(self, tienda: str) -> dict:
        """
        Insights sobre aporte a crecimiento en categorias
        """

        insights = {"ins": [], "acc": [], "cmpl": []}

        df = self.kpis["cats"]
        df = df[
            (df["co_id"] == tienda) & (~df["categoria"].str.contains("OTROS"))
        ].sort_values(("crecimiento"), ascending=False)

        df_2 = self.kpis_2["cats"]
        df_2 = df_2[
            (df_2["co_id"] == tienda) & (~df_2["categoria"].str.contains("OTROS"))
        ].sort_values(("crecimiento"), ascending=False)

        df = df.assign(
            dif_median_crec=lambda x: x["crec_pp"].median() - x["crec_pp"],
            aporte_crec=lambda x: x["crecimiento"] / x["crecimiento"].sum(),
            crec_acum=lambda x: x["crecimiento"].cumsum(),
            crec_acum_pp=lambda x: x["crec_acum"] / x["venta_base"].cumsum(),
            crec_sin_mi=lambda x: (
                (x["crecimiento"].sum() - x["crecimiento"])
                / (x["venta_base"].sum() - x["venta_base"])
            ),
            impacto_crec_pp=lambda x: (x["crecimiento"].sum() / x["venta_base"].sum())
            - (
                (x["crecimiento"].sum() - x["crecimiento"])
                / (x["venta_base"].sum() - x["venta_base"])
            ),
            grupo_crec=lambda x: np.select(
                [
                    x["crec_pp"].mul(100).ge(OBJ_GEN),
                    x["crec_pp"].mul(100).ge(OBJ_GEN_2),
                ],
                ["obj1", "obj2"],
                default="none",
            ),
        )

        df = df.sort_values(("aporte_crec"), ascending=False).assign()

        # Categorias de ayuda
        # Tomar categorias con impacto positivo en el crecimiento general
        # En el caso de haber categorias con crec_pp negativo y positivo, tomar unicamente las positivas
        # En el caso de tener solo categorias con crec_pp positivo, seleccionar las 3 mas grandes
        # En el caso de tener solo categorias con crec_pp negativo, seleccionar las 3 mas grandes y marcar resilencia

        insight_crecimiento = ""

        df_ayuda = df[df["impacto_crec_pp"] > 0]
        df_ayuda_crec_positivo = df_ayuda[df_ayuda["crec_pp"] > 0]

        if df_ayuda_crec_positivo.shape[0] > 0:  # Hay categorias positivas
            df_ayuda_only_pst = df_ayuda_crec_positivo.nlargest(3, "impacto_crec_pp")

            lrg = df_ayuda_only_pst.shape[0]

            impacto_positivo = round(
                (df_ayuda_only_pst["impacto_crec_pp"].sum() * 100), 2
            )
            insight_crecimiento = (
                ", ".join(df_ayuda_only_pst["categoria"].astype(str).str.strip())
                + f" {"aportan" if lrg > 1 else "aporta"} al crecimiento del negocio. {"Impactan" if lrg > 1 else "Impacta"} el crecimiento GENERAL en {impacto_positivo}%"
            )

        else:
            df_ayuda_mn_neg = df_ayuda.nlargest(3, "impacto_crec_pp")
            impacto_positivo = round(
                (df_ayuda_mn_neg["impacto_crec_pp"].sum() * 100), 2
            )

            insight_crecimiento = (
                ", ".join(df_ayuda_mn_neg["categoria"].astype(str).str.strip())
                + f" Categorias con mayor resilencia. Reducen el crecimiento a razon de {impacto_positivo}%"
            )

        insights["ins"].append(insight_crecimiento)

        # Categorias de contrapeso
        # Tomar categorias con impacto negativo en el crecimiento
        # En el caso de haber categorias con crec_pp negativo y positivo, tomar unicamente las negativas
        # En el caso de tener solo categorias con crec_pp positivo, seleccionar las 3 de mayor impacto negativo y marcar underperforming
        # En el caso de tener solo categorias con crec_pp negativo, seleccionar las 3 mas grandes

        insight_decrecimiento = ""

        df_contra = df[df["impacto_crec_pp"] < 0]
        df_contra_negs = df_contra[df_contra["crec_pp"] < 0]

        if df_contra_negs.shape[0] > 0:
            top = df_contra_negs.nsmallest(3, ("impacto_crec_pp"))

            largo = top.shape[0]
            impacto_negativo = round(top["impacto_crec_pp"].sum() * 100, 2)

            insight_decrecimiento = (
                ", ".join(top["categoria"].astype(str).str.strip())
                + f" {"restan" if largo > 0 else "resta"} al crecimiento. Impactan negativamente el crecimiento en {impacto_negativo}%"
            )

        insights["ins"].append(insight_decrecimiento)

        # Acciones sugeridas
        # Categorias
        # Principal a recuperar
        categoria = df.nsmallest(1, "impacto_crec_pp")
        cat_name = str(categoria["categoria"].iloc[0])
        is_cat_neg = categoria["crec_pp"].sum() <= 0

        impacto_crec = round(categoria["impacto_crec_pp"].sum() * 100, 2)

        venta_pendiente = df_2[df_2["categoria"] == cat_name]["venta_actual"].sum()

        insight_cat_principal = ""

        if is_cat_neg:  # Si la categoria esta negativa, el objetivo es cerrar el gap
            crec_pend = round(
                (categoria["crecimiento"].abs().sum() / venta_pendiente) * 100, 2
            )
            insight_cat_principal = f"{cat_name.strip()} es la principal a recuperar. Impacta en {impacto_crec}% el crecimiento. Para recuperar, debemos crecer el {crec_pend}% en los dias restantes."

        else:  # Si esta negativa, el objetivo es nivelar a las otras categorias
            crec_pen = round(
                (
                    (categoria["venta_base"].sum() * categoria["dif_median_crec"])
                    + (
                        (
                            categoria["crec_pp"].sum()
                            + categoria["dif_median_crec"].sum()
                        )
                        * venta_pendiente
                    )
                )
                / venta_pendiente
                * 100,
                2,
            )
            insight_cat_principal = f"{cat_name.strip()} es la principal a nivelar. Impacta en {impacto_crec}% el crecimiento. Para nivelar, debemos crecer el {crec_pen}% en los dias restantes."

        insights["acc"].append(insight_cat_principal)

        # Mas sencilla a recuperar
        categoria = df[df["crec_pp"] <= 0].nlargest(1, "crec_pp")
        cat_name = str(categoria["categoria"].iloc[0])

        venta_pendiente = df_2[df_2["categoria"] == cat_name]["venta_actual"].sum()
        impacto_crec = round(categoria["impacto_crec_pp"].sum() * 100, 2)

        if categoria.shape[0] > 0:  # Existen categorias negativas
            crec_pend = round(
                (categoria["crecimiento"].abs().sum() / venta_pendiente) * 100, 2
            )
            insight_cat_suave = f"{cat_name.strip()} es la mas facil de recuperar. Impacta {impacto_crec}% en el crecimiento. Debemos crecer el {crec_pend}% en los dias restantes."
        else:  # Todas son positivas, tomar la mas facil de recuperar
            pass

        insights["acc"].append(insight_cat_suave)

        # Daily insights, pendiente para la meta
        df_general = self.kpis["general"]

        crec_general = df_general[df_general["co_id"] == tienda]["crec_pp"].sum() * 100

        insight_cumplimiento = ""

        pend_obj_general = round(OBJ_GEN - crec_general, 2)
        pend_obj_secundario = round(OBJ_GEN_2 - crec_general, 2)

        if pend_obj_general > 0:  # No estamos cumpliendo

            obt_crec_pend = (
                lambda x: (
                    (x / 100) * (df_2["venta_actual"].sum() + df["venta_base"].sum())
                )
                - df["crecimiento"].sum()
            )

            crec_pend_obj1 = (
                obt_crec_pend(OBJ_GEN),
                round((obt_crec_pend(OBJ_GEN) / df_2["venta_actual"].sum() * 100), 2),
            )
            crec_pend_obj2 = (
                obt_crec_pend(OBJ_GEN_2),
                round((obt_crec_pend(OBJ_GEN_2) / df_2["venta_actual"].sum() * 100), 2),
            )

            if pend_obj_secundario > 0:
                insight_cumplimiento = f"NO ESTAMOS CUMPLIENDO. Estamos {pend_obj_general}% por debajo del objetivo general, y {pend_obj_secundario}% del objetivo minimo. Debemos crecer {crec_pend_obj1[1]}% para el objetivo #1, o {crec_pend_obj2[1]}% para el objetivo #2 en los dias restantes."
            else:
                insight_cumplimiento = f"Estamos cumpliendo unicamente el segundo objetivo. Estamos {pend_obj_general}% por debajo del objetivo #1. Debemos crecer {crec_pend_obj1[1]}% en los dias restantes para alcanzar el objetivo principal."

        else:
            insight_cumplimiento = f"Vamos cumpliendo! Estamos {pend_obj_general*-1}% Sobre el objetivo. Debemos seguir trabajando todas las categorias para garantizar el numero a final de mes."

        insights["cmpl"].append(insight_cumplimiento)
        # Categorias pendientes
        count_cats = (
            df.groupby(("grupo_crec")).agg(cats=("categoria", "count")).reset_index()
        )

        obj1_cats = int(
            count_cats.loc[count_cats["grupo_crec"] == "obj1", "cats"].sum()
        )
        obj2_cats = int(
            count_cats.loc[count_cats["grupo_crec"] == "obj2", "cats"].sum()
        )
        none_cats = int(
            count_cats.loc[count_cats["grupo_crec"] == "none", "cats"].sum()
        )

        insight_cmpl_cat = (
            "Estado del cumplimiento por categorias: (Grupos de categorias especificos, no grupos de medicion de cumplimiento)<br/>"
            f"→ Cumpliendo OBJETIVO #1: {obj1_cats}<br/>"
            f"→ Cumpliendo OBJETIVO #2: {obj2_cats}<br/>"
            f"→ NO CUMPLIENDO: {none_cats}"
        )
        insights["cmpl"].append(insight_cmpl_cat)

        return insights


class AdminInsightOpportunities(Query):
    def __init__(self):
        super().__init__()

        self.query_args = {
            "dtype": {},
        }

        self.info = {}

        self.query = """
        SELECT
            *
        FROM mv_oportunidades_cat_tienda_mes_v3 ops
        WHERE
        ops.lapso = concat(EXTRACT(YEAR FROM CURRENT_DATE)::text, RIGHT(CONCAT('0', EXTRACT(MONTH FROM CURRENT_DATE)),2), '01')::DATE
        """

        self.data = self.get_data()
        self.kpis = self.gen_kpis()

    def gen_kpis(self):
        """
        Docstring for gen_kpis

        :param self: Description
        Generar KPIS
        """
        general_oportunidad = (
            self.data.groupby(["tienda", "tienda_dscrp"], as_index=False)
            .agg(
                oportunidad=("opp_size", "sum"),
                fortaleza=("vendimos_mas", "sum"),
                venta_valor=("venta_mes_valor", "sum"),
            )
            .assign(
                opp_pp=(
                    lambda x: pd.to_numeric(
                        x["oportunidad"] / x["venta_valor"].replace(0, pd.NA)
                    )
                ),
                frt_pp=(
                    lambda x: pd.to_numeric(
                        x["fortaleza"] / x["venta_valor"].replace(0, pd.NA),
                        errors="coerce",
                    )
                ),
            )
        )

        categoria_oportunidad = (
            self.data.groupby(["tienda", "tienda_dscrp", "categoria"], as_index=False)
            .agg(
                oportunidad=("opp_size", "sum"),
                fortaleza=("vendimos_mas", "sum"),
                venta_valor=("venta_mes_valor", "sum"),
            )
            .assign(
                opp_pp=(
                    lambda x: (x["oportunidad"] / x["venta_valor"].replace(0, pd.NA))
                ),
                frt_pp=(
                    lambda x: (x["fortaleza"] / x["venta_valor"].replace(0, pd.NA))
                ),
            )
        )

        return {"general": general_oportunidad, "cats": categoria_oportunidad}


class AdminInsightDailySales(Query):
    def __init__(self):
        super().__init__()

        self.query_args = {"dtype": {}}
        self.info = {}
        self.query = """
                WITH base AS (
            SELECT
                EXTRACT(DAY FROM v.fecha) dia,
                EXTRACT(MONTH FROM v.fecha) mes,
                EXTRACT(YEAR FROM v.fecha) agno,
                v.id_co co_id,
                v.dscrp_co co_dscrp,
                cnao.categoria,
                v.dscrp_linea1 linea1,
                SUM(v.cant) cantidad,
                SUM(v.venta) venta,
                SUM(v.rentabilidad) rentabilidad
            FROM venta_item_nao v
            LEFT JOIN categorias_nao cnao ON cnao.linea = TRIM(v.dscrp_linea1)
            WHERE v.lapso_doc IN (
                    CONCAT(EXTRACT(YEAR FROM CURRENT_DATE), RIGHT(CONCAT('0', EXTRACT(MONTH FROM CURRENT_DATE)), 2)),
                    CONCAT(EXTRACT(YEAR FROM CURRENT_DATE)-1, RIGHT(CONCAT('0', EXTRACT(MONTH FROM CURRENT_DATE)), 2))
                )
            GROUP BY v.fecha, v.id_co, v.dscrp_co, cnao.categoria,v.dscrp_linea1),
joined AS (SELECT
            mes,
            dia,
            co_id,
            co_dscrp,
            categoria,
            COALESCE(SUM(CASE WHEN agno = EXTRACT(YEAR FROM CURRENT_DATE)::int THEN venta END), 0) AS venta_este_agno,
            COALESCE(SUM(CASE WHEN agno = EXTRACT(YEAR FROM CURRENT_DATE)::int - 1 THEN venta END), 0) AS venta_agno_anterior
        FROM base
        GROUP BY mes, dia, co_id, co_dscrp, categoria)
        SELECT * FROM joined
        """

        self.data = self.get_data()
        self.kpis = self.gen_kpis()

    def gen_kpis(self):
        """
        Docstring for gen_kpis

        :param self: Description
        """

        general = (
            self.data[~(self.data["categoria"] == "OTROS")]
            .groupby(["dia", "co_id", "co_dscrp"])
            .agg(
                venta_ea=("venta_este_agno", "sum"),
                venta_aa=("venta_agno_anterior", "sum"),
            )
            .reset_index()
        )
        return {"general": general}


class AdminInsightAbc(Query):
    def __init__(self):
        super().__init__()

        self.info = {}
        self.query_args = {
            "dtype": {},
            "parse_dates": ["ult_venta"],
        }

        self.query = """
            SELECT
                *
            FROM abc_analysis_nao abc
            LEFT JOIN categorias_nao cnao ON cnao.linea = TRIM(abc.linea1)
            WHERE CURRENT_DATE - abc.ult_venta >= 30
        """

        self.data = self.get_data()

        self.kpis = self.gen_kpis()

    def gen_kpis(self):
        """ """

        cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=OBJ_DOH)

        self.data["ult_venta"] = pd.to_datetime(
            self.data["ult_venta"], errors="coerce"
        ).dt.normalize()

        filtro_cat = (
            ~self.data["categoria"]
            .astype(str)
            .str.contains(
                "|".join(map(re.escape, ["OTROS", "CARNES", "FRUVER", "CONSIGNACION"])),
                case=False,
                na=False,
            )
        )

        # Inventario inactivo
        inactivo_general = (
            self.data[(self.data["ult_venta"] <= cutoff) & filtro_cat]
            .groupby(["co_id", "co_dscrp"])
            .agg(
                costo_total=("costo_tot", "sum"),
                factor_costo=("avg_daily_cost_store", "sum"),
            )
            .assign(
                DOH=lambda x: x["costo_total"] / x["factor_costo"].replace(0, pd.NA),
                abrv=lambda x: x["costo_total"] / 1000000,
            )
            .reset_index()
        )

        return inactivo_general


class AdminInsightService(Query):
    def __init__(self):
        super().__init__()

        self.info = {}
        self.query_args = {"dtype": {}}

        self.query = """
            SELECT
                cajero.co_id,
                cajero.co_dscrp,
                cajero.fecha_dcto::date fecha,
                TO_CHAR(cajero.fecha_dcto::date, 'Day') dia_semana,
                cajero.hora,
                COUNT(DISTINCT cajero.cajero_id) cajeros_cant,
                COUNT(DISTINCT cajero.documento_docfc) venta_docs,
                SUM(cajero.items) venta_items_nmr,
                SUM(cajero.cantidad) venta_cantidad,
                SUM(cajero.venta) venta_venta,
                SUM(cajero.time_diff) / COUNT(DISTINCT cajero.documento_docfc) tiempo_servicio_interval,
                EXTRACT(EPOCH FROM (SUM(cajero.time_diff) / COUNT(DISTINCT cajero.documento_docfc))::interval) / 60 tiempo_servicio
            FROM (
            SELECT
            LEFT(vc.hora_fin, 2) hora,
            TO_TIMESTAMP(LPAD(vc.hora_ini::TEXT, 4, '0'), 'HH24MI')::TIME AS h1,
            TO_TIMESTAMP(LPAD(vc.hora_fin::TEXT, 4, '0'), 'HH24MI')::TIME AS h2,
            (TO_TIMESTAMP(LPAD(vc.hora_fin::TEXT, 4, '0'), 'HH24MI')::TIME -
                TO_TIMESTAMP(LPAD(vc.hora_ini::TEXT, 4, '0'), 'HH24MI')::TIME) AS time_diff,
            vc.*
            FROM venta_cajero vc) cajero
            WHERE (
                cajero.fecha_dcto::date >= date_trunc('month', CURRENT_DATE)
            AND cajero.fecha_dcto::date <  date_trunc('month', CURRENT_DATE) + INTERVAL '1 month'
                    )
            GROUP BY cajero.co_id,
                cajero.co_dscrp,
                cajero.fecha_dcto,
                cajero.hora
        """

        self.data = self.get_data()

        self.kpis = {}

    def gen_kpis_1(self):
        """
        Generacion KPIS de servicio
        """
        # Mis kpis
        # (Trx / cajero) / hora -> Mide la cantidad de transacciones que hace un cajero en una hora (carga)
        # IW -> Compara la complejidad de los ticketes de una tienda vs el total, mediante la cantidad de ticketes por documento
        # # Incidentes -> # Incidentes (horas) con indicadores insatisfactorios
        #
        df = self.data

        df["trx_cajero"] = df["venta_docs"] / df["cajeros_cant"]
        df["IC"] = df["venta_items_nmr"] / df["venta_docs"]

    def gen_kpis(self, tienda: str, f1: str, f2: str):
        """
        Generacion de kpis e informacion valiosa
        -> KPI TRX_CAJERO_HORA
        -> KPI IC
        -> KPI TRX_CAJERO_HORA_IW
        -> DIST. VENTA TRX_CAJERO_HORA
        """
        # KPIS
        kpis = {"TRX_CAJERO_HORA": None, "IC": None, "TRX_CAJERO_HORA_IW": None, "df": None}
        # DF
        df = self.data[
            (self.data["co_id"] == tienda)
            & (self.data["fecha"] >= datetime.strptime(f1, "%Y-%m-%d").date())
            & (self.data["fecha"] <= datetime.strptime(f2, "%Y-%m-%d").date())
        ]
        df["trx_cajero"] = df["venta_docs"] / df["cajeros_cant"]
        df["IC"] = df["venta_items_nmr"] / df["venta_docs"]

        df_gen = self.data[(self.data["fecha"] >= datetime.strptime(f1, "%Y-%m-%d").date())
            & (self.data["fecha"] <= datetime.strptime(f2, "%Y-%m-%d").date())]
        df_gen["trx_cajero"] = df_gen["venta_docs"] / df_gen["cajeros_cant"]
        df_gen["IC"] = df_gen["venta_items_nmr"] / df_gen["venta_docs"]

        # TRX_CAJERO_HORA
        TRX_CAJERO_HORA = df["trx_cajero"].median()
        kpis["TRX_CAJERO_HORA"] = TRX_CAJERO_HORA

        TRX_CAJERO_HORA_GEN = df_gen["trx_cajero"].median()
        kpis["TRX_CAJERO_HORA_GEN"] = TRX_CAJERO_HORA_GEN

        # IC
        IC = df["IC"].median()
        kpis["IC"] = IC

        IC_GEN = df_gen["IC"].median()
        kpis["IC_GEN"] = IC_GEN

        # TRX_CAJERO_HORA_IW

        IW = kpis["IC"] / IC_GEN
        TRX_CAJERO_HORA_IW = kpis["TRX_CAJERO_HORA"] * IW

        df["trx_cajero_iw"] = df["trx_cajero"] * IW

        kpis["TRX_CAJERO_HORA_IW"] = round(TRX_CAJERO_HORA_IW, 2)

        # DISTRIBUCION EN BINS
        trx_max = pd.to_numeric(df["trx_cajero"], errors="coerce").max()

        if not np.isfinite(trx_max) or trx_max <= 0:
            # Fallback bins when there is no data / only NaNs / non-positive values
            bin_edges = np.array([0, TRX_STEP], dtype=float)
        else:
            # Round up to the next multiple of TRX_STEP so the max value is included
            upper = float(np.ceil(trx_max / TRX_STEP) * TRX_STEP)
            bin_edges = np.arange(0, upper + TRX_STEP, TRX_STEP, dtype=float)

        df["bin"] = pd.cut(df["trx_cajero"], bins=bin_edges, right=False)
        bins_df = (
            df.groupby("bin", observed=True)
            .agg(venta=("venta_venta", "sum"), no_incidentes=("trx_cajero", "size"))
            .assign(
                venta_pp=lambda x: x["venta"] / x["venta"].sum(),
            )
        )

        # Insights
        # Trx vs general
        kpis["insight_trx"] = []
        
        insight_trx = f"Trx_cajero/hora {kpis["TRX_CAJERO_HORA_IW"]} en este lapso, vs {kpis["TRX_CAJERO_HORA_GEN"]} general en las tiendas. Este resultado {"esta por debajo de la media, e indica oportunidades en gestion." if kpis["TRX_CAJERO_HORA_IW"] > (kpis["TRX_CAJERO_HORA_GEN"] * 1.05) else "esta cerca a la media general."}"
        kpis["insight_trx"].append(insight_trx)

        # Incidentes


        kpis["df"] = df

        return kpis
