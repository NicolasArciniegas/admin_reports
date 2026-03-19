from conn.objects import (
    AdminInsightGen,
    AdminInsightOpportunities,
    AdminInsightDailySales,
    AdminInsightAbc,
    AdminInsightService,
)
from report.objects import AdminGenInsightReport

from datetime import datetime, timedelta


class AdminGeneralReport:
    def __init__(self, **kwargs):

        self.general = AdminInsightGen()
        self.general_insights = self.general.gen_insights("001")
        self.oportunidades = AdminInsightOpportunities()
        self.venta_diaria = AdminInsightDailySales()
        self.servicio = AdminInsightService()
        # self.abc = AdminInsightAbc()

        self.servicio.gen_kpis("001", "2026-02-01", "2026-02-28")

        # Generar reporte
        self.report = self.gen_report()

    def gen_report(self):

        # Categorias oportunidades
        self.general.gen_insights("001")

        fecha = datetime.now()

        f1 = f"{fecha.year}-{"0"+str(fecha.month) if len(str(fecha.month)) == 1 else str(fecha.month)}-01"
        f2 = f"{fecha.year}-{"0"+str(fecha.month) if len(str(fecha.month)) == 1 else fecha.month}-{"0"+str(fecha.day) if len(str(fecha.day)) == 1 else fecha.day}"

        now = datetime.now()

        f1_ult_semana = now - timedelta(days=7)
        f2_ult_semana = now - timedelta(days=1)

        f1__final = f"{f1_ult_semana.year}-{"0"+str(f1_ult_semana.month) if len(str(f1_ult_semana.month)) == 1 else f1_ult_semana.month}-{"0"+str(f1_ult_semana.day) if len(str(f1_ult_semana.day)) == 1 else f1_ult_semana.day}"
        f2__final = f"{f2_ult_semana.year}-{"0"+str(f2_ult_semana.month) if len(str(f2_ult_semana.month)) == 1 else f2_ult_semana.month}-{"0"+str(f2_ult_semana.day) if len(str(f2_ult_semana.day)) == 1 else f2_ult_semana.day}"


        # Indicadores de servicio
        serv_mes_cmpl = self.servicio.gen_kpis("001", f1, f2)
        serv_ultsemana = self.servicio.gen_kpis("001", f1__final, f2__final)

        report = AdminGenInsightReport(
            tienda="001",
            data_gen=self.general.kpis["general"],
            data_cats=self.general.kpis["cats"],
            data_opps=self.oportunidades.kpis["general"],
            data_opps_cats=self.oportunidades.kpis["cats"],
            general_insights=self.general_insights["ins"],
            general_accs=self.general_insights["acc"],
            cmpl_ins=self.general_insights["cmpl"],
            opp_others={
                "graph": self.oportunidades.gen_graph(
                    self.oportunidades.kpis["cats"]
                    .query("tienda == '001' and oportunidad >0")
                    .sort_values("oportunidad", ascending=False),
                    # .head(10),
                    x_col="categoria",
                    y_col="oportunidad",
                    title="Oportunidades por categoría",
                    horizontal=True,
                ),
                "graph_frlt": self.oportunidades.gen_graph(
                    self.oportunidades.kpis["cats"]
                    .query("tienda == '001' and fortaleza >0")
                    .sort_values("fortaleza", ascending=False),
                    # .head(10),
                    x_col="categoria",
                    y_col="fortaleza",
                    title="Fortalezas por categoría",
                    horizontal=True,
                ),
                "graph_gen_cats": self.oportunidades.gen_diverging_graph(
                    self.general.kpis["cats"][
                        (self.general.kpis["cats"]["co_id"] == "001")
                        & ~(self.general.kpis["cats"]["categoria"] == "OTROS")
                    ].reset_index(),
                    "categoria",
                    "crecimiento",
                    "Crecimiento por categoria",
                    "venta_actual",
                    "crec_pp",
                ),
                "graph_vta_diaria": self.venta_diaria.gen_area_yoy_daily(
                    self.venta_diaria.kpis["general"][
                        (self.venta_diaria.kpis["general"]["co_id"] == "001")
                    ],
                    "dia",
                    "venta_ea",
                    "venta_aa",
                    "Venta diaria (EA VS AA)",
                    "Comparativo continuidad",
                ),
            },
            servicio={
                "serv_cmpl_mes_kpis": serv_mes_cmpl,
                "serv_ultsemana_kpis": serv_ultsemana,
                "serv_cmpl_mes": self.servicio.gen_heatmap_table(
                    serv_mes_cmpl["df"],
                    row_col="hora",
                    col_col="dia_semana",
                    title="MAPA DE CALOR SERVICIO: MES COMPLETO PROMEDIO",
                    aggfunc="mean",
                    color_col="trx_cajero_iw",
                    add_totals=True,
                    totals_label="TOTAL ",
                    text_specs = [
                        {"col": "venta_venta", "aggfunc": "mean", "label": "Venta", "fmt": "millions"},
                        {"col": "cajeros_cant",   "aggfunc": "mean", "label": "# Cajeros",   "fmt": "plain"},
                    ]

                ),
                "serv_ultsemana_mes": self.servicio.gen_heatmap_table(
                    serv_ultsemana["df"],
                    row_col="hora",
                    col_col="dia_semana",
                    title="MAPA DE CALOR SERVICIO: MES COMPLETO PROMEDIO",
                    aggfunc="mean",
                    color_col="trx_cajero_iw",
                    add_totals=True,
                    totals_label="TOTAL ",
                    text_specs = [
                        {"col": "venta_venta", "aggfunc": "mean", "label": "Venta", "fmt": "millions"},
                        {"col": "cajeros_cant",   "aggfunc": "mean", "label": "# Cajeros",   "fmt": "plain"},
                    ]

                )
            },
        )

        return report
