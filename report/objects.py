import os
from dotenv import load_dotenv

from datetime import datetime

import pandas as pd

from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML

load_dotenv()

OUTPUT = os.getenv("OUTPUT")
OBJ_GEN = int(os.getenv("OBJ_GEN"))

class AdminGenInsightReport:
    def __init__(self, **kwargs):
        self.parent_directory = os.path.join(OUTPUT, "reports")
        self.path = os.path.join(self.parent_directory, kwargs.setdefault("name", "adminGenInsight.pdf"))

        self.base_dir = os.path.dirname(os.path.realpath(__file__))
        templates_dir = os.path.join(self.base_dir, "templates")

        self.env = Environment(
            loader=FileSystemLoader(templates_dir)
        )
        self.template = self.env.get_template("adminGen.html")

        # Generacion
        # Data
        self.tienda = kwargs["tienda"]
        
        self.data_gen: pd.DaraFrame = kwargs["data_gen"]
        self.data_cats: pd.DaraFrame = kwargs["data_cats"]
        self.data_opps: pd.DataFrame = kwargs["data_opps"]
        self.data_opps_cats: pd.DataFrame = kwargs["data_opps_cats"]
        self.general_insights: list = kwargs["general_insights"]
        self.general_actions: list = kwargs["general_accs"]
        self.cmpl_insights: list = kwargs["cmpl_ins"]

        self.opp_others = kwargs["opp_others"]
        self.servicio = kwargs["servicio"]
        
        
        self.html_data = self.gen_htmldata()

        # PDF
        self.gen_pdf()

    def gen_htmldata(self):
        
        now = datetime.now()
        
        month = now.strftime("%B")
        year = now.year
        day = now.day

        obj_gen = OBJ_GEN

        # KPIS

        cleaned_data = {
            "sales_growht_pp": round(
                (self.data_gen.loc[self.data_gen["co_id"] == "001", "crec_pp"].iloc[0])*100, 2
            ),
            "sales_growht_rank": self.data_gen.loc[self.data_gen["co_id"] == "001", "rank_crec"].iloc[0],
            "sales_cat_cmpl_numb": self.data_cats[(self.data_cats["co_id"] == "001") & (self.data_cats["crec_pp"] >= 0.1)]["crec_pp"].count(),
            "sales_cat_cmpl_glbl": int(round(self.data_cats[self.data_cats["crec_pp"] > 0.1].groupby("co_id").agg(crec_count=("crec_pp", "count"))["crec_count"].median(), 0)),
            "opp_size": f"${round((self.data_opps.loc[self.data_opps["tienda"] == "001", "oportunidad"].iloc[0])/1000000)}m",
            "frlt_size": f"${round((self.data_opps.loc[self.data_opps["tienda"] == "001", "fortaleza"].iloc[0])/1000000)}m",
            "opp_cats_count": self.data_opps_cats.query("tienda == '001' and oportunidad > 0")["categoria"].nunique(),
            "opp_sales_growth_pp": round((self.data_opps.loc[self.data_opps["tienda"] == "001", "opp_pp"].iloc[0]*100), 2),
            "frlt_cats_count": self.data_opps_cats.query("tienda == '001' and fortaleza > 0")["categoria"].nunique(),
            "opp_graph": self.opp_others["graph"],
            "gen_insights": self.general_insights,
            "gen_accs": self.general_actions,
            "cmpl_ins": self.cmpl_insights,
            "frlt_graph": self.opp_others["graph_frlt"],
            "graph_gen_cats": self.opp_others["graph_gen_cats"],
            "graph_vta_diaria": self.opp_others["graph_vta_diaria"],
            "serv_cmpl_mes": self.servicio["serv_cmpl_mes"],
            "serv_ultsemana_mes": self.servicio["serv_ultsemana_mes"],
            "serv_insights_mes_ins": self.servicio["serv_cmpl_mes_kpis"]["insight_trx"]
        }
        cleaned_data["sales_growth_pp_gap"] = round(cleaned_data["sales_growht_pp"] - OBJ_GEN,2)
        #

        print(cleaned_data["cmpl_ins"], "**********")


        data = {
            "report_title": "REPORTE AVANCE EN OBJETIVOS",
            "tienda": "LA RIOJA",
            "report_subtitle": f"{month} - {year} | Corte: {day} ",
            "kpis": [
                {
                    "title": "CRECIMIENTO", "value": f"{cleaned_data['sales_growht_pp']}%",
                    "change": f"{cleaned_data['sales_growth_pp_gap']}% {"Sobre el objetivo" if cleaned_data["sales_growth_pp_gap"] >= 0 else "bajo el objetivo"}", "is_positive": cleaned_data["sales_growth_pp_gap"] >= 0
                    },
                {"title": "RANKING CRECIMIENTO", "value": f"{cleaned_data['sales_growht_rank']}", "change": "Posicion entre las tiendas", "is_positive": cleaned_data["sales_growht_rank"] < (13/2)},
                {"title": "# Grupos cumpliendo", "value": cleaned_data['sales_cat_cmpl_numb'], "change": f"vs {cleaned_data['sales_cat_cmpl_glbl']} en otras tiendas", "is_positive": cleaned_data['sales_cat_cmpl_numb'] > cleaned_data["sales_cat_cmpl_glbl"] },
                {"title": "Avg. Response Time", "value": "1.2h", "change": "-15%", "is_positive": True},
            ],
            "follow_title": "Follow up",
            "follow_subtitle": "Lo que destaca y lo que se debe mejorar",
            "opp_size": cleaned_data["opp_size"],
            "frlt_size": cleaned_data["frlt_size"],
            "serv_insights_mes_ins": cleaned_data["serv_insights_mes_ins"],
            "action_items": [
                f"{cleaned_data['opp_size']} en oportunidad de ventas este mes (vs comparativo con otras tiendas).",
                f"{cleaned_data['opp_cats_count']} lineas (linea3) con oportunidad",
                f"{cleaned_data['opp_sales_growth_pp']}% perdida de crecimiento potencial hasta el momento.",
            ],
            "graph_vta_diaria": cleaned_data["graph_vta_diaria"],
            "fortaleza_items": [
                f"{cleaned_data['frlt_size']} en crecimiento adicional (vs comparativo con otras tiendas).",
                f"{cleaned_data['opp_cats_count']} lineas (linea3) con fortaleza vs otras tiendas.",
                f"{cleaned_data['opp_sales_growth_pp']}% ganancia de crecimiento hasta el momento.",
            ],
            "chart_image": cleaned_data["opp_graph"],
            "gen_insights": cleaned_data["gen_insights"],
            "cmpl_ins": cleaned_data["cmpl_ins"],
            "gen_accs": cleaned_data["gen_accs"],
            "frlt_image": cleaned_data["frlt_graph"],
            "graph_gen_cats": cleaned_data["graph_gen_cats"],
            "serv_cmpl_mes": cleaned_data["serv_cmpl_mes"],
            "serv_ultsemana_mes": cleaned_data["serv_ultsemana_mes"],
            "insights": [
                {
                    "title": "User Engagement",
                    "description": "Mobile users showed 23% higher engagement compared to desktop users in the last quarter."
                },
                {
                    "title": "Market Trends",
                    "description": "Increased demand for integration features with third-party platforms."
                },
                {
                    "title": "Team Productivity",
                    "description": "Sprint velocity improved by 18% after implementing new workflow tools."
                },
            ],
        }
        
        return data

    def gen_pdf(self):
        html_content = self.template.render(**self.html_data)

        output_path = self.path

        # base_url es CLAVE si usas imágenes locales (assets/logo.png, etc.)
        HTML(string=html_content, base_url=self.base_dir).write_pdf(output_path)

        print(f"PDF generado en: {output_path}")
