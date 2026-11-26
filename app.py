import os
import time
import gradio as gr
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Modelo auxiliar para cada término del glosario (compatible con Gemini Developer API)
class TerminoGlosario(BaseModel):
    termino: str = Field(description="Nombre del término técnico.")
    definicion: str = Field(description="Definición clara y precisa del término según el texto.")

# Esquema estructurado para garantizar las tres salidas organizadas
class AnalisisAcademico(BaseModel):
    resumen_ejecutivo: list[str] = Field(
        description="Exactamente 3 puntos clave que sintetizan las ideas principales del texto."
    )
    glosario: list[TerminoGlosario] = Field(
        description="Lista con los 5 términos técnicos más relevantes del texto y sus definiciones."
    )
    preguntas_evaluacion: list[str] = Field(
        description="Exactamente 3 preguntas de evaluación crítica y profunda sobre el contenido del texto."
    )

def analizar_texto(texto_academico: str):
    if not texto_academico or not texto_academico.strip():
        return (
            "⚠️ Por favor, ingresá un texto para analizar.",
            "⚠️ Por favor, ingresá un texto para analizar.",
            "⚠️ Por favor, ingresá un texto para analizar.",
        )

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        error_msg = "❌ Error: La variable de entorno `GEMINI_API_KEY` no está configurada en Render."
        return error_msg, error_msg, error_msg

    try:
        # Inicializa el cliente leyendo exclusivamente la variable de entorno
        client = genai.Client(api_key=api_key)

        prompt = (
            "Analizá rigurosamente el siguiente texto académico o artículo y extraé:\n"
            "1. Un resumen ejecutivo estructurado en exactamente 3 puntos clave.\n"
            "2. Un glosario con los 5 términos técnicos principales extraídos del texto y sus definiciones precisas.\n"
            "3. Exactamente 3 preguntas de evaluación crítica que inviten a reflexionar o cuestionar los hallazgos del texto.\n\n"
            f"Texto a analizar:\n{texto_academico}"
        )

        # Reintenta hasta 3 veces si el servidor de Google está saturado (503)
        response = None
        for intento in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=AnalisisAcademico,
                        temperature=0.3,
                    ),
                )
                break
            except Exception as err:
                if "503" in str(err) and intento < 2:
                    time.sleep(2)
                    continue
                raise err

        resultado = AnalisisAcademico.model_validate_json(response.text)

        # Formateo en Markdown para cada salida
        resumen_md = "\n\n".join(
            [f"**{i+1}.** {punto}" for i, punto in enumerate(resultado.resumen_ejecutivo)]
        )
        glosario_md = "\n\n".join(
            [f"- **{item.termino}:** {item.definicion}" for item in resultado.glosario]
        )
        preguntas_md = "\n\n".join(
            [f"**{i+1}.** {pregunta}" for i, pregunta in enumerate(resultado.preguntas_evaluacion)]
        )

        return resumen_md, glosario_md, preguntas_md

    except Exception as e:
        error_msg = f"❌ Error al procesar la solicitud con la API de Gemini: {str(e)}"
        return error_msg, error_msg, error_msg

# Interfaz de Gradio
with gr.Blocks(theme=gr.themes.Soft(), title="Analizador Académico con Gemini") as demo:
    gr.Markdown("# 📚 Analizador de Textos Académicos con Gemini")
    gr.Markdown(
        "Pegá un artículo científico, paper o texto técnico para obtener un resumen ejecutivo, "
        "un glosario de términos clave y preguntas de evaluación crítica."
    )

    with gr.Row():
        with gr.Column(scale=1):
            entrada_texto = gr.Textbox(
                label="Texto Académico o Artículo",
                placeholder="Pegá aquí el contenido del texto que deseás analizar...",
                lines=16,
            )
            btn_analizar = gr.Button("Analizar Texto", variant="primary")

        with gr.Column(scale=1):
            with gr.Accordion("📌 Resumen Ejecutivo (3 Puntos)", open=True):
                salida_resumen = gr.Markdown()

            with gr.Accordion("📖 Glosario de Términos Técnicos (Top 5)", open=True):
                salida_glosario = gr.Markdown()

            with gr.Accordion("🧠 Preguntas de Evaluación Crítica", open=True):
                salida_preguntas = gr.Markdown()

    btn_analizar.click(
        fn=analizar_texto,
        inputs=[entrada_texto],
        outputs=[salida_resumen, salida_glosario, salida_preguntas],
    )

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        ssr_mode=False
    )
