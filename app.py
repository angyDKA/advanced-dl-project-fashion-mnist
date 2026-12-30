"""Application Gradio (partie 5) version finale : tout passe par l'orchestrateur LangChain.

  - Onglets A, B, C : les 3 scénarios du sujet (route imposée).
  - Onglet "Assistant" : une seule zone texte + image, la route est choisie
    automatiquement par l'orchestrateur.
Ce fichier ne contient plus de logique de décision : il envoie la demande à
run_assistant() puis affiche le résultat (fonction render).
"""
import json
from pathlib import Path

import gradio as gr

from src.interfaces import CLASS_NAMES, ROOT
from src.orchestrator import run_assistant

BASELINE_METRICS = ROOT / "outputs" / "baseline_metrics.json"
CNN_METRICS = ROOT / "notebooks" / "outputs" / "cnn_metrics.json"
DISPLAY_SIZE = 224  # les images font 28x28 : agrandies seulement pour l'affichage


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def _pred(res):
    if res is None:
        return "indisponible (voir les outils appelés)"
    conf = "non disponible" if res["confidence"] is None else f"{res['confidence']:.1%}"
    return f"**{res['label']}** (confiance : {conf})"


def metrics_table():
    """Lit les performances dans les fichiers des coéquipiers (jamais produites par le LLM)."""
    rows = []
    for path in (BASELINE_METRICS, CNN_METRICS):
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            rows.append(f"| {d['model']} | {d['test_accuracy']:.1%} | {d['macro_f1']:.3f} |")
        except Exception:
            pass
    if not rows:
        return "_Fichiers de métriques introuvables._"
    return ("**Performances sur le jeu de test réel :**\n\n"
            "| Modèle | Accuracy (test) | F1 macro (test) |\n|---|---|---|\n" + "\n".join(rows))


def render(result):
    """Transforme le résultat de l'orchestrateur en (image, texte markdown)."""
    if result.get("error"):
        return None, f" {result['error']}"

    parts, image = [], None

    gen = result.get("generated")
    if gen:
        image = gen["image"].resize((DISPLAY_SIZE, DISPLAY_SIZE))
        parts.append(f"**Prompt :** {gen['prompt']}  \n**Modèle de génération :** {gen['model']}")

    if result["route"] in ("classify", "generate", "explain"):
        parts.append(f"- Baseline (HOG + SVM) : {_pred(result['baseline'])}\n- CNN : {_pred(result['cnn'])}")
        if result["agree"] is True:
            parts.append("Les deux modèles sont d'accord.")
        if result.get("intended_class"):
            verdict = "a reconnu" if result["intended_ok"] else "n'a pas reconnu"
            parts.append(f"Classe demandée : **{result['intended_class']}** → le CNN {verdict} cette classe.")

    rag = result.get("rag")
    if rag:
        sources = "\n".join(f"- {s}" for s in rag["sources"]) or "_aucune_"
        parts.append(f"**Réponse :** {rag['answer']}\n\n**Sources :**\n{sources}")

    if result["notes"]:
        parts.append("**Points d'attention :**\n" + "\n".join(f"-  {n}" for n in result["notes"]))

    tools = ", ".join(f"{s['tool']} {'✓' if s['ok'] else '✗'}" for s in result["steps"]) or "aucun"
    parts.append(f"_Route : **{result['route']}** ({result['reason']}) · Outils appelés : {tools}_")
    return image, "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Actions des onglets (une ligne chacune : tout est dans l'orchestrateur)
# ---------------------------------------------------------------------------
def action_a(image):
    _, text = render(run_assistant(image=image, route="classify"))
    return text, metrics_table()


def action_b(prompt, class_name, ref_image):
    return render(run_assistant(text=prompt, class_name=class_name or None,
                                ref_image=ref_image, route="generate"))


def action_c(image, question):
    route = "explain" if image is not None else "ask"
    _, text = render(run_assistant(text=question, image=image, route=route))
    return text


def action_auto(text, image):
    return render(run_assistant(text=text, image=image))


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
with gr.Blocks(title="Assistant multimodal - Fashion-MNIST") as demo:
    gr.Markdown("# Assistant multimodal - Fashion-MNIST\n"
                "Classification, génération d'images et questions sur le domaine.")

    with gr.Tab("A - Classification"):
        img_a = gr.Image(type="pil", label="Image à classer", image_mode="L")
        btn_a = gr.Button("Classer")
        out_a, met_a = gr.Markdown(), gr.Markdown()
        btn_a.click(action_a, inputs=img_a, outputs=[out_a, met_a])

    with gr.Tab("B - Génération + classification"):
        prompt_b = gr.Textbox(label="Prompt (texte)", placeholder="a black leather ankle boot")
        class_b = gr.Dropdown(choices=CLASS_NAMES, label="Classe visée (optionnel)", value=None)
        ref_b = gr.Image(type="pil", label="Image de référence (optionnel)")
        btn_b = gr.Button("Générer et classer")
        img_b = gr.Image(label="Image générée", interactive=False)
        out_b = gr.Markdown()
        btn_b.click(action_b, inputs=[prompt_b, class_b, ref_b], outputs=[img_b, out_b])

    with gr.Tab("C - Question sur l'image / le domaine"):
        img_c = gr.Image(type="pil", label="Image (optionnel)", image_mode="L")
        q_c = gr.Textbox(label="Question (en anglais, comme les documents)", placeholder="How do I clean it?")
        btn_c = gr.Button("Demander")
        out_c = gr.Markdown()
        btn_c.click(action_c, inputs=[img_c, q_c], outputs=out_c)

    with gr.Tab("Assistant (routage automatique)"):
        gr.Markdown("Écris une demande et/ou charge une image : l'assistant choisit les outils.")
        txt_d = gr.Textbox(label="Demande (ex. « generate a sneaker », « How do I clean it? »)")
        img_d = gr.Image(type="pil", label="Image (optionnel)", image_mode="L")
        btn_d = gr.Button("Envoyer")
        gen_d = gr.Image(label="Image générée", interactive=False)
        out_d = gr.Markdown()
        btn_d.click(action_auto, inputs=[txt_d, img_d], outputs=[gen_d, out_d])

if __name__ == "__main__":
    demo.launch()