"""Couche d'orchestration LangChain (partie 5).

Son rôle : lire la demande de l'utilisateur (texte et/ou image), choisir quels
composants appeler, les appeler dans le bon ordre, et renvoyer un résultat
structuré que l'interface n'a plus qu'à afficher.

Deux briques LangChain :
  1. des OUTILS (StructuredTool) : chaque composant est exposé avec un nom,
     une description et un schéma d'entrée ;
  2. une CHAÎNE (RunnableLambda + RunnableBranch) : elle choisit la route
     (classify / generate / explain / ask) puis exécute les bons outils.

Le choix de la route est fait par des RÈGLES EXPLICITES (voir la fonction choose_route),
pas par le LLM. J'ai préféré passer par cette méthode car le petit modèle local (llama3.2, 3B) appelle mal les
outils, des règles donnent un comportement prévisible et testable, et j'expliquerai de toute façon chaque décision dans le rapport. Le LLM reste utilisé là où il est
fort : rédiger la réponse du RAG à partir des documents.


"""
import re
from typing import Any, Optional

from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from src.interfaces import (
    CLASS_NAMES, ask_rag, classify_baseline, classify_cnn, generate_image,
)

# En dessous de cette confiance, on ne donne PAS la classe prédite au RAG :
# on évite de répondre "sur un Pull" si le CNN n'est pas sûr. (Seuil choisi
# a priori, non réglé sur des données : à mentionner comme limite.)
CONF_MIN = 0.6


# ---------------------------------------------------------------------------
# 1. Outils LangChain
# ---------------------------------------------------------------------------
class ImageInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    image: Any = Field(description="Image PIL à classer")


class GenerateInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    prompt: Optional[str] = Field(default=None, description="Texte décrivant l'image voulue")
    class_name: Optional[str] = Field(default=None, description="Classe Fashion-MNIST visée")
    ref_image: Any = Field(default=None, description="Image de référence (optionnelle)")


class AskInput(BaseModel):
    question: str = Field(description="Question en anglais sur le dataset, les classes ou la mode")
    predicted_class: Optional[str] = Field(default=None, description="Classe prédite, si connue")


# Les fonctions ci-dessous appellent les noms importés AU MOMENT DE L'APPEL
# (pratique pour les tests : on peut remplacer un composant par un faux).
def _classify_baseline(image):
    return classify_baseline(image)


def _classify_cnn(image):
    return classify_cnn(image)


def _generate(prompt=None, class_name=None, ref_image=None):
    return generate_image(prompt=prompt, ref_image=ref_image, class_name=class_name)


def _ask(question, predicted_class=None):
    return ask_rag(question, predicted_class)


TOOLS = {
    "classify_baseline": StructuredTool.from_function(
        func=_classify_baseline, name="classify_baseline", args_schema=ImageInput,
        description="Classe une image de vêtement avec le modèle classique HOG + SVM.",
    ),
    "classify_cnn": StructuredTool.from_function(
        func=_classify_cnn, name="classify_cnn", args_schema=ImageInput,
        description="Classe une image de vêtement avec le réseau de neurones convolutif (CNN).",
    ),
    "generate_image": StructuredTool.from_function(
        func=_generate, name="generate_image", args_schema=GenerateInput,
        description="Génère une image de vêtement à partir d'un texte, d'une classe ou d'une image de référence.",
    ),
    "ask_documents": StructuredTool.from_function(
        func=_ask, name="ask_documents", args_schema=AskInput,
        description="Répond à une question à partir des documents du projet (RAG), avec sources.",
    ),
}


def call_tool(state, name, **kwargs):
    """Appelle un outil, note l'appel dans state["steps"], ne plante jamais.

    Renvoie la sortie de l'outil, ou None s'il a échoué.
    """
    try:
        out = TOOLS[name].invoke(kwargs)
        error = out.get("error") if isinstance(out, dict) else None
    except Exception as exc:  # panne inattendue : on la consigne et on continue
        out, error = None, f"{type(exc).__name__}: {exc}"
    state["steps"].append({"tool": name, "ok": error is None, "error": error})
    return None if error else out


# ---------------------------------------------------------------------------
# 2. Choix de la route (règles explicites)
# ---------------------------------------------------------------------------
GENERATION_WORDS = re.compile(
    r"\b(generate|generat\w*|create|draw|imagine|make me|make a|"
    r"génér\w*|crée\w*|cree\w*|dessin\w*)\b", re.IGNORECASE)

CLASS_ALIASES = {"t-shirt": "T-shirt/top", "tshirt": "T-shirt/top", "boot": "Ankle boot"}


def detect_class(text):
    """Cherche le nom d'une classe dans le texte (ex. 'a sneaker' -> 'Sneaker')."""
    if not text:
        return None
    low = text.lower()
    for name in CLASS_NAMES:
        if name.lower() in low:
            return name
    for alias, name in CLASS_ALIASES.items():
        if alias in low:
            return name
    return None


def choose_route(text, image):
    """Renvoie (route, raison). C'est LE point de décision de l'orchestration."""
    if not text and image is None:
        return "none", "aucune entrée"
    if text and GENERATION_WORDS.search(text):
        return "generate", "le texte demande de générer une image"
    if image is not None and not text:
        return "classify", "image seule : classification par les deux modèles"
    if image is not None and text:
        return "explain", "image + question : classification puis RAG"
    return "ask", "question seule : RAG"


# ---------------------------------------------------------------------------
# 3. Étapes de la chaîne
# ---------------------------------------------------------------------------
def _prepare(state):
    state = dict(state)
    state.setdefault("steps", [])
    state["notes"] = []
    for key in ("baseline", "cnn", "agree", "generated", "intended_class", "intended_ok", "rag", "error"):
        state.setdefault(key, None)
    if not state.get("route"):
        state["route"], state["reason"] = choose_route(state.get("text"), state.get("image"))
    else:
        state["reason"] = "route imposée par l'onglet"
    return state


def _classify_with_both(state, image):
    """Appelle les deux classifieurs et ajoute les avertissements utiles."""
    state["baseline"] = call_tool(state, "classify_baseline", image=image)
    state["cnn"] = call_tool(state, "classify_cnn", image=image)
    if state["baseline"] and state["cnn"]:
        state["agree"] = state["baseline"]["index"] == state["cnn"]["index"]
        if not state["agree"]:
            state["notes"].append("Les deux modèles ne sont pas d'accord : prédiction incertaine.")
    if state["cnn"] and state["cnn"]["confidence"] is not None and state["cnn"]["confidence"] < CONF_MIN:
        state["notes"].append(f"Confiance du CNN faible (< {CONF_MIN:.0%}) : prédiction peu fiable.")
    return state


def _do_none(state):
    state["error"] = "Donne une image, un texte, ou les deux."
    return state


def _do_classify(state):
    return _classify_with_both(state, state["image"])


def _do_generate(state):
    class_name = state.get("class_name") or detect_class(state.get("text"))
    gen = call_tool(state, "generate_image", prompt=state.get("text"),
                    class_name=class_name, ref_image=state.get("ref_image"))
    if gen is None:
        state["error"] = state["steps"][-1]["error"]
        return state
    state["generated"] = gen
    _classify_with_both(state, gen["image"])
    if gen["is_stub"]:
        state["notes"].append("Image SIMULÉE (générateur non branché) : ces résultats ne valent rien.")
    if class_name and state["cnn"]:
        state["intended_class"] = class_name
        state["intended_ok"] = state["cnn"]["label"] == class_name
    state["notes"].append("Une bonne prédiction ne prouve pas que l'image est réaliste : "
                          "elle montre seulement que le classifieur la range dans cette classe.")
    return state


def _do_explain(state):
    if not state.get("text"):
        state["error"] = "Écris une question."
        return state
    _classify_with_both(state, state["image"])
    cnn = state["cnn"]
    predicted = None
    if cnn and cnn["confidence"] is not None and cnn["confidence"] >= CONF_MIN:
        predicted = cnn["label"]
    elif cnn:
        state["notes"].append("Classe non transmise au RAG (confiance trop faible) : réponse générale.")
    else:
        state["notes"].append("Classification indisponible : réponse sans classe.")
    state["rag"] = call_tool(state, "ask_documents", question=state["text"], predicted_class=predicted)
    state["rag_class"] = predicted
    _check_rag(state)
    return state


def _do_ask(state):
    if not state.get("text"):
        state["error"] = "Écris une question."
        return state
    state["rag"] = call_tool(state, "ask_documents", question=state["text"], predicted_class=None)
    _check_rag(state)
    return state


def _check_rag(state):
    if state["rag"] is None:
        state["error"] = None  # l'erreur est visible dans les étapes ; la classification reste affichée
        state["notes"].append("Le module de questions-réponses est indisponible : " +
                              (state["steps"][-1]["error"] or "erreur inconnue"))
    elif not state["rag"]["sources"]:
        state["notes"].append("Aucune source trouvée : ne pas considérer cette réponse comme fondée.")


# ---------------------------------------------------------------------------
# 4. La chaîne complète
# ---------------------------------------------------------------------------
assistant_chain = RunnableLambda(_prepare) | RunnableBranch(
    (lambda s: s["route"] == "classify", RunnableLambda(_do_classify)),
    (lambda s: s["route"] == "generate", RunnableLambda(_do_generate)),
    (lambda s: s["route"] == "explain", RunnableLambda(_do_explain)),
    (lambda s: s["route"] == "ask", RunnableLambda(_do_ask)),
    RunnableLambda(_do_none),
)


def run_assistant(text=None, image=None, route=None, class_name=None, ref_image=None):
    """Point d'entrée unique pour l'interface.

    route=None  -> la route est choisie automatiquement (choose_route)
    route="..." -> route imposée (utilisé par les onglets A, B et C)
    """
    text = (text or "").strip() or None
    return assistant_chain.invoke({
        "text": text, "image": image, "route": route,
        "class_name": class_name, "ref_image": ref_image,
    })