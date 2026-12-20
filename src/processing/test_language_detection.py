from src.processing.preprocessing import detect_language

text_fr = """
La maladie d'Alzheimer est une maladie neurodégénérative
qui affecte progressivement les fonctions cognitives,
notamment la mémoire et le langage.
"""

text_en = """
Alzheimer's disease is a neurodegenerative disease
that progressively affects cognitive functions,
especially memory and language.
"""

print("===== TEST DE DÉTECTION DE LANGUE =====")

print("Texte français :", detect_language(text_fr))
print("Texte anglais :", detect_language(text_en))