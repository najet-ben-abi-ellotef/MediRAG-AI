
import re
import ollama


class QueryExpander:
    """
    Génère plusieurs formulations d'une question
    pour améliorer la recherche documentaire.
    """

    def __init__(self, model="qwen3:1.7b", num_queries=3):

        if num_queries <= 0:
            raise ValueError("num_queries doit être positif.")

        self.model = model
        self.num_queries = num_queries
        self.client = ollama.Client()

        print("\n===== INITIALISATION QUERY EXPANDER =====")
        print("Modèle :", self.model)
        print("Nombre de reformulations :", self.num_queries)

    def expand(self, question):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        question = question.strip()

        prompt = f"""
Tu es un assistant spécialisé dans la recherche documentaire médicale.

Ta tâche est de reformuler la question suivante de {self.num_queries}
manières différentes pour améliorer la recherche dans des documents
médicaux en français et en anglais.

Règles :
- Conserve exactement le sens médical de la question.
- Ne réponds pas à la question.
- N'ajoute aucune information médicale non demandée.
- Utilise des formulations différentes.
- Conserve les noms des maladies et les concepts médicaux.
- Tu peux utiliser le français et l'anglais si cela améliore la recherche.
- Retourne uniquement une reformulation par ligne.
- N'ajoute ni introduction ni explication.

Question originale :
{question}
"""

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                options={
                    "temperature": 0.1
                }
            )

            text = response["message"]["content"].strip()

            queries = []

            for line in text.splitlines():

                line = re.sub(r"^\s*[-*•\d.)]+\s*", "", line)
                line = line.strip().strip('"').strip("'")

                if line and line.lower() != question.lower():
                    if line not in queries:
                        queries.append(line)

            # Conserver toujours la question originale.
            all_queries = [question]

            for query in queries[:self.num_queries]:
                all_queries.append(query)

            return all_queries

        except Exception as error:

            print("Erreur Query Expansion :", error)

            # En cas d'erreur, la recherche classique reste possible.
            return [question]


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    expander = QueryExpander(
        model="qwen3:1.7b",
        num_queries=3
    )

    questions = [
        "Quels sont les premiers signes de la maladie d'Alzheimer ?",
        "Quels sont les facteurs de risque modifiables de la démence ?",
        "What are the early symptoms of Alzheimer's disease?"
    ]

    for question in questions:

        print("\n" + "=" * 75)
        print("QUESTION ORIGINALE :", question)
        print("=" * 75)

        queries = expander.expand(question)

        for index, query in enumerate(queries, start=1):
            print(f"{index}. {query}")

    print("\n===== TEST QUERY EXPANSION TERMINÉ =====")
