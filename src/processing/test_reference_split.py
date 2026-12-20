
from src.processing.preprocessing import split_content_and_references

text = """
Rehabilitation enables people with dementia to function better.

References
1. World Health Organization. Health topics/Rehabilitation.
2. Bickenbach J. The human functioning revolution.
"""

content, references = split_content_and_references(text)

print("===== CONTENU MÉDICAL =====")
print(content)

print("\n===== RÉFÉRENCES =====")
print(references)

assert "Rehabilitation enables people with dementia" in content
assert "World Health Organization" in references
assert "References" not in content

print("\nTEST RÉUSSI !")
