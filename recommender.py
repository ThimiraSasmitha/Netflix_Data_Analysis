"""
Content-based recommender.

Idea: describe every title as a "bag of words" built from its genres,
director, cast, country and plot description, weigh the words with TF-IDF and
then recommend the titles whose vectors are most similar (cosine similarity)
to the one the user likes.
"""