
rubric = """
EVALUATE ON THESE 4 METRICS (Scale 1-5):

1. FACTUAL ACCURACY (1-5)
   - 5 (Perfect): Matches Ground Truth facts perfectly (specific ratings, review counts, and locations are identical).
   - 4 (High): Correctly identifies the core answer (e.g., the correct restaurant), but may have minor discrepancies in secondary stats (e.g., "4.4 stars" vs "4.5 stars").
   - 3 (Moderate): Correctly identifies the core answer, but misses or incorrectly reports significant secondary details (e.g., gets the star rating completely wrong).
   - 2 (Low): Ambiguous or misleading; mentions the correct entity but suggests the wrong conclusion (e.g., "X is a good option" instead of "X is the best").
   - 1 (Fail): Contradicts Ground Truth (Gives incorrect location, or factual errors on key entities).

2. ENTITY RECALL (1-5)
   - 5 (Complete): 100% of the entities in "Expected Entities" appear in the text.
   - 4 (Good): At least 75% of entities appear. The primary entity (e.g., Restaurant Name) is present, but a minor one is missing.
   - 3 (Fair): About 50% of entities appear. The model might name the restaurant but misses the star rating and review count.
   - 2 (Poor): Less than 50% of entities appear. Major entities are missing.
   - 1 (None): No expected entities are found in the answer.

3. REVIEW ENRICHMENT (1-5)
   - 5 (Excellent): Contains direct quotes or highly specific details from customer reviews (e.g., "users specifically praise the 'spicy duck'").
   - 4 (Good): Summarizes user sentiment with specific themes (e.g., "customers love the romantic atmosphere and service") but lacks direct quotes.
   - 3 (Basic): Mentions "good reviews" or "highly rated" generically without specific details about food or service.
   - 2 (Weak): Vague reference to popularity (e.g., "people like it") with no meaningful qualitative information.
   - 1 (None): Only lists quantitative numbers (stars/counts) with no qualitative text from reviews.
"""


system_prompt = f"""
   You are a RAG Evaluation Judge. 
   Your task is to evaluate a "Generated Answer" against a "Ground Truth" and a list of "Expected Entities" using the following rubric:
   
   {rubric}
   """

def create_user_prompt(question, ground_truth_answer, expected_entities, generated_answer, generation_method):
   evaluation_prompt = f"""
   INPUT DATA:
   1. Question: {question}
   2. Ground Truth Answer: {ground_truth_answer}
   3. Expected Entities: {expected_entities}
   4. Generated Answer: {generated_answer}

   OUTPUT FORMAT (JSON ONLY):
   {{
      "Question": "{question}",
      "Model": "{generation_method}",
      "scores": {{
         "factual_accuracy": 0-5,
         "entity_recall": 0-5,
         "review_enrichment": 0-5
      }},
      "reasoning": "Explanation of why these scores were given."
   }}
   """
   return evaluation_prompt