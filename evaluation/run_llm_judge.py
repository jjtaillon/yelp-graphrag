import os
import json
import numpy as np
from openai import OpenAI
import google.generativeai as genai
from dotenv import load_dotenv
from eval_rubric import system_prompt, create_user_prompt

load_dotenv()

client = OpenAI(
   api_key=os.getenv("OPENAI_API_KEY") 
)

# Initalize Google Gemini Client
# api_key = os.getenv("GOOGLE_API_KEY")
# genai.configure(api_key=api_key)

MODEL_NAME = "gemini-2.5-pro" 
model = genai.GenerativeModel(MODEL_NAME, system_instruction=system_prompt)


INPUT_FILE_PATH = "evaluation/eval_datasets/simple_rag_evaluation.json"
OUTPUT_FILE_PATH = "evaluation/completed_evals/simple_rag_evaluation_results_gpt5.json"


def load_data(filepath):
   """Safely loads the JSON dataset."""
   try:
      with open(filepath, "r", encoding="utf-8") as f:
         data = json.load(f)
         print(f"Successfully loaded {len(data)} examples from {filepath}")
         return data
   except FileNotFoundError:
      print(f"Error: The file {filepath} was not found.")
      return []
   except json.JSONDecodeError:
      print(f"Error: Failed to decode JSON from {filepath}.")
      return []


def evaluate_answer(row, model_name="gpt-4o"):
   """
   Sends a single example to OpenAI for evaluation.
   """
   
   prompt = create_user_prompt(
      question=row.get("question"),
      ground_truth_answer=row.get("ground_truth_answer"),
      expected_entities=row.get("expected_entities"),
      generated_answer=row.get("predicted_answer"), 
      generation_method="Simple RAG"
   )

   try:
      # GPT API Call
      response = client.chat.completions.create(
         model=model_name,
         messages=[
               {"role": "system", "content": system_prompt},
               {"role": "user", "content": prompt}
         ],
         temperature=0,
         response_format={"type": "json_object"} # Forces valid JSON
      )

      result_text = response.choices[0].message.content
      result_json = json.loads(result_text)
        
      # Add the original ID back so we can track it
      result_json["original_id"] = row["id"]

      # # Google Gemini API Call
      # response = model.generate_content(
      #       prompt,
      #       generation_config=genai.GenerationConfig(
      #           response_mime_type="application/json",
      #           temperature=0.0
      #       )
      #   )
      
      # # Parse the response
      # result_json = json.loads(response.text)
      # result_json["original_id"] = row.get("id")
      
      return result_json

   except Exception as e:
      print(f"Error evaluating ID {row.get('id', 'Unknown')}: {e}")
      return None

def calculate_averages(results):
   """Calculates average scores and returns them as a dictionary."""
   metrics = ["factual_accuracy", "entity_recall", "review_enrichment"]
   stats = {}

   for m in metrics:
      # Extract scores for this metric across all results
      values = [res["scores"][m] for res in results if "scores" in res and m in res["scores"]]
      
      if values:
         avg = np.mean(values)
         stats[m] = round(avg, 2) # Store in dict
         print(f"{m.replace('_', ' ').title()}: {avg:.2f} / 5.0")
      else:
         stats[m] = 0
         print(f"{m}: No data")
   
   return stats


def main():
   # Load Data
   input_data = load_data(INPUT_FILE_PATH)
   if not input_data:
      return

   results = []
   
   print(f"Starting evaluation")

   # Iterate and Evaluate
   for i, row in enumerate(input_data):
      print(f"[{i+1}/{len(input_data)}] Evaluating ID {row.get('id')}...")
      eval_result = evaluate_answer(row)
      
      if eval_result:
         results.append(eval_result)

   # Calculate Stats and Prepare Final Output
   final_output = {
      "summary_metrics": {},
      "detailed_results": results
   }

   if results:
      # Capture the returned dictionary
      avg_scores = calculate_averages(results)
      final_output["summary_metrics"] = avg_scores

   # Save results to file
   os.makedirs(os.path.dirname(OUTPUT_FILE_PATH), exist_ok=True)
   
   with open(OUTPUT_FILE_PATH, "w", encoding="utf-8") as f:
      json.dump(final_output, f, indent=4)

   print(f"Evaluation saved to: {OUTPUT_FILE_PATH}")

if __name__ == "__main__":
   main()