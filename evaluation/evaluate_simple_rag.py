import time
from simple_rag import * 
import json 
eval_dataset = json.load(open("eval_dataset.json"))

results = []

# Loop through evaluation dataset
for example in eval_dataset:
    question = example["question"]
    print(f"Question: {question}")
    time.sleep(70) # Sleep for 70 seconds to avoid rate limits
    generated_answer = answer_question(question)
    results.append({
        "id": example["id"],
        "question": question,
        "predicted_answer": generated_answer,
        "ground_truth_answer": example["answer"]
    })

# Save results to a JSON file
with open("evaluation_results.json", "w") as f:
    json.dump(results, f, indent=4)
