import os
from dotenv import load_dotenv
from transformers import pipeline

# Load environment variables if you have any (optional for this use case)
load_dotenv()

# Initialize the Hugging Face pipeline
# You can change the model to another if you want better results or speed
summarizer = pipeline("text-generation", model="google/flan-t5-base")  # Lightweight for CPU usage

def read_tasks(filepath):
    with open(filepath, "r") as f:
        return f.read()

def summarize_tasks(tasks):
    prompt = (
        "You are a smart task planning agent. "
        "Given a list of tasks, categorize them into 3 priority buckets:\n"
        "- High Priority\n- Medium Priority\n- Low Priority\n\n"
        f"Tasks:\n{tasks}\n\n"
        "Return the response in this format:\n"
        "High Priority:\n- task 1\nMedium Priority:\n- task 2\n"
        "Medium Priority:\n- task 1\nLow Priority:\n- task 1"
    )

    result = summarizer(prompt, max_new_tokens=100)[0]['generated_text']
    return result

if __name__ == "__main__":
    task_text = read_tasks("tasks.txt")
    summary = summarize_tasks(task_text)
    print("\n Task Summary \n")
    print("-" * 30)
    print(summary)
