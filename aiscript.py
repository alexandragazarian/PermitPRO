# Make sure to install all necessary libraries first:
# pip install transformers torch scikit-learn datasets accelerate pillow

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering, TrainingArguments, Trainer
    from datasets import Dataset, DatasetDict
import numpy as np
import json
import os
import sys  # <-- NEW: For exiting on fatal errors

# --- NEW: Import the GUI ---
# We run this script, and it will launch the window from the other file.
try:
    from simple_text_window import create_text_window
except ImportError:
    print("\n--- FATAL ERROR ---")
    print("Could not find the GUI file 'simple_text_window.py'.")
    print("Please make sure both 'aiscript.py' and 'simple_text_window.py' are in the same folder.")
    print("-------------------\n")
    sys.exit(1)


class DocumentQASystem:
    """
    A class that encapsulates a document-based Question-Answering system.
    ...
    """
    def __init__(self, model_name="deepset/roberta-base-squad2"):
        """
        Initializes the Question-Answering pipeline and the document retriever.
        """
        print("Initializing DocumentQASystem...")
        
        # --- NEW: Check for required libraries ---
        try:
            from transformers import pipeline
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as e:
            print("\n--- FATAL ERROR: Missing Libraries ---")
            print(f"Failed to import a required library: {e.name}")
            print("\nPlease make sure you have installed all dependencies:")
            print("  pip install transformers torch scikit-learn datasets accelerate pillow")
            print("--------------------------------------\n")
            sys.exit(1)
            
        # Check if the model_name is a local path
        if os.path.isdir(model_name):
            print(f"Loading fine-tuned model from local path: {model_name}")
        else:
            print(f"Loading pre-trained model from Hugging Face: {model_name}")
        
        try:
            self.qa_pipeline = pipeline("question-answering", model=model_name, tokenizer=model_name)
        except Exception as e:
            print(f"\n--- FATAL ERROR: Model Loading Failed ---")
            print(f"Could not load the model '{model_name}'.")
            print("Are you connected to the internet? Or is the local path correct?")
            print(f"Error details: {e}")
            print("-----------------------------------------\n")
            sys.exit(1)

        self.vectorizer = TfidfVectorizer()
        self.document_chunks = []
        self.chunk_vectors = None
        print("System ready.")

    def load_and_process_json(self, file_path, encoding="utf-8"):
        """
        Loads a SQuAD-formatted JSON file, extracts the context paragraphs,
        and vectorizes them for searching.
        """
        print(f"\n--- Loading JSON Data ---")
        
        # --- NEW: Check if file exists ---
        if not os.path.exists(file_path):
            print(f"\n--- FATAL ERROR: File Not Found ---")
            print(f"The data file was not found at the path: {file_path}")
            print("Please make sure 'training_data.json' is in the same folder as this script.")
            print("-----------------------------------\n")
            raise FileNotFoundError(f"Data file not found: {file_path}")

        print(f"Attempting to load data from: {file_path}")
        with open(file_path, "r", encoding=encoding) as file:
            squad_data = json.load(file)
        print("JSON file loaded successfully.")

        print("Extracting context chunks from JSON data...")
        try:
            paragraphs = squad_data['data'][0]['paragraphs']
            self.document_chunks = [p['context'] for p in paragraphs]
        except (KeyError, IndexError) as e:
            print(f"\n--- FATAL ERROR: JSON Parse Error ---")
            print("Could not parse the JSON file. Ensure it has the correct SQuAD format.")
            print("It should look like: {'data': [{'paragraphs': [{'context': '...', 'qas': [...]}]}]}")
            print(f"Error details: {e}")
            print("--------------------------------------\n")
            return

        if not self.document_chunks:
            print("WARNING: No context paragraphs found in the JSON file. The AI will not have any knowledge.")
            return

        print(f"Successfully extracted {len(self.document_chunks)} context chunks.")
        
        print("Vectorizing document chunks for searching...")
        self.chunk_vectors = self.vectorizer.fit_transform(self.document_chunks)
        print("Data processed and ready for questions.")
        print("------------------------")

    def find_most_relevant_context(self, question):
        """
        Finds the most relevant document chunk for a given question.
        """
        print(f"\nINFO [AI Backend]: Searching for context for: '{question}'")
        if self.chunk_vectors is None or len(self.document_chunks) == 0:
            print("ERROR [AI Backend]: Document not loaded. Please call load_and_process_json() first.")
            return None

        from sklearn.metrics.pairwise import cosine_similarity

        question_vector = self.vectorizer.transform([question])
        cosine_similarities = cosine_similarity(question_vector, self.chunk_vectors).flatten()
        most_relevant_chunk_index = np.argmax(cosine_similarities)
        highest_score = cosine_similarities[most_relevant_chunk_index]
        print(f"INFO [AI Backend]: Found chunk (index {most_relevant_chunk_index}) with score {highest_score:.4f}.")
        
        return self.document_chunks[most_relevant_chunk_index]

    def answer_question(self, question):
        """
        Orchestrates finding the context and extracting the answer.
        """
        print(f"INFO [AI Backend]: Received question: '{question}'")
        
        best_context = self.find_most_relevant_context(question)
        
        if best_context is None:
            print("ERROR [AI Backend]: No document loaded. Returning error message.")
            return "Could not find an answer because no document is loaded."

        print("INFO [AI Backend]: Running QA model on the context...")
        result = self.qa_pipeline(question=question, context=best_context)
        print(f"INFO [AI Backend]: Model confidence: {result['score']:.4f}")
        
        if result['score'] > 0.1: # Confidence threshold
             print(f"INFO [AI Backend]: Returning answer: {result['answer']}")
             return result['answer']
        else:
             print("INFO [AI Backend]: Confidence score below 0.1. Returning default message.")
             return "I couldn't find a specific answer in the document."

# --- Functions for Fine-Tuning (Unchanged) ---

def prepare_dataset(file_path):
    """Loads the JSON file and converts it into the Hugging Face Dataset format."""
    print(f"Loading and preparing dataset from: {file_path}")
    with open(file_path, 'r') as f:
        squad_data = json.load(f)
    
    examples = []
    for article in squad_data['data']:
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            for qa in paragraph['qas']:
                examples.append({
                    'id': qa['id'],
                    'title': 'Cell Biology',
                    'context': context,
                    'question': qa['question'],
                    'answers': qa['answers']
                })
    
    from datasets import Dataset, DatasetDict
    dataset = Dataset.from_list(examples)
    return DatasetDict({'train': dataset})

def preprocess_function(examples, tokenizer):
    """Tokenizes the questions and contexts for the model."""
    questions = [q.strip() for q in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=384,
        truncation="only_second",
        return_offsets_mapping=True,
        padding="max_length",
    )
    offset_mapping = inputs.pop("offset_mapping")
    answers = examples["answers"]
    start_positions = []
    end_positions = []

    for i, offset in enumerate(offset_mapping):
        answer = answers[i][0]
        start_char = answer["answer_start"]
        end_char = start_char + len(answer["text"])
        sequence_ids = inputs.sequence_ids(i)
        idx = 0
        while sequence_ids[idx] != 1:
            idx += 1
        context_start = idx
        while sequence_ids[idx] == 1:
            idx += 1
        context_end = idx - 1
        if offset[context_start][0] > end_char or offset[context_end][1] < start_char:
            start_positions.append(0)
            end_positions.append(0)
        else:
            idx = context_start
            while idx <= context_end and offset[idx][0] <= start_char:
                idx += 1
            start_positions.append(idx - 1)
            idx = context_end
            while idx >= context_start and offset[idx][1] >= end_char:
                idx -= 1
            end_positions.append(idx + 1)
    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs

def fine_tune_model(json_path, base_model_name, new_model_directory):
    """Main function to orchestrate the fine-tuning process."""
    print("\n--- Starting Model Fine-Tuning ---")
    try:
        from transformers import AutoTokenizer, AutoModelForQuestionAnswering, TrainingArguments, Trainer
    except ImportError as e:
        print(f"\n--- FATAL ERROR: Missing Training Libraries ---")
        print(f"Failed to import a required library: {e.name}")
        print("\nPlease make sure you have installed all dependencies:")
        print("  pip install transformers torch scikit-learn datasets accelerate")
        print("--------------------------------------------\n")
        sys.exit(1)

    raw_datasets = prepare_dataset(json_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenized_datasets = raw_datasets.map(
        lambda ex: preprocess_function(ex, tokenizer),
        batched=True, remove_columns=raw_datasets["train"].column_names
    )
    model = AutoModelForQuestionAnswering.from_pretrained(base_model_name)
    training_args = TrainingArguments(
        output_dir=new_model_directory,
        learning_rate=2e-5,
        num_train_epochs=3,
        weight_decay=0.01,
        per_device_train_batch_size=4,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
    )
    print("\n--- Starting Training ---")
    trainer.train()
    print("--- Training Finished ---")
    print(f"Saving fine-tuned model to: '{new_model_directory}'")
    trainer.save_model(new_model_directory)
    tokenizer.save_pretrained(new_model_directory)
    print("Model saved successfully.")

# --- MODIFIED: Main execution block (Automatic 'ask' mode) ---
if __name__ == "__main__":
    json_data_path = "training_data.json" 

    # --- REMOVED: Mode selection prompt ---
    # The script now automatically runs in 'ask' mode with a prioritized model path.

    try:
        # Determine the model path automatically:
        # 1. Check for the local fine-tuned model first.
        # 2. Fall back to the default Hugging Face model if the local one doesn't exist.
        if os.path.isdir("my-finetuned-qa-model"):
            model_path = "my-finetuned-qa-model"
            print(f"Automatically loading local fine-tuned model: '{model_path}'")
        else:
            model_path = "deepset/roberta-base-squad2"
            print(f"Automatically loading default Hugging Face model: '{model_path}'")
        
        # 1. Initialize the AI system
        qa_system = DocumentQASystem(model_name=model_path)
        
        # 2. Load the data
        qa_system.load_and_process_json(json_data_path)
        
        # 3. LAUNCH THE GUI
        print("\nAI system loaded. Launching chat window...")
        create_text_window(qa_system_instance=qa_system)
        
        print("GUI window closed. Exiting application.")

    except FileNotFoundError:
        # Catch FileNotFoundError if load_and_process_json raises it
        print(f"\nERROR: The file was not found at the path: {json_data_path}")
        print("Please make sure 'training_data.json' is in the same folder as this script.")
    except Exception as e:
        print(f"\n--- An unexpected error occurred in the main execution block ---")
        print(f"Error details: {e}")
        import traceback
        traceback.print_exc()
        print("----------------------------------------------------------------\n")