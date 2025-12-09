import json
import os

print("--- Starting Dataset Generation Script ---")

# This script now contains the data from your c4.md file,
# formatted into the required SQuAD (Stanford Question Answering Dataset) format.
squad_format_data = {
    "data": [
        {
            "paragraphs": [
                {
                    "context": "The cell membrane has four main components: Phospholipids, carbohydrates, proteins, and cholesterol. It is composed of a Phospholipid bilayer with hydrophobic tails inside and hydrophilic heads outside. Carbohydrates help cells recognize each other, acting as receptors or signals. Cholesterol stabilizes the membrane. Proteins can be integral (located in the interior to transport materials) or peripheral (on the exterior, can act as enzymes). All components are fluid and move around. The membrane is located between the cell wall and the cytoplasm in eukaryotic cells and its main function is controlling what goes in and out of the cell.",
                    "qas": [
                        {
                            "question": "What are the 4 components that make up the cell membrane?",
                            "id": "c4_q1",
                            "answers": [
                                {
                                    "text": "Phospholipids, carbohydrates, proteins, and cholesterol",
                                    "answer_start": 41
                                }
                            ]
                        },
                        {
                            "question": "What is the main function of the cell membrane?",
                            "id": "c4_q2",
                            "answers": [
                                {
                                    "text": "controlling what goes in and out of the cell",
                                    "answer_start": 444
                                }
                            ]
                        },
                        {
                           "question": "Where are integral proteins located?",
                           "id": "c4_q3",
                           "answers": [
                               {
                                   "text": "in the interior",
                                   "answer_start": 308
                               }
                           ]
                        }
                    ]
                },
                {
                    "context": "The cytoplasm is a jelly-like substance made of endoplasm and ectoplasm. The endoplasm is the middle of the cytoplasm, contains organelles, and is made up of the smooth and rough ER. The ectoplasm is the outer layer. The cytoplasm is located inside the cell membrane and its function is to hold all the cell's organelles and provide a medium for chemical reactions.",
                    "qas": [
                        {
                            "question": "What is the difference between endoplasm and ectoplasm?",
                            "id": "c4_q4",
                            "answers": [
                                {
                                    "text": "The endoplasm is the middle of the cytoplasm, contains organelles, and is made up of the smooth and rough ER. The ectoplasm is the outer layer.",
                                    "answer_start": 62
                                }
                            ]
                        },
                        {
                            "question": "What is the function of the cytoplasm?",
                            "id": "c4_q5",
                            "answers": [
                                {
                                    "text": "to hold all the cell's organelles and provide a medium for chemical reactions",
                                    "answer_start": 230
                                }
                            ]
                        }
                    ]
                },
                {
                    "context": "The cell wall is a structure that surrounds the plasma membrane of plant cells only. It has two main layers: the primary cell wall and the middle lamella, with a secondary cell wall sometimes forming. The primary wall contains cellulose and hemicellulose, while the secondary wall contains lignin. It regulates growth, provides support, prevents water loss, stores carbohydrates, and withstands turgor pressure. Turgor pressure is the force exerted from the contents of the cell pushing the plasma membrane against the cell wall which keeps plants rigid.",
                    "qas": [
                        {
                            "question": "What is turgor pressure?",
                            "id": "c4_q6",
                            "answers": [
                                {
                                    "text": "the force exerted from the contents of the cell pushing the plasma membrane against the cell wall which keeps plants rigid",
                                    "answer_start": 442
                                }
                            ]
                        },
                        {
                            "question": "What material is found in the secondary wall?",
                            "id": "c4_q7",
                            "answers": [
                                {
                                    "text": "lignin",
                                    "answer_start": 269
                                }
                            ]
                        }
                    ]
                },
                {
                    "context": "The cytoskeleton helps keep the cell together and helps the cell move and function. It is made of three main components: Microtubules, intermediate filaments, and microfilaments. It is found in the cytoplasm of eukaryotic and prokaryotic cells.",
                    "qas": [
                        {
                            "question": "What are the three components of the cytoskeleton?",
                            "id": "c4_q8",
                            "answers": [
                                {
                                    "text": "Microtubules, intermediate filaments, and microfilaments",
                                    "answer_start": 105
                                }
                            ]
                        },
                        {
                            "question": "What is the function of the cytoskeleton?",
                            "id": "c4_q9",
                            "answers": [
                                {
                                    "text": "helps keep the cell together and helps the cell move and function",
                                    "answer_start": 19
                                }
                            ]
                        }
                    ]
                }
            ]
        }
    ]
}
print("Formatted data structure has been loaded into memory.")

# The name of the file you will create. This will save it in the same folder as the script.
file_path = "training_data.json"
print(f"Target file for generation: '{file_path}' (in the current directory)")


# Write the formatted data to a JSON file
print(f"Attempting to write data to '{file_path}'...")
try:
    with open(file_path, "w") as f:
        json.dump(squad_format_data, f, indent=4)
    print("...Data successfully written to file.")
except Exception as e:
    print(f"An error occurred while writing the file: {e}")


print(f"\n'{file_path}' created successfully.")
print("The content has been formatted and saved to the following location:")
# os.path.abspath will show the full path to the file
print(f"-> {os.path.abspath(file_path)}")
print("\nYou can now proceed with the fine-tuning script.")
print("--- Script Finished ---")

