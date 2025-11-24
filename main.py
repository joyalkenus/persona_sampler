import pandas as pd
import os
import yaml
from dotenv import load_dotenv
from persona import PreferencePredictor, LLMInterface
from openai_llm import OpenAILLM
import time

def load_config(config_file: str = 'config1.yaml') -> dict:
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    
    # Combine persona_characteristics with system_prompt_template
    config['system_prompt'] = config['system_prompt_template'].format(
        persona_characteristics=config['persona_characteristics']
    )
    
    return config

def process_csv(config: dict, llm: LLMInterface):
    predictor = PreferencePredictor(llm)

    # Load your dataset
    df = pd.read_csv(config['input_file'])

    # Check if 'title' column exists
    if 'title' not in df.columns:
        raise KeyError("The input CSV file must contain a 'title' column.")

    # Add an index column if not present
    if 'Index' not in df.columns:
        df.reset_index(inplace=True)
        df.rename(columns={'index': 'Index'}, inplace=True)

    results = []    
    max_rows = min(config['samples'], len(df))
    
    try:
        for i in range(0, max_rows, config['batch_size']):
            batch = df.iloc[i:i + config['batch_size']]
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    result_batch = predictor.predict_batch(batch)
                    results.append(result_batch)
                    print(f"Processed batch {i // config['batch_size'] + 1}")
                    break
                except Exception as e:
                    print(f"Error processing batch (attempt {attempt + 1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        print("Retrying...")
                        time.sleep(2)
                    else:
                        print(f"Failed to process batch after {max_retries} attempts. Skipping...")
                        batch.loc[:, 'Preference'] = None
                        results.append(batch)
    except KeyboardInterrupt:
        print("Program interrupted. Saving progress so far...")
    except Exception as e:
        print(f"Fatal error occurred: {e}")
    finally:
        if results:
            final_df = pd.concat(results, ignore_index=True)
        else:
            final_df = df
        final_df.to_csv(config['output_file'], index=False)
        print(f"All processed batches saved to '{config['output_file']}'")

if __name__ == "__main__":
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    
    config = load_config()
    
    llm = OpenAILLM(api_key, model=config['model'], system_prompt=config['system_prompt'], prompt=config['prompt'])
    process_csv(config, llm)