import pandas as pd
import os
import yaml
import argparse
from dotenv import load_dotenv
from persona import PreferencePredictor, LLMInterface
from gpt5_llm import GPT5LLM
import time


def load_config(config_file: str) -> dict:
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)

    # Combine persona_characteristics with system_prompt_template
    config['system_prompt'] = config['system_prompt_template'].format(
        persona_characteristics=config['persona_characteristics']
    )

    return config


def process_csv(config: dict, llm: LLMInterface, output_file: str = None):
    predictor = PreferencePredictor(llm)

    # Load dataset
    df = pd.read_csv(config['input_file'])

    if 'title' not in df.columns:
        raise KeyError("The input CSV file must contain a 'title' column.")

    if 'Index' not in df.columns:
        df.reset_index(inplace=True)
        df.rename(columns={'index': 'Index'}, inplace=True)

    results = []
    max_rows = min(config['samples'], len(df))
    output_path = output_file or config['output_file']

    print(f"Processing {max_rows} samples in batches of {config['batch_size']}")
    print(f"Using model: {config['model']}")
    print(f"Output file: {output_path}")
    print("-" * 50)

    try:
        for i in range(0, max_rows, config['batch_size']):
            batch = df.iloc[i:i + config['batch_size']]
            max_retries = 3

            for attempt in range(max_retries):
                try:
                    result_batch = predictor.predict_batch(batch)
                    results.append(result_batch)
                    processed = min(i + config['batch_size'], max_rows)
                    print(f"Batch {i // config['batch_size'] + 1} complete | {processed}/{max_rows} samples processed")
                    break
                except Exception as e:
                    print(f"Error processing batch (attempt {attempt + 1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        print("Retrying in 2 seconds...")
                        time.sleep(2)
                    else:
                        print(f"Failed after {max_retries} attempts. Skipping batch...")
                        batch = batch.copy()
                        batch.loc[:, 'Preference'] = None
                        results.append(batch)

    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving progress...")
    except Exception as e:
        print(f"Fatal error: {e}")
        print("Saving progress...")
    finally:
        if results:
            final_df = pd.concat(results, ignore_index=True)
            final_df.to_csv(output_path, index=False)
            print(f"\nSaved {len(final_df)} rows to '{output_path}'")
        else:
            print("No results to save.")


def run_single_config(config_file: str, model: str, samples: int):
    """Run prediction for a single config file."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment")

    config = load_config(config_file)

    # Override config values
    config['model'] = model
    config['samples'] = samples

    # Generate output filename based on config
    config_name = os.path.splitext(os.path.basename(config_file))[0]
    output_file = f"output_{config_name}_{model.replace('-', '_')}_{samples}.csv"

    print(f"\n{'=' * 60}")
    print(f"Running: {config_file}")
    print(f"Model: {model}")
    print(f"Samples: {samples}")
    print(f"{'=' * 60}\n")

    llm = GPT5LLM(
        api_key=api_key,
        model=model,
        system_prompt=config['system_prompt'],
        prompt=config['prompt']
    )

    process_csv(config, llm, output_file)


def main():
    parser = argparse.ArgumentParser(description='Run persona preference prediction with GPT-5 models')
    parser.add_argument('--configs', nargs='+', default=['config01.yaml', 'config02.yaml', 'config03.yaml'],
                        help='Config files to process')
    parser.add_argument('--model', default='gpt-5-mini',
                        help='Model to use (gpt-5-mini, gpt-5.1, etc.)')
    parser.add_argument('--samples', type=int, default=10000,
                        help='Number of samples to process per config')

    args = parser.parse_args()

    print(f"Starting persona preference prediction")
    print(f"Configs: {args.configs}")
    print(f"Model: {args.model}")
    print(f"Samples per config: {args.samples}")

    for config_file in args.configs:
        if not os.path.exists(config_file):
            print(f"Warning: Config file '{config_file}' not found. Skipping...")
            continue

        try:
            run_single_config(config_file, args.model, args.samples)
        except Exception as e:
            print(f"Error processing {config_file}: {e}")
            continue

    print("\nAll configs processed!")


if __name__ == "__main__":
    main()
