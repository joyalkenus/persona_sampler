from typing import List, Dict
from openai import OpenAI
from pydantic import BaseModel
from persona import LLMInterface

class PostRatingSchema(BaseModel):
    index: List[int]
    ratings: List[int]

class OpenAILLM(LLMInterface):
    def __init__(self, api_key: str, model: str = "gpt-4o-2024-08-06", system_prompt: str = None, prompt: str = None):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.system_prompt = system_prompt
        self.prompt = prompt
        self.message_history = []  # Initialize an empty list to store message history

    def predict_preferences(self, inputs: List[str], indices: List[int]) -> Dict[str, List[int]]:
        # Convert each input to a string to avoid slicing errors, and truncate to 500 characters
        numbered_inputs = [f"{indices[i]}. {str(text)[:500]}" for i, text in enumerate(inputs)]
        prompts = "Make sure to rate each post based on the persona you are imagining when rating.\n" + self.prompt + "\n".join(numbered_inputs)

        # Clear history if it's getting too long (optional safety measure)
        if len(self.message_history) >= 10:
            self.clear_history()

        # Add the current prompt to the message history
        self.message_history.append({"role": "user", "content": prompts})

        try:
            # Use only the last 5 messages for the API call
            recent_history = self.message_history[-5:] if len(self.message_history) > 5 else self.message_history
            messages = [{"role": "system", "content": self.system_prompt}] + recent_history

            completion = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=messages,
                response_format=PostRatingSchema,
            )

            parsed_response = completion.choices[0].message.parsed
            
            # Add the LLM's response to the message history
            self.message_history.append({"role": "assistant", "content": str(parsed_response)})
            self.message_history = self.message_history[-5:]  # Maintain max 5 messages

            # Validate the response length
            if len(parsed_response.index) != len(indices) or len(parsed_response.ratings) != len(indices):
                raise ValueError(f"Mismatch in returned data. Expected {len(indices)} items, got {len(parsed_response.index)} indices and {len(parsed_response.ratings)} ratings.")
            
            return {
                "index": parsed_response.index,
                "ratings": parsed_response.ratings
            }
        except Exception as e:
            print(f"Error in predict_preferences: {e}")
            raise

    def clear_history(self):
        """Clear the message history"""
        self.message_history = []