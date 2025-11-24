from typing import List, Dict
from openai import OpenAI
from pydantic import BaseModel
from persona import LLMInterface


class PostRatingSchema(BaseModel):
    index: List[int]
    ratings: List[int]


class GPT5LLM(LLMInterface):
    """
    LLM implementation using the new OpenAI Responses API with structured outputs.
    Compatible with GPT-5 mini, GPT-5.1, and other models supporting the Responses API.
    """

    def __init__(self, api_key: str, model: str = "gpt-5-mini", system_prompt: str = None, prompt: str = None):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.system_prompt = system_prompt
        self.prompt = prompt
        self.message_history = []

    def predict_preferences(self, inputs: List[str], indices: List[int]) -> Dict[str, List[int]]:
        # Truncate each input to 500 characters and format with index
        numbered_inputs = [f"{indices[i]}. {str(text)[:500]}" for i, text in enumerate(inputs)]
        user_prompt = "Make sure to rate each post based on the persona you are imagining when rating.\n" + self.prompt + "\n".join(numbered_inputs)

        # Clear history if it's getting too long
        if len(self.message_history) >= 10:
            self.clear_history()

        # Add current prompt to history
        self.message_history.append({"role": "user", "content": user_prompt})

        try:
            # Use only the last 5 messages for context
            recent_history = self.message_history[-5:] if len(self.message_history) > 5 else self.message_history

            # Build input messages with system prompt
            input_messages = [{"role": "system", "content": self.system_prompt}] + recent_history

            # Use the new Responses API with structured outputs and minimal reasoning
            response = self.client.responses.parse(
                model=self.model,
                input=input_messages,
                text_format=PostRatingSchema,
                reasoning={"effort": "low"},
            )

            # Check for incomplete response
            if response.status == "incomplete":
                reason = response.incomplete_details.reason if response.incomplete_details else "unknown"
                raise ValueError(f"Incomplete response: {reason}")

            # Check for refusal by iterating through output items
            # (output may contain ResponseReasoningItem for reasoning models)
            for item in response.output:
                if hasattr(item, 'type') and item.type == "message":
                    if hasattr(item, 'content') and item.content:
                        for content_item in item.content:
                            if hasattr(content_item, 'type') and content_item.type == "refusal":
                                raise ValueError(f"Model refused request: {content_item.refusal}")

            # Get parsed response
            parsed_response = response.output_parsed

            if parsed_response is None:
                raise ValueError("No parsed response received")

            # Add assistant response to history
            self.message_history.append({"role": "assistant", "content": str(parsed_response)})
            self.message_history = self.message_history[-5:]

            # Validate response length
            if len(parsed_response.index) != len(indices) or len(parsed_response.ratings) != len(indices):
                raise ValueError(
                    f"Mismatch in returned data. Expected {len(indices)} items, "
                    f"got {len(parsed_response.index)} indices and {len(parsed_response.ratings)} ratings."
                )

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
