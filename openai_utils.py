import os
import json
from openai import OpenAI

# the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
# do not change this unless explicitly requested by the user
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")
client = OpenAI(api_key=OPENAI_API_KEY)


def chat_with_context(message: str, context: list = None) -> str:
    """
    Generate a conversational response using OpenAI with context awareness
    """
    try:
        messages = [
            {
                "role": "system",
                "content": "You are a helpful multi-modal AI assistant. You can understand and respond to text, images, and voice inputs. "
                          "Provide helpful, accurate, and engaging responses. When discussing images, reference the visual content appropriately."
            }
        ]
        
        # Add context from previous conversation
        if context:
            context_str = "\n".join(context[-10:])  # Last 10 exchanges
            messages.append({
                "role": "system",
                "content": f"Previous conversation context:\n{context_str}"
            })
        
        messages.append({
            "role": "user",
            "content": message
        })
        
        response = client.chat.completions.create(
            model="gpt-4o",  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024
            messages=messages,
            max_tokens=500,
            temperature=0.7
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        return f"Sorry, I encountered an error: {str(e)}. Please check your OpenAI API key and try again."


def analyze_image_with_openai(base64_image: str) -> str:
    """
    Analyze an image using OpenAI's vision capabilities
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Analyze this image in detail. Describe the key elements, objects, people, activities, "
                                   "setting, mood, and any other notable aspects. Be descriptive but concise."
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=300
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error analyzing image: {str(e)}"


def generate_contextual_response(user_message: str, image_caption: str = None, conversation_history: list = None) -> str:
    """
    Generate a response that takes into account both text input and image context
    """
    try:
        system_prompt = "You are a multi-modal AI assistant capable of understanding text, images, and voice inputs. "
        system_prompt += "Provide helpful and contextually aware responses."
        
        if image_caption:
            system_prompt += f" The user has shared an image with the following description: {image_caption}"
        
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history
        if conversation_history:
            for msg in conversation_history[-6:]:  # Last 6 messages
                messages.append(msg)
        
        messages.append({"role": "user", "content": user_message})
        
        response = client.chat.completions.create(
            model="gpt-4o",  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024
            messages=messages,
            max_tokens=400,
            temperature=0.7
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        return f"I apologize, but I encountered an error: {str(e)}"
