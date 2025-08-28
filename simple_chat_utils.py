from PIL import Image
import requests
import os
import ollama

def analyze_text_sentiment(text: str) -> str:
    """
    Simple rule-based sentiment analysis
    """
    positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'love', 'happy', 'joy']
    negative_words = ['bad', 'terrible', 'awful', 'hate', 'sad', 'angry', 'disappointed', 'frustrated']
    
    text_lower = text.lower()
    pos_count = sum(1 for word in positive_words if word in text_lower)
    neg_count = sum(1 for word in negative_words if word in text_lower)
    
    if pos_count > neg_count:
        return "positive"
    elif neg_count > pos_count:
        return "negative"
    else:
        return "neutral"

def generate_simple_caption(image_path: str) -> str:
    """
    Generate a basic caption by analyzing image properties
    """
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            mode = img.mode
            
            # Basic analysis
            if width > height:
                orientation = "landscape"
            elif height > width:
                orientation = "portrait"
            else:
                orientation = "square"
            
            # Color analysis
            if mode == 'L':
                color_info = "grayscale image"
            elif mode == 'RGB':
                color_info = "color image"
            else:
                color_info = f"{mode} image"
            
            return f"A {orientation} {color_info} with dimensions {width}x{height} pixels"
            
    except Exception as e:
        return f"Unable to analyze image: {str(e)}"
    
def ollama_output(user_input):
    # placeholder = st.empty()
    user_input = [
    {"role": "user", "content": user_input}
    ]
    partial = ""
    try:
        for chunk in ollama.chat(model="llama3.2:1b", messages=user_input, stream=True):
            partial += chunk.get("message", {}).get("content", "")
            # placeholder.markdown(partial)
    except Exception as e:
        partial = f"Ollama error: {e}"
        # placeholder.error(partial)
    return partial
        
        
def simple_chat_response(user_message: str, context: list = None) -> str:
    """
    Generate simple responses based on keywords and patterns
    """
    message_lower = user_message.lower()
    
    # Greeting responses
    if any(word in message_lower for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']):
        return "Hello! I'm your AI assistant. I can help you with text conversations and basic image analysis. How can I assist you today?"
    
    # Image-related queries
    if any(word in message_lower for word in ['image', 'picture', 'photo', 'analyze', 'describe']):
        return "I can help analyze images! Please upload an image and I'll provide basic information about it, such as its dimensions and format."
    
    # Help requests
    if any(word in message_lower for word in ['help', 'what can you do', 'capabilities']):
        return """I can help you with:
        • Text conversations and basic sentiment analysis
        • Image analysis (dimensions, format, basic properties)
        • Simple Q&A responses
        • Basic file information
        
        Just upload an image or ask me a question!"""
    
    # Sentiment analysis
    sentiment = analyze_text_sentiment(user_message)
    llm_response = ollama_output(user_message)
    
    sentiment_response = ""
    if sentiment == "positive":
        sentiment_response = "I can sense some positive vibes in your message! "
    elif sentiment == "negative":
        sentiment_response = "It seems like you might be feeling frustrated. I'm here to help! "
    
    # Default response with context
    if context and len(context) > 0:
        return f"{sentiment_response}Based on your question :{llm_response}." 
    # Could you provide more specific details about what you'd like to know?
    
    return f"{sentiment_response}That's an interesting question! {llm_response}." 

def process_image_basic(image_path: str) -> dict:
    """
    Basic image processing without ML models
    """
    try:
        with Image.open(image_path) as img:
            # Get basic image info
            info = {
                'filename': os.path.basename(image_path),
                'format': img.format,
                'mode': img.mode,
                'size': img.size,
                'width': img.size[0],
                'height': img.size[1],
            }
            
            # Calculate file size
            info['file_size'] = os.path.getsize(image_path)
            
            # Determine aspect ratio
            aspect_ratio = info['width'] / info['height']
            if abs(aspect_ratio - 1) < 0.1:
                info['aspect'] = 'square'
            elif aspect_ratio > 1.3:
                info['aspect'] = 'landscape'
            elif aspect_ratio < 0.77:
                info['aspect'] = 'portrait'
            else:
                info['aspect'] = 'roughly square'
            
            # Generate description
            info['description'] = generate_simple_caption(image_path)
            
            return info
            
    except Exception as e:
        return {'error': f"Error processing image: {str(e)}"}

def answer_simple_question(image_info: dict, question: str) -> str:
    """
    Answer basic questions about image using available info
    """
    question_lower = question.lower()
    
    if 'size' in question_lower or 'dimension' in question_lower:
        return f"The image is {image_info['width']} pixels wide and {image_info['height']} pixels tall."
    
    if 'format' in question_lower or 'type' in question_lower:
        return f"This is a {image_info.get('format', 'unknown')} format image."
    
    if 'color' in question_lower:
        mode = image_info.get('mode', 'unknown')
        if mode == 'RGB':
            return "This appears to be a color image (RGB)."
        elif mode == 'L':
            return "This is a grayscale image."
        else:
            return f"This image uses {mode} color mode."
    
    if 'orientation' in question_lower or 'aspect' in question_lower:
        return f"This image has a {image_info.get('aspect', 'unknown')} orientation."
    
    return f"Based on the image information I can see, {image_info.get('description', 'this is an image file')}. You can ask me about its size, format, or basic properties."

