import streamlit as st
import os
import base64
from PIL import Image
import io
import tempfile
from datetime import datetime
import requests

# Import our simplified utility module
from simple_chat_utils import (
    simple_chat_response, 
    process_image_basic, 
    answer_simple_question,
    search_images_simple
)

# Page configuration
st.set_page_config(
    page_title="Multi-Modal AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_context" not in st.session_state:
    st.session_state.conversation_context = []
if "current_image_info" not in st.session_state:
    st.session_state.current_image_info = None

def display_message(message):
    """Display a chat message with proper formatting"""
    if message["role"] == "user":
        with st.chat_message("user"):
            if message["type"] == "text":
                st.write(message["content"])
            elif message["type"] == "image":
                st.image(message["image"], caption=message.get("caption", ""), width=300)
                if message.get("content"):
                    st.write(message["content"])
            elif message["type"] == "voice":
                st.write(f"🎤 Voice message: {message['content']}")
    else:
        with st.chat_message("assistant"):
            st.write(message["content"])
            if message.get("image_urls"):
                st.write("**Related image:**")
                for img_url in message["image_urls"]:
                    try:
                        st.image(img_url, width=300)
                    except:
                        st.write(f"Image URL: {img_url}")

def process_uploaded_image(uploaded_file):
    """Process uploaded image with basic analysis"""
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name
        
        try:
            # Analyze image
            image_info = process_image_basic(temp_path)
            
            return image_info, temp_path
        except Exception as e:
            st.error(f"Error processing image: {str(e)}")
            return None, None
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.unlink(temp_path)

def handle_audio_upload():
    """Handle audio file upload (simplified version)"""
    st.write("🎤 Voice Input (Upload Audio File)")
    
    # File upload for audio
    audio_file = st.file_uploader("Upload an audio file", type=["wav", "mp3", "m4a", "ogg"])
    if audio_file:
        st.audio(audio_file.read())
        st.warning("Note: This is a simplified version. Audio transcription requires additional AI services. For now, please describe what you said in the audio.")
        
        # Allow user to type what they said
        transcription = st.text_input("What did you say in the audio?")
        return transcription if transcription else None
    
    return None

def main():
    # Title and description
    st.title("🤖 Multi-Modal AI Assistant (Open Source)")
    st.write("Chat with an AI assistant that can process text and analyze images using open-source tools!")
    
    # Information box
    st.info("""
    🆓 **Open Source Version Features:**
    • Text conversations with keyword-based responses
    • Basic image analysis (size, format, properties)
    • Simple image search
    • Audio file playback (transcription requires manual input)
    • No API keys required!
    """)
    
    # Sidebar for additional features
    with st.sidebar:
        st.header("Features")
        st.write("✨ Text conversations")
        st.write("🖼️ Basic image analysis")
        st.write("🎤 Audio file upload")
        st.write("🔍 Simple image search")
        
        # Clear conversation button
        if st.button("Clear Conversation"):
            st.session_state.messages = []
            st.session_state.conversation_context = []
            st.session_state.current_image_info = None
            st.rerun()
        
        # Image search section
        st.header("Image Search")
        search_query = st.text_input("Search for images:")
        if st.button("Search Images") and search_query:
            with st.spinner("Searching for images..."):
                try:
                    image_urls = search_images_simple(search_query)
                    if image_urls:
                        st.success(f"Found image for '{search_query}'")
                        for url in image_urls:
                            st.image(url, caption=f"Search result for: {search_query}", width=200)
                    else:
                        st.warning("No images found for that search term.")
                except Exception as e:
                    st.error(f"Error searching images: {str(e)}")

    # Display chat messages
    for message in st.session_state.messages:
        display_message(message)

    # Input section
    st.header("Input")
    
    # Create tabs for different input types
    text_tab, image_tab, audio_tab = st.tabs(["💬 Text", "🖼️ Image", "🎤 Audio"])
    
    with text_tab:
        # Text input
        user_input = st.chat_input("Type your message here...")
        if user_input:
            # Add user message
            st.session_state.messages.append({
                "role": "user",
                "type": "text",
                "content": user_input,
                "timestamp": datetime.now()
            })
            
            # Generate AI response
            with st.spinner("Thinking..."):
                try:
                    # Get context
                    context = st.session_state.conversation_context.copy()
                    if st.session_state.current_image_info:
                        context.append(f"Current image: {st.session_state.current_image_info.get('description', '')}")
                    
                    response = simple_chat_response(user_input, context)
                    
                    # Add AI response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "type": "text",
                        "content": response,
                        "timestamp": datetime.now()
                    })
                    
                    # Update conversation context
                    st.session_state.conversation_context.append(f"User: {user_input}")
                    st.session_state.conversation_context.append(f"Assistant: {response}")
                    
                    # Keep only last 10 exchanges for context
                    if len(st.session_state.conversation_context) > 20:
                        st.session_state.conversation_context = st.session_state.conversation_context[-20:]
                
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")
            
            st.rerun()
    
    with image_tab:
        # Image input
        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "gif", "bmp"])
        image_question = st.text_input("Ask a question about the image (optional):")
        
        if uploaded_file:
            # Display uploaded image
            st.image(uploaded_file, caption="Uploaded Image", width=400)
            
            if st.button("Analyze Image"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Process image
                        image_info, temp_path = process_uploaded_image(uploaded_file)
                        
                        if image_info and 'error' not in image_info:
                            st.session_state.current_image_info = image_info
                            
                            # Prepare response content
                            response_content = f"📸 **Image Analysis Results:**\n\n"
                            response_content += f"**File:** {image_info.get('filename', 'Unknown')}\n"
                            response_content += f"**Format:** {image_info.get('format', 'Unknown')}\n"
                            response_content += f"**Size:** {image_info.get('width', 0)} × {image_info.get('height', 0)} pixels\n"
                            response_content += f"**Aspect Ratio:** {image_info.get('aspect', 'Unknown')}\n"
                            response_content += f"**Color Mode:** {image_info.get('mode', 'Unknown')}\n"
                            response_content += f"**File Size:** {image_info.get('file_size', 0):,} bytes\n\n"
                            response_content += f"**Description:** {image_info.get('description', 'Basic image file')}\n\n"
                            
                            # If there's a question, answer it
                            if image_question:
                                answer = answer_simple_question(image_info, image_question)
                                response_content += f"**Your Question:** {image_question}\n"
                                response_content += f"**Answer:** {answer}\n\n"
                            
                            # Add messages
                            st.session_state.messages.append({
                                "role": "user",
                                "type": "image",
                                "content": image_question if image_question else "Please analyze this image",
                                "image": uploaded_file,
                                "caption": image_info.get('description', ''),
                                "timestamp": datetime.now()
                            })
                            
                            st.session_state.messages.append({
                                "role": "assistant",
                                "type": "text",
                                "content": response_content,
                                "timestamp": datetime.now()
                            })
                            
                            # Update context
                            st.session_state.conversation_context.append(f"User uploaded image: {image_info.get('description', '')}")
                            st.session_state.conversation_context.append(f"Assistant: Analyzed image properties")
                        
                        else:
                            st.error(f"Error: {image_info.get('error', 'Unknown error processing image')}")
                    
                    except Exception as e:
                        st.error(f"Error analyzing image: {str(e)}")
                
                st.rerun()
    
    with audio_tab:
        # Audio input
        transcription = handle_audio_upload()
        
        if transcription:
            # Add voice message
            st.session_state.messages.append({
                "role": "user",
                "type": "voice",
                "content": transcription,
                "timestamp": datetime.now()
            })
            
            # Generate AI response
            with st.spinner("Processing voice input..."):
                try:
                    context = st.session_state.conversation_context.copy()
                    if st.session_state.current_image_info:
                        context.append(f"Current image: {st.session_state.current_image_info.get('description', '')}")
                    
                    response = simple_chat_response(transcription, context)
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "type": "text",
                        "content": response,
                        "timestamp": datetime.now()
                    })
                    
                    # Update conversation context
                    st.session_state.conversation_context.append(f"User (voice): {transcription}")
                    st.session_state.conversation_context.append(f"Assistant: {response}")
                
                except Exception as e:
                    st.error(f"Error processing voice input: {str(e)}")
            
            st.rerun()

if __name__ == "__main__":
    main()