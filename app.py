import streamlit as st
import os
import base64
from PIL import Image
import io
import tempfile
from datetime import datetime

# Import our utility modules
from blip_utils import generate_caption, answer_question, image_text_matching_score
from clip_utils import fetch_image_urls, search_by_text, encode_images, collection
from openai_utils import chat_with_context, analyze_image_with_openai
from speech_utils import transcribe_audio, record_audio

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
if "current_image" not in st.session_state:
    st.session_state.current_image = None
if "image_analysis" not in st.session_state:
    st.session_state.image_analysis = {}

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
            if message.get("image_results"):
                st.write("**Related images found:**")
                for img_url in message["image_results"][:3]:  # Show top 3 results
                    try:
                        st.image(img_url, width=200)
                    except:
                        st.write(f"Image URL: {img_url}")

def process_image(uploaded_file):
    """Process uploaded image with BLIP models"""
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name
        
        try:
            # Generate caption
            caption = generate_caption(temp_path)
            
            # Store image analysis
            analysis = {
                "caption": caption,
                "path": temp_path,
                "name": uploaded_file.name
            }
            
            return analysis, temp_path
        except Exception as e:
            st.error(f"Error processing image: {str(e)}")
            return None, None
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.unlink(temp_path)

def handle_voice_input():
    """Handle voice input recording and transcription"""
    st.write("🎤 Voice Input")
    
    # Simple voice recording interface
    if st.button("Start Recording", key="start_record"):
        with st.spinner("Recording... Click 'Stop Recording' when done"):
            # Note: This is a simplified implementation
            # In a real deployment, you'd use streamlit-audio-recorder or similar
            st.warning("Voice recording feature requires streamlit-audio-recorder package. For now, please use text input.")
            return None
    
    # Alternative: File upload for audio
    audio_file = st.file_uploader("Or upload an audio file", type=["wav", "mp3", "m4a"])
    if audio_file:
        try:
            # Save audio file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_file.getvalue())
                temp_audio_path = tmp_file.name
            
            # Transcribe audio
            transcription = transcribe_audio(temp_audio_path)
            
            # Clean up
            os.unlink(temp_audio_path)
            
            return transcription
        except Exception as e:
            st.error(f"Error processing audio: {str(e)}")
            return None
    
    return None

def main():
    # Title and description
    st.title("🤖 Multi-Modal AI Assistant")
    st.write("Chat with an AI assistant that understands text, images, and voice!")
    
    # Sidebar for additional features
    with st.sidebar:
        st.header("Features")
        st.write("✨ Text conversations")
        st.write("🖼️ Image analysis")
        st.write("🎤 Voice input")
        st.write("🔍 Image search")
        
        # Clear conversation button
        if st.button("Clear Conversation"):
            st.session_state.messages = []
            st.session_state.conversation_context = []
            st.session_state.current_image = None
            st.session_state.image_analysis = {}
            st.rerun()
        
        # Image search section
        st.header("Image Search")
        search_query = st.text_input("Search for images:")
        if st.button("Search Images") and search_query:
            try:
                with st.spinner("Searching for images..."):
                    # Fetch and encode images
                    image_urls = fetch_image_urls(search_query, num_images=5)
                    encode_images(image_urls)
                    st.success(f"Found and indexed {len(image_urls)} images for '{search_query}'")
            except Exception as e:
                st.error(f"Error searching images: {str(e)}")

    # Display chat messages
    for message in st.session_state.messages:
        display_message(message)

    # Input section
    st.header("Input")
    
    # Create tabs for different input types
    text_tab, image_tab, voice_tab = st.tabs(["💬 Text", "🖼️ Image", "🎤 Voice"])
    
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
                    # Add context from current image if available
                    context = st.session_state.conversation_context.copy()
                    if st.session_state.current_image and st.session_state.image_analysis:
                        context.append(f"Current image context: {st.session_state.image_analysis.get('caption', '')}")
                    
                    response = chat_with_context(user_input, context)
                    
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
        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
        image_question = st.text_input("Ask a question about the image (optional):")
        
        if uploaded_file:
            # Display uploaded image
            st.image(uploaded_file, caption="Uploaded Image", width=300)
            
            if st.button("Analyze Image"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Process image with BLIP
                        analysis, temp_path = process_image(uploaded_file)
                        
                        if analysis:
                            st.session_state.current_image = uploaded_file
                            st.session_state.image_analysis = analysis
                            
                            # Prepare response content
                            response_content = f"📸 **Image Analysis:**\n\n"
                            response_content += f"**Caption:** {analysis['caption']}\n\n"
                            
                            # If there's a question, answer it
                            if image_question and temp_path:
                                vqa_answer = answer_question(temp_path, image_question)
                                response_content += f"**Question:** {image_question}\n"
                                response_content += f"**Answer:** {vqa_answer}\n\n"
                            
                            # Also get OpenAI's analysis
                            try:
                                # Convert image to base64 for OpenAI
                                img_bytes = uploaded_file.getvalue()
                                img_base64 = base64.b64encode(img_bytes).decode()
                                openai_analysis = analyze_image_with_openai(img_base64)
                                response_content += f"**Detailed Analysis:** {openai_analysis}"
                            except Exception as e:
                                st.warning(f"OpenAI analysis not available: {str(e)}")
                            
                            # Add messages
                            st.session_state.messages.append({
                                "role": "user",
                                "type": "image",
                                "content": image_question if image_question else "Please analyze this image",
                                "image": uploaded_file,
                                "caption": analysis['caption'],
                                "timestamp": datetime.now()
                            })
                            
                            st.session_state.messages.append({
                                "role": "assistant",
                                "type": "text",
                                "content": response_content,
                                "timestamp": datetime.now()
                            })
                            
                            # Update context
                            st.session_state.conversation_context.append(f"User uploaded image: {analysis['caption']}")
                            st.session_state.conversation_context.append(f"Assistant: {response_content}")
                    
                    except Exception as e:
                        st.error(f"Error analyzing image: {str(e)}")
                
                st.rerun()
    
    with voice_tab:
        # Voice input
        transcription = handle_voice_input()
        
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
                    if st.session_state.current_image and st.session_state.image_analysis:
                        context.append(f"Current image context: {st.session_state.image_analysis.get('caption', '')}")
                    
                    response = chat_with_context(transcription, context)
                    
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
