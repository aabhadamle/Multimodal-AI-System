import streamlit as st
import os
import base64
from PIL import Image
import io
import tempfile
from datetime import datetime
import requests
from multimodal_start import print_query_results
import numpy as np
from speech_utils import record_audio, process_voice_command

# Import our simplified utility module
from simple_chat_utils import (
    simple_chat_response, 
    process_image_basic, 
)
from blip_utils import (generate_caption, answer_question)

SAVE_DIR = "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\images"

# Page configuration
st.set_page_config(
    page_title="Multi-Modal AI Assistant",
    page_icon="multimodalassist",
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
                st.write(f"Voice message: {message['content']}")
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



def main():
    st.markdown("""
    <style>
    .main .block-container {
        padding-top: 1rem;
        max-width: 1100px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Title and description
    st.title("Multi-Modal AI Assistant")
    st.write("A simple AI assistant that can process text, images, and audio files")
    
    # Information box
    st.info("Features: Text conversations, image analysis, audio file support, and image search - all free to use")
    
    # Sidebar 
    with st.sidebar:
        st.header("Controls")
        
        if st.button("Clear Conversation"):
            st.session_state.messages = []
            st.session_state.conversation_context = []
            st.session_state.current_image_info = None
            st.rerun()
        
        # Image search section
        st.header("Image Search")
        search_query = st.text_input("Search for images:")
        search_query_list = []
        search_query_list.append(search_query)
        if st.button("Search Images") and search_query:
            with st.spinner("Searching for images..."):
                try:
                    # image_urls = search_images_simple(search_query)
                    image_urls = print_query_results(search_query_list)
                    
                    # if image_urls:
                    if image_urls is not None and len(image_urls) > 0:
                        st.success(f"Found image for '{search_query}'")
                        image = Image.fromarray(image_urls)
                        # image.save("output_image.png")
                        st.image(image, caption=f"Search result for: {search_query}", width=200)
                        # for url in image_urls:
                        #     # if url.dtype != np.uint8:
                        #     #     url = (255 * (url - url.min()) / (url.max() - url.min())).astype(np.uint8)
                        #     image = Image.fromarray(url)
                        #     image.save("output_image.png")
                        #     st.image(image, caption=f"Search result for: {search_query}", width=200)
                    else:
                        st.warning("No images found for that search term.")
                except Exception as e:
                    st.error(f"Error searching images: {str(e)}")
                    
        if st.session_state.messages:
            st.header("Stats")
            st.write(f"Messages: {len(st.session_state.messages)}")
            st.write(f"Your messages: {len([m for m in st.session_state.messages if m['role'] == 'user'])}")
    if not st.session_state.messages:
        st.write("Start a conversation by typing a message, uploading an image, or using voice commands.")
        
    else:
        for message in st.session_state.messages:
            display_message(message)

    # Input section
    # st.header("")
    
    # Create tabs for different input types
    text_tab, image_tab, audio_tab = st.tabs(["Text Chat", "Image Analysis", "Voice Input"])
    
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
           
            # Generate unique filename (timestamp + original name)
            original_name = uploaded_file.name
            save_path = os.path.join(SAVE_DIR, f"{original_name}")
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            if st.button("Analyze Image"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Process image
                        image_info, temp_path = process_uploaded_image(uploaded_file)
                        
                        if image_info and 'error' not in image_info:
                            st.session_state.current_image_info = image_info
                            
                            # Prepare response content
                            response_content = f"**Image Analysis Results:**\n\n"
                            # response_content += f"**File:** {image_info.get('filename', 'Unknown')}\n"
                            # response_content += f"**Format:** {image_info.get('format', 'Unknown')}\n"
                            response_content += f"**Size:** {image_info.get('width', 0)} × {image_info.get('height', 0)} pixels\n"
                            response_content += f"**Aspect Ratio:** {image_info.get('aspect', 'Unknown')}\n"
                            response_content += f"**Color Mode:** {image_info.get('mode', 'Unknown')}\n"
                            response_content += f"**File Size:** {image_info.get('file_size', 0):,} bytes\n\n"
                            response_content += f"**Description:** {image_info.get('description', 'Basic image file')}\n\n"
                            response_content += f"**Caption:** {generate_caption(save_path)}\n\n"
                            # If there's a question, answer it
                            if image_question:
                                answer = answer_question(save_path, image_question)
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
        audio_data = record_audio()

        if audio_data:
            st.info("Transcribing your voice...")
            result = process_voice_command(audio_data)

            if result["error"]:
                st.error(result["error"])
            else:
                transcription = result["text"]

                # Store voice message in chat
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