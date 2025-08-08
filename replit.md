# Multi-Modal AI Assistant

## Overview

This is a Streamlit-based multi-modal AI assistant that integrates multiple AI technologies to provide comprehensive image and text understanding capabilities. The application combines computer vision models (BLIP, CLIP), conversational AI (OpenAI GPT-4), speech processing (OpenAI Whisper), and image search functionality (Pexels API) to create an interactive assistant that can process text, images, and voice inputs.

The system enables users to upload images, ask questions about visual content, search for related images, engage in contextual conversations, and interact through voice commands. It's designed as a unified interface that demonstrates the integration of various AI modalities in a single application.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Framework**: Web-based user interface with chat-style interaction
- **Session State Management**: Maintains conversation history, current images, and analysis results across user interactions
- **Multi-Modal Input Support**: Handles text input, image uploads, and voice recordings through Streamlit components
- **Real-time Display**: Shows chat messages, images, and search results with proper formatting and organization

### Backend Architecture
- **Modular Design**: Functionality is split across specialized utility modules for maintainability and separation of concerns
- **AI Model Integration**: Multiple AI models are loaded and managed independently to avoid conflicts
- **Context-Aware Processing**: Maintains conversation context and image analysis state for coherent multi-turn interactions
- **Error Handling**: Graceful degradation when API keys are missing or services are unavailable

### Computer Vision Pipeline
- **BLIP Models**: Two specialized models for image captioning and visual question answering
- **CLIP Integration**: OpenAI's CLIP model for image-text similarity and semantic search
- **Image Processing**: PIL-based image handling with format standardization and preprocessing
- **Vector Database**: ChromaDB for storing and querying image embeddings

### Conversational AI System
- **OpenAI GPT-4o**: Latest model for natural language understanding and generation
- **Context Management**: Maintains conversation history and integrates visual context into responses
- **Multi-Modal Understanding**: Combines text, image, and voice inputs for comprehensive responses

### Speech Processing
- **OpenAI Whisper**: Speech-to-text transcription for voice input processing
- **Text-to-Speech**: OpenAI TTS for voice output generation
- **Audio File Handling**: Temporary file management for audio processing

### Image Search and Discovery
- **Pexels API Integration**: External image search with high-quality stock photography
- **Semantic Search**: CLIP-based similarity matching for finding relevant images
- **Local Image Storage**: Downloaded images are cached locally for embedding generation
- **Embedding Storage**: Vector embeddings stored in ChromaDB for efficient similarity search

### Data Storage Strategy
- **In-Memory State**: Streamlit session state for temporary data during user sessions
- **Vector Database**: ChromaDB for persistent image embeddings and similarity search
- **Local File System**: Temporary storage for downloaded images and audio files
- **No Persistent Database**: Application doesn't require traditional database storage

### Model Management
- **Global Model Loading**: AI models are loaded once at module import to avoid repeated initialization
- **Device Optimization**: Automatic GPU/CPU selection based on hardware availability
- **Memory Efficiency**: Models are shared across functions to minimize memory footprint

## External Dependencies

### AI Model Providers
- **OpenAI API**: GPT-4o for conversational AI, Whisper for speech-to-text, TTS for voice synthesis
- **Hugging Face Transformers**: BLIP models for image captioning and visual question answering
- **OpenAI CLIP**: Pre-trained vision-language model for image-text understanding

### Third-Party Services
- **Pexels API**: Stock photography search and retrieval service
- **ChromaDB**: Vector database for embedding storage and similarity search

### Python Libraries
- **Streamlit**: Web application framework for the user interface
- **PyTorch**: Deep learning framework for model inference
- **Transformers**: Hugging Face library for BLIP model integration
- **Pillow (PIL)**: Image processing and format conversion
- **Requests**: HTTP client for API communications

### Development Tools
- **Temporary File Handling**: Python tempfile for managing temporary audio and image files
- **Base64 Encoding**: For image data transmission to OpenAI Vision API
- **Environment Variables**: Secure API key management through OS environment