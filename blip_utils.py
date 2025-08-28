import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering


# Load models and processors once globally to avoid repeated loading
caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")


def generate_caption(image_path: str) -> str:
    """
    Generate a caption for the given image using BLIP
    """
    image = Image.open(image_path).convert("RGB")
    inputs = caption_processor(images=image, return_tensors="pt")
    output = caption_model.generate(**inputs)
    caption = caption_processor.decode(output[0], skip_special_tokens=True)
    return caption


def answer_question(image_path: str, question: str) -> str:
    """
    Answer a question based on the given image using BLIP
    """
    image = Image.open(image_path).convert("RGB")
    inputs = vqa_processor(image, question, return_tensors="pt")
    output = vqa_model.generate(**inputs)
    answer = vqa_processor.decode(output[0], skip_special_tokens=True)
    return answer


