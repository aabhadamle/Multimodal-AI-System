
from blip_utils import generate_caption, answer_question, image_text_matching_score

image_path = "data/img.jpg"

# Caption
caption = generate_caption(image_path)
print("🔤 Caption:", caption)

# VQA
question = "What is the child doing?"
answer = answer_question(image_path, question)
print("❓ VQA Answer:", answer)

