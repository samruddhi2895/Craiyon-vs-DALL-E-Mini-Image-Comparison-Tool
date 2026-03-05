device = "cuda" if torch.cuda.is_available() else "cpu"

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
def prepare_image(img):
    # Convert RGBA → RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize for fair comparison
    img = img.resize((256, 256))

    return img
  def compare_images(imgA, imgB, prompt):
    try:
        imgA = prepare_image(imgA)
        imgB = prepare_image(imgB)

        # Convert to numpy for SSIM
        imgA_np = np.array(imgA)
        imgB_np = np.array(imgB)

        # SSIM (structure similarity)
        ssim_score, _ = ssim(imgA_np, imgB_np, channel_axis=2, full=True)

        # CLIP similarity with prompt
        inputsA = clip_processor(text=[prompt], images=imgA, return_tensors="pt").to(device)
        inputsB = clip_processor(text=[prompt], images=imgB, return_tensors="pt").to(device)

        scoreA = clip_model(**inputsA).logits_per_image.item()
        scoreB = clip_model(**inputsB).logits_per_image.item()
      return imgA, imgB, result_text

    except Exception as e:
        return None, None, f"❌ Error: {str(e)}"
with gr.Blocks() as demo:
    gr.Markdown("# Craiyon vs DALL·E Mini — Image Comparison Tool  \nUpload 2 images generated from the SAME prompt.")

    with gr.Row():
        imgA = gr.Image(label="Image A (Craiyon)")
        imgB = gr.Image(label="Image B (DALL·E Mini)")

    prompt = gr.Textbox(label="Prompt used", placeholder="Enter the SAME prompt you used...")

    btn = gr.Button("Analyze & Compare")

    with gr.Row():
        outA = gr.Image(label="Processed Image A")
        outB = gr.Image(label="Processed Image B")

    result = gr.Markdown()

    btn.click(compare_images, inputs=[imgA, imgB, prompt], outputs=[outA, outB, result])

demo.launch()

        result_text = f"""
