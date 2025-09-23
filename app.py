import random
import numpy as np
import torch
from chatterbox.src.chatterbox.tts import ChatterboxTTS
import gradio as gr
import spaces

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Running on device: {DEVICE}")

# --- Global Model Initialization ---
MODEL = None

def get_or_load_model():
    """Loads the ChatterboxTTS model if it hasn't been loaded already,
    and ensures it's on the correct device."""
    global MODEL
    if MODEL is None:
        print("Model not loaded, initializing...")
        try:
            MODEL = ChatterboxTTS.from_pretrained(DEVICE)
            if hasattr(MODEL, 'to') and str(MODEL.device) != DEVICE:
                MODEL.to(DEVICE)
            print(f"Model loaded successfully. Internal device: {getattr(MODEL, 'device', 'N/A')}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    return MODEL

# Attempt to load the model at startup.
try:
    get_or_load_model()
except Exception as e:
    print(f"CRITICAL: Failed to load model on startup. Application may not function. Error: {e}")

def set_seed(seed: int):
    """Sets the random seed for reproducibility across torch, numpy, and random."""
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

def smart_chunk_text(text: str, target_chunk_size: int = 2000) -> list[str]:
    """
    Split text into larger chunks at natural boundaries for better TTS processing.
    
    Args:
        text (str): The text to chunk
        target_chunk_size (int): Target characters per chunk (will find best boundary near this)
        
    Returns:
        list[str]: List of text chunks split at natural boundaries
    """
    if len(text) <= target_chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        # Calculate the ideal end position
        ideal_end = start + target_chunk_size
        
        if ideal_end >= len(text):
            # Last chunk - take everything remaining
            chunks.append(text[start:].strip())
            break
        
        # Look for the best place to split within a reasonable range
        search_start = ideal_end - 200  # Look 200 chars before ideal point
        search_end = min(ideal_end + 200, len(text))  # Look 200 chars after
        
        best_split = ideal_end
        
        # Priority 1: Look for paragraph breaks (double newlines)
        paragraph_break = text.rfind('\n\n', search_start, search_end)
        if paragraph_break != -1:
            best_split = paragraph_break + 2
        else:
            # Priority 2: Look for sentence endings with proper punctuation
            for punct in ['. ', '! ', '? ']:
                sentence_end = text.rfind(punct, search_start, search_end)
                if sentence_end != -1:
                    best_split = sentence_end + len(punct)
                    break
            else:
                # Priority 3: Look for other punctuation with breathing room
                for punct in [': ', '; ', ', ']:
                    punct_pos = text.rfind(punct, search_start, search_end)
                    if punct_pos != -1:
                        best_split = punct_pos + len(punct)
                        break
                else:
                    # Priority 4: Look for single newlines
                    newline_pos = text.rfind('\n', search_start, search_end)
                    if newline_pos != -1:
                        best_split = newline_pos + 1
                    else:
                        # Priority 5: Find a word boundary (space)
                        space_pos = text.rfind(' ', search_start, search_end)
                        if space_pos != -1:
                            best_split = space_pos + 1
        
        chunks.append(text[start:best_split].strip())
        start = best_split
    
    # Remove any empty chunks
    chunks = [chunk for chunk in chunks if chunk.strip()]
    return chunks

@spaces.GPU
def generate_tts_audio(
    text_input: str,
    audio_prompt_path_input: str = None,
    exaggeration_input: float = 0.5,
    temperature_input: float = 0.8,
    seed_num_input: int = 0,
    cfgw_input: float = 0.5
) -> tuple[int, np.ndarray]:
    """
    Generate high-quality speech audio from text using ChatterboxTTS model with optional reference audio styling.
    Automatically chunks very long texts at natural boundaries for optimal processing.
    
    This tool synthesizes natural-sounding speech from input text. When a reference audio file 
    is provided, it captures the speaker's voice characteristics and speaking style. The generated audio 
    maintains the prosody, tone, and vocal qualities of the reference speaker, or uses default voice if no reference is provided.

    Args:
        text_input (str): The text to synthesize into speech
        audio_prompt_path_input (str, optional): File path or URL to the reference audio file that defines the target voice style. Defaults to None.
        exaggeration_input (float, optional): Controls speech expressiveness (0.25-2.0, neutral=0.5, extreme values may be unstable). Defaults to 0.5.
        temperature_input (float, optional): Controls randomness in generation (0.05-5.0, higher=more varied). Defaults to 0.8.
        seed_num_input (int, optional): Random seed for reproducible results (0 for random generation). Defaults to 0.
        cfgw_input (float, optional): CFG/Pace weight controlling generation guidance (0.2-1.0). Defaults to 0.5.

    Returns:
        tuple[int, np.ndarray]: A tuple containing the sample rate (int) and the generated audio waveform (numpy.ndarray)
    """
    current_model = get_or_load_model()

    if current_model is None:
        raise RuntimeError("TTS model is not loaded.")

    if seed_num_input != 0:
        set_seed(int(seed_num_input))

    print(f"Generating audio for text: '{text_input[:50]}...' (Length: {len(text_input)} chars)")
    
    # Handle optional audio prompt
    generate_kwargs = {
        "exaggeration": exaggeration_input,
        "temperature": temperature_input,
        "cfg_weight": cfgw_input,
    }
    
    if audio_prompt_path_input:
        generate_kwargs["audio_prompt_path"] = audio_prompt_path_input
    
    # Smart chunk the text if it's longer than 2000 characters
    if len(text_input) > 2000:
        text_chunks = smart_chunk_text(text_input, 2000)
        print(f"Processing {len(text_chunks)} chunk(s) at natural boundaries")
    else:
        text_chunks = [text_input]
        print("Processing as single chunk")
    
    # Generate audio for each chunk
    audio_segments = []
    sample_rate = None
    
    for i, chunk in enumerate(text_chunks):
        print(f"Processing chunk {i+1}/{len(text_chunks)}: {len(chunk)} chars - '{chunk[:50]}...'")
        
        wav = current_model.generate(
            chunk,
            **generate_kwargs
        )
        
        if sample_rate is None:
            sample_rate = current_model.sr
            
        audio_segments.append(wav.squeeze(0).numpy())
    
    # Concatenate all audio segments with small gaps for natural flow
    if len(audio_segments) == 1:
        final_audio = audio_segments[0]
    else:
        # Add small silence between chunks (0.3 seconds)
        silence_duration = int(0.3 * sample_rate)
        silence = np.zeros(silence_duration)
        
        final_segments = []
        for i, segment in enumerate(audio_segments):
            final_segments.append(segment)
            if i < len(audio_segments) - 1:  # Don't add silence after last segment
                final_segments.append(silence)
        
        final_audio = np.concatenate(final_segments, axis=0)
    
    print("Audio generation complete.")
    return (sample_rate, final_audio)

with gr.Blocks() as demo:
    gr.Markdown(
        """
        # Chatterbox TTS Demo
        Generate high-quality speech from text with reference audio styling.
        """
    )
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(
                value="Now let's make my mum's favourite. So three mars bars into the pan. Then we add the tuna and just stir for a bit, just let the chocolate and fish infuse. A sprinkle of olive oil and some tomato ketchup. Now smell that. Oh boy this is going to be incredible.",
                label="Text to synthesize",  # Removed "max chars 300" from label
                max_lines=5
            )
            ref_wav = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Reference Audio File (Optional)",
                value="https://storage.googleapis.com/chatterbox-demo-samples/prompts/female_shadowheart4.flac"
            )
            exaggeration = gr.Slider(
                0.25, 2, step=.05, label="Exaggeration (Neutral = 0.5, extreme values can be unstable)", value=.5
            )
            cfg_weight = gr.Slider(
                0.2, 1, step=.05, label="CFG/Pace", value=0.5
            )

            with gr.Accordion("More options", open=False):
                seed_num = gr.Number(value=0, label="Random seed (0 for random)")
                temp = gr.Slider(0.05, 5, step=.05, label="Temperature", value=.8)

            run_btn = gr.Button("Generate", variant="primary")

        with gr.Column():
            audio_output = gr.Audio(label="Output Audio")

    run_btn.click(
        fn=generate_tts_audio,
        inputs=[
            text,
            ref_wav,
            exaggeration,
            temp,
            seed_num,
            cfg_weight,
        ],
        outputs=[audio_output],
    )


demo.launch(share=True, mcp_server=True)