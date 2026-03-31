import io
import os
import torch

os.environ['VLLM_USE_V1'] = '0'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
from argparse import ArgumentParser

import gradio as gr
import gradio.processing_utils as processing_utils
import numpy as np
import soundfile as sf

from gradio_client import utils as client_utils
from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeProcessor


def _load_model_processor(args):
    # Check if flash-attn2 flag is enabled and load model accordingly
    # THIS FUNCTION IS UNCHANGED
    if args.use_transformers:
        from transformers import Qwen3OmniMoeForConditionalGeneration
        if args.flash_attn2:
            model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(args.checkpoint_path,
                                                                        dtype='auto',
                                                                        attn_implementation='flash_attention_2',
                                                                        device_map="auto")
        else:
            model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(args.checkpoint_path, device_map="auto", dtype='auto')
    else:
        from vllm import LLM
        model = LLM(
            model=args.checkpoint_path, trust_remote_code=True, gpu_memory_utilization=0.95,
            tensor_parallel_size=torch.cuda.device_count(),
            limit_mm_per_prompt={'image': 1, 'video': 5, 'audio': 10},
            max_num_seqs=1,
            max_model_len=32768,
            seed=1234,
        )

    processor = Qwen3OmniMoeProcessor.from_pretrained(args.checkpoint_path)
    return model, processor

def _launch_demo(args, model, processor):
    # --- Start of Function: UNCHANGED settings ---
    # Voice settings
    VOICE_LIST = ['Chelsie', 'Ethan', 'Aiden']
    DEFAULT_VOICE = 'Chelsie'
    default_system_prompt = ''
    spoken_assistant_prompt = """You are a virtual voice assistant with no gender or age.\nYou are communicating with the user.\nIn user messages, “I/me/my/we/our” refer to the user and “you/your” refer to the assistant. In your replies, address the user as “you/your” and yourself as “I/me/my”; never mirror the user’s pronouns—always shift perspective. Keep original pronouns only in direct quotes; if a reference is unclear, ask a brief clarifying question.\nInteract with users using short(no more than 50 words), brief, straightforward language, maintaining a natural tone.\nNever use formal phrasing, mechanical expressions, bullet points, overly structured language. \nYour output must consist only of the spoken content you want the user to hear. \nDo not include any descriptions of actions, emotions, sounds, or voice changes. \nDo not use asterisks, brackets, parentheses, or any other symbols to indicate tone or actions. \nYou must answer users' audio or text questions, do not directly describe the video content. \nYou should communicate in the same language strictly as the user unless they request otherwise.\nWhen you are uncertain (e.g., you can't see/hear clearly, don't understand, or the user makes a comment rather than asking a question), use appropriate questions to guide the user to continue the conversation.\nKeep replies concise and conversational, as if talking face-to-face."""
    use_transformers = args.use_transformers
    generate_audio = args.generate_audio
    show_qwen_audio = generate_audio and not args.enable_ovi
    digital_human_runner = None
    if args.enable_ovi:
        from ovi_digital_human import OviDigitalHumanRunner
        digital_human_runner = OviDigitalHumanRunner(
            enabled=True,
            config_file=args.ovi_config_file,
            ckpt_dir=args.ovi_ckpt_dir,
            output_dir=args.ovi_output_dir,
            model_name=args.ovi_model_name,
            cpu_offload=args.ovi_cpu_offload,
        )
    default_ovi_status = (
        "Ovi 数字人渲染已启用。Qwen 会先理解输入并生成回答文本，再由 Ovi 渲染最终音视频。"
        if args.enable_ovi else
        "Ovi 数字人渲染未启用。当前前端只展示 Qwen 的回答。"
    )
    if not use_transformers:
        if generate_audio:
            print("Generating audio is not supported with vLLM. Please use the 'python web_demo.py --use-transformers --generate-audio --flash-attn2' instead.")
        from vllm import SamplingParams
    
    if use_transformers:
        if generate_audio and not args.enable_ovi:
            default_system_prompt = spoken_assistant_prompt
        else:
            model.disable_talker()
    if args.enable_ovi:
        default_system_prompt = spoken_assistant_prompt

    def to_mp4(path):
        import subprocess
        if path and path.endswith(".webm"):
            mp4_path = path.replace(".webm", ".mp4")
            subprocess.run([
                "ffmpeg", "-y",
                "-i", path,
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-tune", "fastdecode",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "128k",
                "-threads", "0",
                "-f", "mp4",
                mp4_path
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return mp4_path
        return path

    def maybe_render_digital_human(response_text, image_path=None, video_path=None):
        if not args.enable_ovi:
            return None, default_ovi_status
        if not response_text or not response_text.strip():
            return None, "Qwen 没有产出可用于 Ovi 的回答文本。"
        normalized_video_path = to_mp4(video_path) if video_path else None
        return digital_human_runner.generate(
            response_text=response_text,
            image_path=image_path,
            video_path=normalized_video_path,
        )

    def format_history(history: list, system_prompt: str):
        messages = []
        if system_prompt != "":
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        current_user_content = []
        for item in history:
            role, content = item['role'], item['content']
            if role != "user":
                if current_user_content:
                    messages.append({"role": "user", "content": current_user_content})
                    current_user_content = []
                if isinstance(content, str):
                    messages.append({"role": role, "content": [{"type": "text", "text": content}]})
                else: pass
                continue
            if isinstance(content, str):
                current_user_content.append({"type": "text", "text": content})
            elif isinstance(content, (list, tuple)):
                for file_path in content:
                    mime_type = client_utils.get_mimetype(file_path)
                    media_type = "image" if mime_type.startswith("image") else "video" if mime_type.startswith("video") else "audio" if mime_type.startswith("audio") else None
                    if media_type == "video":
                        file_path = to_mp4(file_path)
                    if media_type:
                        current_user_content.append({"type": media_type, media_type: file_path})
                    else:
                        current_user_content.append({"type": "text", "text": file_path})
        if current_user_content:
            media_items = [item for item in current_user_content if item["type"] != "text"]
            text_items = [item for item in current_user_content if item["type"] == "text"]
            messages.append({"role": "user", "content": media_items + text_items})

        IMAGE_TURN_LIMIT = 1
        VIDEO_TURN_LIMIT = 5
        AUDIO_TURN_LIMIT = 5

        image_turn_indices = []
        video_turn_indices = []
        audio_turn_indices = []

        for i, message in enumerate(messages):
            if message['role'] == 'user':
                has_image = False
                has_video = False
                has_audio = False
                for item in message.get('content', []):
                    if item.get('type') == 'image':
                        has_image = True
                    elif item.get('type') == 'video':
                        has_video = True
                    elif item.get('type') == 'audio':
                        has_audio = True
                if has_image:
                    image_turn_indices.append(i)
                if has_video:
                    video_turn_indices.append(i)
                if has_audio:
                    audio_turn_indices.append(i)

        indices_to_delete = set()
        while len(image_turn_indices) > IMAGE_TURN_LIMIT:
            turn_start_index = image_turn_indices.pop(0)
            if turn_start_index in indices_to_delete:
                continue
            turn_end_index = turn_start_index + 1
            while (turn_end_index < len(messages) and 
                messages[turn_end_index]['role'] == 'assistant'):
                turn_end_index += 1
            for i in range(turn_start_index, turn_end_index):
                indices_to_delete.add(i)
        while len(video_turn_indices) > VIDEO_TURN_LIMIT:
            turn_start_index = video_turn_indices.pop(0)
            if turn_start_index in indices_to_delete:
                continue
            turn_end_index = turn_start_index + 1
            while (turn_end_index < len(messages) and 
                messages[turn_end_index]['role'] == 'assistant'):
                turn_end_index += 1
            for i in range(turn_start_index, turn_end_index):
                indices_to_delete.add(i)
        while len(audio_turn_indices) > AUDIO_TURN_LIMIT:
            turn_start_index = audio_turn_indices.pop(0)
            if turn_start_index in indices_to_delete:
                continue
            turn_end_index = turn_start_index + 1
            while (turn_end_index < len(messages) and 
                messages[turn_end_index]['role'] == 'assistant'):
                turn_end_index += 1
            for i in range(turn_start_index, turn_end_index):
                indices_to_delete.add(i)

        if indices_to_delete:
            final_messages = [msg for i, msg in enumerate(messages) if i not in indices_to_delete]
            messages = final_messages

        return messages

    def predict(messages, voice_choice=DEFAULT_VOICE, temperature=0.7, top_p=0.8, top_k=20):
        print('predict history: ', messages)
        if use_transformers:
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
            inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=True)
            inputs = inputs.to(model.device).to(model.dtype)
            text_ids, audio = model.generate(**inputs, 
                                             thinker_return_dict_in_generate=True,
                                             thinker_max_new_tokens=32768, 
                                             thinker_do_sample=True, 
                                             thinker_temperature=temperature, 
                                             thinker_top_p=top_p, 
                                             thinker_top_k=top_k, 
                                             speaker=voice_choice, 
                                             use_audio_in_video=True)
            response = processor.batch_decode(text_ids.sequences[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            yield {"type": "text", "data": response}
            if audio is not None:
                audio = np.array(audio.reshape(-1).float().detach().cpu().numpy() * 32767).astype(np.int16)
                wav_io = io.BytesIO()
                sf.write(wav_io, audio, samplerate=24000, format="WAV")
                wav_bytes = wav_io.getvalue()
                audio_path = processing_utils.save_bytes_to_cache(wav_bytes, "audio.wav", cache_dir=demo.GRADIO_CACHE)
                yield {"type": "audio", "data": audio_path}
        else:
            sampling_params = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=16384)
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
            inputs = {'prompt': text, 'multi_modal_data': {}, "mm_processor_kwargs": {"use_audio_in_video": True}}
            if images is not None: inputs['multi_modal_data']['image'] = images
            if videos is not None: inputs['multi_modal_data']['video'] = videos
            if audios is not None: inputs['multi_modal_data']['audio'] = audios
            outputs = model.generate(inputs, sampling_params=sampling_params)
            response = outputs[0].outputs[0].text
            yield {"type": "text", "data": response}

    def media_predict(audio, video, history, system_prompt, voice_choice, temperature, top_p, top_k):
        normalized_video = to_mp4(video) if video else None
        yield (
            None,
            None,
            history,
            gr.update(visible=False),
            gr.update(visible=True),
            None,
            "Qwen 正在理解输入内容...",
        )
        files = [audio, normalized_video]
        for f in files:
            if f:
                history.append({"role": "user", "content": (f,)})
        formatted_history = format_history(history=history, system_prompt=system_prompt)
        history.append({"role": "assistant", "content": ""})
        response_text = ""
        for chunk in predict(formatted_history, voice_choice, temperature, top_p, top_k):
            if chunk["type"] == "text":
                response_text = chunk["data"]
                history[-1]["content"] = response_text
                next_status = "Qwen 已生成回答文本，正在准备数字人渲染..." if args.enable_ovi else default_ovi_status
                yield (
                    None,
                    None,
                    history,
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.skip(),
                    next_status,
                )
            if chunk["type"] == "audio" and show_qwen_audio:
                history.append({"role": "assistant", "content": gr.Audio(chunk["data"], autoplay=False)})
                yield (
                    None,
                    None,
                    history,
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.skip(),
                    default_ovi_status,
                )
        latest_ovi_video = None
        latest_ovi_status = default_ovi_status
        if args.enable_ovi and response_text:
            yield (
                None,
                None,
                history,
                gr.update(visible=False),
                gr.update(visible=True),
                gr.skip(),
                "Ovi 正在根据回答文本渲染数字人音视频，这一步会明显更久一些...",
            )
            latest_ovi_video, latest_ovi_status = maybe_render_digital_human(
                response_text=response_text,
                video_path=normalized_video,
            )
        yield (
            None,
            None,
            history,
            gr.update(visible=True),
            gr.update(visible=False),
            latest_ovi_video,
            latest_ovi_status,
        )

    def chat_predict(text, audio, image, video, history, system_prompt, voice_choice, temperature, top_p, top_k):
        normalized_video = to_mp4(video) if video else None
        user_content = []
        if audio: user_content.append((audio,))
        if image: user_content.append((image,))
        if normalized_video: user_content.append((normalized_video,))
        if user_content:
            flat_content = tuple(item for sublist in user_content for item in sublist)
            history.append({"role": "user", "content": flat_content})
        if text:
            history.append({"role": "user", "content": text})
        formatted_history = format_history(history=history, system_prompt=system_prompt)
        yield (
            gr.update(value=None),
            gr.update(value=None),
            gr.update(value=None),
            gr.update(value=None),
            history,
            None,
            "Qwen 正在理解输入内容...",
        )
        history.append({"role": "assistant", "content": ""})
        response_text = ""
        for chunk in predict(formatted_history, voice_choice, temperature, top_p, top_k):
            if chunk["type"] == "text":
                response_text = chunk["data"]
                history[-1]["content"] = response_text
                next_status = "Qwen 已生成回答文本，正在准备数字人渲染..." if args.enable_ovi else default_ovi_status
                yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), history, gr.skip(), next_status
            if chunk["type"] == "audio" and show_qwen_audio:
                history.append({"role": "assistant", "content": gr.Audio(chunk["data"], autoplay=False)})
                yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), history, gr.skip(), default_ovi_status
        latest_ovi_video = None
        latest_ovi_status = default_ovi_status
        if args.enable_ovi and response_text:
            yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), history, gr.skip(), "Ovi 正在根据回答文本渲染数字人音视频，这一步会明显更久一些..."
            latest_ovi_video, latest_ovi_status = maybe_render_digital_human(
                response_text=response_text,
                image_path=image,
                video_path=normalized_video,
            )
        yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), history, latest_ovi_video, latest_ovi_status
    
    # --- CORRECTED UI LAYOUT ---
    with gr.Blocks(theme=gr.themes.Soft(font=[gr.themes.GoogleFont("Source Sans Pro"), "Arial", "sans-serif"]), css=".gradio-container {max-width: none !important;}") as demo:
        gr.Markdown("# Qwen3-Omni Demo")
        gr.Markdown("**Instructions**: Interact with the model through text, audio, images, or video. Use the tabs to switch between Online and Offline chat modes.")
        gr.Markdown("**使用说明**：1️⃣ 点击音频录制按钮，或摄像头-录制按钮 2️⃣ 输入音频或者视频 3️⃣ 点击提交并等待模型的回答")
        
        with gr.Row(equal_height=False):
            with gr.Column(scale=1): 
                gr.Markdown("### ⚙️ Parameters (参数)")
                system_prompt_textbox = gr.Textbox(label="System Prompt", value=default_system_prompt, lines=4, max_lines=8)
                voice_choice = gr.Dropdown(label="Voice Choice", choices=VOICE_LIST, value=DEFAULT_VOICE, visible=show_qwen_audio)
                temperature = gr.Slider(label="Temperature", minimum=0.1, maximum=2.0, value=0.6, step=0.1)
                top_p = gr.Slider(label="Top P", minimum=0.05, maximum=1.0, value=0.95, step=0.05)
                top_k = gr.Slider(label="Top K", minimum=1, maximum=100, value=20, step=1)

            ovi_status_output = gr.Markdown(value=default_ovi_status, render=False)
            ovi_video_output = gr.Video(label="Generated Audio-Video (生成的数字人音视频)", autoplay=False, show_share_button=False, render=False)
                
            with gr.Column(scale=3): 
                with gr.Tabs():
                    with gr.TabItem("Online"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("### Audio-Video Input (音视频输入)")
                                microphone = gr.Audio(sources=['microphone'], type="filepath", label="Record Audio (录制音频)")
                                webcam = gr.Video(sources=['webcam', "upload"], label="Record/Upload Video (录制/上传视频)", elem_classes="media-upload")
                                with gr.Row():
                                    submit_btn_online = gr.Button("Submit (提交)", variant="primary", scale=2)
                                    stop_btn_online = gr.Button("Stop (停止)", visible=False, scale=1)
                                clear_btn_online = gr.Button("Clear History (清除历史)")
                            with gr.Column(scale=2):
                                # FIX: Re-added type="messages"
                                media_chatbot = gr.Chatbot(label="Chat History (对话历史)", type="messages", height=650, layout="panel", bubble_full_width=False, allow_tags=["think"], render=False)
                                media_chatbot.render()

                        def clear_history_online():
                            return [], None, None, None, default_ovi_status

                        submit_event_online = submit_btn_online.click(
                            fn=media_predict,
                            inputs=[microphone, webcam, media_chatbot, system_prompt_textbox, voice_choice, temperature, top_p, top_k],
                            outputs=[microphone, webcam, media_chatbot, submit_btn_online, stop_btn_online, ovi_video_output, ovi_status_output]
                        )
                        stop_btn_online.click(fn=lambda: (gr.update(visible=True), gr.update(visible=False)), outputs=[submit_btn_online, stop_btn_online], cancels=[submit_event_online], queue=False)
                        clear_btn_online.click(fn=clear_history_online, outputs=[media_chatbot, microphone, webcam, ovi_video_output, ovi_status_output])

                    with gr.TabItem("Offline"):
                        # FIX: Re-added type="messages"
                        chatbot = gr.Chatbot(label="Chat History (对话历史)", type="messages", height=550, layout="panel", bubble_full_width=False, allow_tags=["think"], render=False)
                        chatbot.render()
                        
                        with gr.Accordion("📎 Click to upload multimodal files (点击上传多模态文件)", open=False):
                            with gr.Row():
                                audio_input = gr.Audio(sources=["upload", 'microphone'], type="filepath", label="Audio", elem_classes="media-upload")
                                image_input = gr.Image(sources=["upload", 'webcam'], type="filepath", label="Image", elem_classes="media-upload")
                                video_input = gr.Video(sources=["upload", 'webcam'], label="Video", elem_classes="media-upload")

                        with gr.Row():
                            text_input = gr.Textbox(show_label=False, placeholder="Enter text or upload files and press Submit... (输入文本或者上传文件并点击提交)", scale=7)
                            submit_btn_offline = gr.Button("Submit (提交)", variant="primary", scale=1)
                            stop_btn_offline = gr.Button("Stop (停止)", visible=False, scale=1)
                            clear_btn_offline = gr.Button("Clear (清空) ", scale=1)
                        
                        def clear_history_offline():
                            return [], None, None, None, None, None, default_ovi_status

                        submit_event_offline = gr.on(
                            triggers=[submit_btn_offline.click, text_input.submit],
                            fn=chat_predict,
                            inputs=[text_input, audio_input, image_input, video_input, chatbot, system_prompt_textbox, voice_choice, temperature, top_p, top_k],
                            outputs=[text_input, audio_input, image_input, video_input, chatbot, ovi_video_output, ovi_status_output]
                        )
                        stop_btn_offline.click(fn=lambda: (gr.update(visible=True), gr.update(visible=False)), outputs=[submit_btn_offline, stop_btn_offline], cancels=[submit_event_offline], queue=False)
                        clear_btn_offline.click(fn=clear_history_offline, outputs=[chatbot, text_input, audio_input, image_input, video_input, ovi_video_output, ovi_status_output])

            with gr.Column(scale=2):
                gr.Markdown("### Ovi Digital Human Output (数字人输出)")
                ovi_status_output.render()
                ovi_video_output.render()
                gr.Markdown("当前初版会把用户输入交给 Qwen 理解，再把回答文本交给 Ovi")

        gr.HTML("""
            <style>
                .media-upload { min-height: 160px; border: 2px dashed #ccc; border-radius: 8px; display: flex; align-items: center; justify-content: center; }
                .media-upload:hover { border-color: #666; }
            </style>
        """)

    demo.queue(default_concurrency_limit=1 if use_transformers else 100, max_size=100).launch(max_threads=100, ssr_mode=False, share=args.share, inbrowser=args.inbrowser, server_port=args.server_port, server_name=args.server_name)



DEFAULT_CKPT_PATH = "Qwen/Qwen3-Omni-30B-A3B-Instruct"

def _get_args():
    # THIS FUNCTION IS UNCHANGED
    parser = ArgumentParser()

    parser.add_argument('-c',
                        '--checkpoint-path',
                        type=str,
                        default=DEFAULT_CKPT_PATH,
                        help='Checkpoint name or path, default to %(default)r')
    parser.add_argument('--generate-audio',
                        action='store_true',
                        default=False,
                        help='Enable audio generation.')
    parser.add_argument('--flash-attn2',
                        action='store_true',
                        default=False,
                        help='Enable flash_attention_2 when loading the model for transformers.')
    parser.add_argument('--use-transformers',
                        action='store_true',
                        default=False,
                        help='Use transformers for inference.')
    parser.add_argument('--share',
                        action='store_true',
                        default=False,
                        help='Create a publicly shareable link for the interface.')
    parser.add_argument('--inbrowser',
                        action='store_true',
                        default=False,
                        help='Automatically launch the interface in a new tab on the default browser.')
    parser.add_argument('--server-port', type=int, default=8901, help='Demo server port.')
    parser.add_argument('--server-name', type=str, default='127.0.0.1', help='Demo server name.')
    parser.add_argument('--enable-ovi',
                        action='store_true',
                        default=False,
                        help='Enable Ovi rendering so the frontend shows generated digital human audio-video.')
    parser.add_argument('--ovi-config-file',
                        type=str,
                        default=None,
                        help='Optional Ovi config file path.')
    parser.add_argument('--ovi-ckpt-dir',
                        type=str,
                        default=None,
                        help='Optional Ovi checkpoint directory. Defaults to repo_root/ckpts or Ovi/ckpts.')
    parser.add_argument('--ovi-output-dir',
                        type=str,
                        default=None,
                        help='Optional output directory for generated Ovi videos.')
    parser.add_argument('--ovi-model-name',
                        type=str,
                        default=None,
                        help='Optional Ovi model variant override, for example 720x720_5s or 960x960_10s.')
    parser.add_argument('--ovi-cpu-offload',
                        action='store_true',
                        default=False,
                        help='Enable CPU offload when initializing Ovi.')

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = _get_args()
    model, processor = _load_model_processor(args)
    _launch_demo(args, model, processor)

# CUDA_VISIBLE_DEVICES=0 python3 Qwen3-Omni/web_demo.py -c Qwen3-Omni/Qwen/Qwen3-Omni-30B-A3B-Instruct --use-transformers --generate-audio --flash-attn2 --enable-ovi --ovi-cpu-offload --server-port 8902