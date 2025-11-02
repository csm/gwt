import asyncio
import cv2
from llava.utils import disable_torch_init
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.mm_utils import (
    tokenizer_image_token,
    process_images,
    get_model_name_from_path,
)
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
import os
from PIL import Image
import time
import torch
from transformers import pipeline
from typing import Any, Callable

# device = torch.device("mps")
MID = "llava-fastvithd_0.5b_stage3"
NARR_MID = "openai/gpt-oss-20b"

temperature = 0.2
top_p = None
num_beams = 1
conv_mode = "qwen_2"


class Rendezvous(object):
    def __init__(self):
        self.__readable = asyncio.Semaphore(0)
        self.__writable = asyncio.Semaphore(0)
        self.__value = None

    async def get(self) -> Any:
        self.__writable.release()
        await self.__readable.acquire()
        return self.__value

    async def put(self, provider: Callable[[], Any]) -> Any:
        await self.__writable.acquire()
        result = await asyncio.to_thread(provider)
        self.__value = result
        self.__readable.release()
        return result


frames = Rendezvous()
frame_narrations = Rendezvous()


async def consume_frames():
    cap = await asyncio.to_thread(lambda: cv2.VideoCapture(0))
    while True:

        def getter():
            ret, frame = cap.read()
            print("frame read", ret)
            if not ret:
                return None
            return frame

        result = await frames.put(getter)
        if result is None:
            break
    cap.release()


def do_process(model, tok, input_ids, attention_mask, px):
    with torch.no_grad():
        out = model.generate(
            inputs=input_ids,
            attention_mask=attention_mask,
            images=px,
            max_new_tokens=256,
        )
        return " ".join(map(lambda o: tok.decode(o, skip_special_tokens=True), out))


def load_model():
    model_path = os.path.expanduser(os.path.join("~/src/ml-fastvlm/checkpoints", MID))
    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    print("loading model name:", model_name, "path:", model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, None, model_name, device="mps"
    )
    return LoadedModel(tokenizer, model, image_processor, context_len)


class LoadedModel(object):
    def __init__(self, tokenizer, model, image_processor, context_len):
        self.tokenizer = tokenizer
        self.model = model
        self.image_processor = image_processor
        self.context_len = context_len


def describe_image(prompt, frame, model: LoadedModel):
    input_ids = (
        tokenizer_image_token(
            prompt, model.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        )
        .unsqueeze(0)
        .to(torch.device("mps"))
    )
    image = Image.fromarray(frame)
    image_tensor = process_images(
        [image],
        model.image_processor,
        model.model.config,
    )
    with torch.inference_mode():
        output_ids = model.model.generate(
            input_ids,
            images=image_tensor.unsqueeze(0).half(),
            image_sizes=[image.size],
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            max_new_tokens=256,
            use_cache=True,
        )
        outputs = model.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[
            0
        ].strip()
        return outputs


async def process_frames():
    print("loading pipeline")
    model = await asyncio.to_thread(load_model)
    print("loaded model")
    qs = "Describe the image."
    if model.model.config.mm_use_im_start_end:
        qs = (
            DEFAULT_IM_START_TOKEN
            + DEFAULT_IMAGE_TOKEN
            + DEFAULT_IM_END_TOKEN
            + "\n"
            + qs
        )
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    while True:
        frame = await frames.get()
        if frame is None:
            print("done")
            break
        print("got frame")
        start = time.time()
        output = await asyncio.to_thread(describe_image, prompt, frame, model)
        end = time.time()
        print("time to describe image", end - start)
        await frame_narrations.put(lambda: output)


def gen_narrative(messages, pipe):
    outputs = pipe(messages, max_new_tokens=256)
    return outputs[0]["generated_text"][-1]


async def create_narrative():
    frame_narratives_buffer = []
    pipe = await asyncio.to_thread(
        lambda: pipeline(
            "text-generation", model=NARR_MID, torch_dtype="auto", device_map="auto"
        )
    )
    while True:
        frame_narr = await frame_narrations.get()
        frame_narratives_buffer.append(frame_narr)
        if len(frame_narratives_buffer) > 5:
            frame_narratives_buffer.pop(0)
        if len(frame_narratives_buffer) == 5:
            prompt = (
                "Generate a narrative story that matches the following five descriptions of "
                + "a scene that has been described by feeding image frames from a video camera into "
                + "a visual language model. Assume that the five descriptions are in temporal order, "
                + "with approximately the same time interval in between each one. Each description"
                + "end with the characters ~END~.\n"
                + "\n"
                + "Description one:\n"
                + "\n"
                + frame_narratives_buffer[0]
                + "\n~END~\n"
                + "Description two:\n"
                + "\n"
                + frame_narratives_buffer[1]
                + "\n~END~\n"
                + "Description three:\n"
                + "\n"
                + frame_narratives_buffer[2]
                + "\n~END~\n"
                + "Description four:\n"
                + "\n"
                + frame_narratives_buffer[3]
                + "\n~END~\n"
                + "Description five:\n"
                + "\n"
                + frame_narratives_buffer[4]
                + "\n~END~\n"
            )
            messages = {"role": "user", "message": prompt}
            outputs = await asyncio.to_thread(gen_narrative, messages, pipe)
            print("output", outputs)
        else:
            print("waiting for more descriptions")


async def main():
    task1 = asyncio.create_task(consume_frames())
    task2 = asyncio.create_task(process_frames())
    task3 = asyncio.create_task(create_narrative())
    await task1
    await task2
    await task3


asyncio.run(main())
