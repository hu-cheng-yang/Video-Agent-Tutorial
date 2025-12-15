from agno.models.openai.like import OpenAILike
from agno.models.openai import OpenAIChat
import os
from agno.agent import Agent
from agno.tools.file import FileTools
from agno.media import Image
from agno.tools import tool

@tool
def get_number(input: str) -> float:
    """
    Get the first number from the input string.
    If no number is found, return None.
    """
    import re

    match = re.search(r"[-+]?\d*\.\d+|\d+", input)
    if match:
        return float(match.group(0))
    return None


@tool
def get_video_frame_at_second(video_path: str, second: float):
    """
    Extract a frame from the video at the specified second and save it as an image.
    Return the saved image path.
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_number = int(fps * second)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    if ret:
        image_path = f"frame_at_{second}_seconds.jpg"
        cv2.imwrite(image_path, frame)
        return image_path
    else:
        return None


@tool
def get_response_from_image(agent: Agent, image_path: str, question: str) -> str:
    """
    Get a response from the agent based on the image and question.
    """
    response = agent.run(
        question,
        images=[Image(filepath=image_path)],
    )
    return response.messages

# model = OpenAILike(
#     id="moonshot-v1-8k-vision-preview",
#     base_url="https://api.moonshot.cn/v1",
#     api_key="sk-N6GvBasH5XdDsepc0ePzknFv2rxR5z7QFKKjAPN0c9UPwmFC",
# )
model = OpenAIChat(
    id="gpt-5-mini",
    api_key="sk-O93mzaEXzFYuP9drfLxguvoCxgJi6KWp2sk8EuE8aDpK7TWk",
    base_url="https://api.chatanywhere.tech/v1",
)

agent = Agent(
    model=model,
    tools=[get_number, get_video_frame_at_second, FileTools(), get_response_from_image],
    markdown=True,
)
agent.print_response(r"Describe the image contents in the video file '/Users/chengyanghu/Research_Projects/Video-Agent-Tutorial/simple_video_agent/videos/demo.mp4' at the 1.3 seconds directly.", stream=True)
# agent.print_response(
#     "Conclusion the image.",
#     images=[
#         Image(filepath="/Users/chengyanghu/Research_Projects/Video-Agent-Tutorial/frame_at_1.0_seconds.jpg")
#     ],
#     stream=True,
# )